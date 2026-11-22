import argparse
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pipelines.chicago import reload_crimes as reload

START, END = dt.date(2023, 1, 1), dt.date(2023, 2, 1)


def crime(identifier):
    return {"id": str(identifier), "date": "2023-01-12T16:20:00.000", "primary_type": "THEFT",
            "latitude": "41.8", "longitude": "-87.6", "iucr": "0820", "custom_field": "retain me"}


class ReloadTests(unittest.TestCase):
    def test_keyset_paging_retains_all_fields_and_original_values(self):
        replies = [[{"n": "3"}], [crime(10), crime(30)], [crime(90)], [{"n": "3"}]]
        with patch.object(reload, "get_json", side_effect=replies) as get:
            rows, counts = reload.fetch_month(None, START, END, page_size=2)
        self.assertEqual([r["id"] for r in rows], ["10", "30", "90"])
        self.assertEqual(rows[0]["custom_field"], "retain me")
        self.assertEqual(counts["source_count_after"], 3)
        query = get.call_args_list[2].args[2]
        self.assertEqual(query["$select"], "*")
        self.assertIn("id > 30", query["$where"])

    def test_incomplete_or_changing_source_rejected(self):
        with patch.object(reload, "get_json", side_effect=[[{"n": "2"}], [crime(10)], [{"n": "2"}]]):
            with self.assertRaisesRegex(ValueError, "incomplete month"):
                reload.fetch_month(None, START, END)

    def test_duplicate_ids_rejected(self):
        with patch.object(reload, "get_json", side_effect=[[{"n": "2"}], [crime(10), crime(10)]]):
            with self.assertRaisesRegex(ValueError, "duplicate crime IDs"):
                reload.fetch_month(None, START, END)

    def test_failed_download_keeps_old_month(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            target = out / "bronze/crimes/2023-01.json"
            reload.write_json(target, [{"id": "old"}])
            old = target.read_bytes()
            with patch.object(reload, "fetch_month", side_effect=ValueError("incomplete month")):
                with self.assertRaises(ValueError):
                    reload.reload_month(None, out, "test", START, END, None, 2)
            self.assertEqual(target.read_bytes(), old)
            self.assertFalse((out / "bronze/crimes_archive").exists())

    def test_success_backs_up_exact_original_before_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            target = out / "bronze/crimes/2023-01.json"
            reload.write_json(target, [{"id": "old"}])
            old = target.read_bytes()
            with patch.object(reload, "fetch_month", return_value=([crime(10)], {"source_count_before": 1, "source_count_after": 1})):
                record = reload.reload_month(None, out, "test", START, END, None, 2)
            self.assertEqual((out / record["backup"]).read_bytes(), old)
            self.assertEqual(json.loads(target.read_text()), [crime(10)])
            self.assertEqual(record["rows_with_coordinates"], 1)
            self.assertEqual(record["sha256"], reload.sha256(target))

    def test_month_boundaries_prevent_partial_month_overwrite(self):
        with self.assertRaises(ValueError):
            list(reload.month_windows(dt.date(2023, 1, 15), END))
        self.assertEqual(len(list(reload.month_windows(START, END))), 1)

    def test_resume_skips_only_checksum_verified_months(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            target = out / "bronze/crimes/2023-01.json"
            reload.write_json(target, [crime(10)])
            manifest = out / "metadata/crimes_reload/test/manifest.json"
            reload.write_json(manifest, {"dataset": reload.CRIMES_ID, "select": "*", "window": [str(START), str(END)],
                "months": {"2023-01": {"status": "complete", "sha256": reload.sha256(target)}}})
            args = argparse.Namespace(out=tmp, resume="test", start=None, end=None,
                                      dry_run=False, token=None, page_size=2)
            with patch.object(reload, "session", return_value=MagicMock()), patch.object(reload, "source_schema", return_value=[]), patch.object(reload, "reload_month") as fetch:
                reload.run(args)
                fetch.assert_not_called()
            self.assertEqual(json.loads(manifest.read_text())["status"], "complete")
            self.assertFalse((manifest.parent / ".lock").exists())

    def test_dry_run_does_not_write_or_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(out=tmp, resume=None, start=START, end=END,
                                      dry_run=True, token=None, page_size=2)
            with patch.object(reload, "session") as client, patch("builtins.print"):
                reload.run(args)
                client.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
