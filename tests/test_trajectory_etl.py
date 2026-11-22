"""Offline tests for the trajectory layers and the backbone-facing schema."""

import csv
import datetime as dt
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import h3
import polars as pl

from pipelines.trajectories import etl, records


def porto_csv(rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["TRIP_ID", "TAXI_ID", "TIMESTAMP", "MISSING_DATA", "POLYLINE"])
    for trip, missing, points in rows:
        writer.writerow([trip, "001", 1372636858, missing, json.dumps(points)])
    return buf.getvalue()


class TrajectoryETLTests(unittest.TestCase):
    def test_porto_nested_zip_through_gold_and_lineage(self):
        points = [[-8.61, 41.15 + i / 100_000] for i in range(520)]
        bad = [[-8.61, 41.15]] * 9 + [[-7.61, 41.15]]
        text = porto_csv([("trip", "False", points), ("trip", "0", points[:10]),
                          ("missing", "TRUE", points), ("bad", "False", bad),
                          ("short", "False", points[:9]), ("invalid", "False", [[0, 0]] * 10)])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = io.BytesIO()
            with ZipFile(nested, "w") as archive:
                archive.writestr("train.csv", text)
            source = root / "porto.zip"
            with ZipFile(source, "w") as archive:
                archive.writestr("dataset/train.csv.zip", nested.getvalue())
                archive.writestr("../ignored.txt", "not a published file")

            bronze = etl.build_layer(root, "v1", "porto", "bronze", source=source)
            self.assertEqual((bronze / "train.csv").read_bytes(), text.encode())
            silver = etl.build_layer(root, "v1", "porto", "silver", rows_per_part=1)
            gold = etl.build_layer(root, "v1", "porto", "gold", rows_per_part=1)
            sm = etl.verify_layer(silver, stage="silver", region="porto", version="v1")
            gm = etl.verify_layer(gold, stage="gold", region="porto", version="v1")
            self.assertEqual(sm["counts"], {"source_trips": 6, "trips": 2, "missing_data_trips": 1,
                                            "speed_rejected_trips": 1, "short_trips": 1, "invalid_trips": 1})
            self.assertEqual(gm["counts"], {"trips": 2, "truncated_trips": 1})
            self.assertEqual(gm["input"]["manifest_sha256"], etl._sha256(silver / "manifest.json"))
            self.assertEqual(list(gm["files"]), ["shard_0000.parquet", "shard_0001.parquet"])
            frame = pl.read_parquet(gold / "shard_0000.parquet")
            self.assertEqual(frame.schema, records.GOLD_SCHEMA)
            row = frame.row(0, named=True)
            self.assertEqual(row["trajectory_id"], "trip:1")
            self.assertEqual(row["n_tokens"], 512)
            self.assertEqual(row["h3_tokens"][0], records.BOS)
            self.assertEqual(row["h3_tokens"][-1], records.EOS)
            cell = int(h3.latlng_to_cell(41.15, -8.61, 9), 16)
            self.assertEqual(row["h3_tokens"][1], 4 + (cell ^ (cell >> 17)) % 30_000)
            self.assertEqual(row["dt_buckets"][:4], [0, 0, 4, 4])
            self.assertTrue(all(len(row[k]) == 512 for k in ("dt_buckets", "min_of_day", "day_of_week")))
            with self.assertRaises(FileExistsError):
                etl.build_layer(root, "v1", "porto", "gold")

    def test_beijing_cleaning_uses_last_retained_point_and_utc_conversion(self):
        start = dt.datetime(2008, 2, 2, 8)
        base = Path("tdrive") / "7.txt"

        def ping(seconds, lon=116.4, taxi="7"):
            stamp = start + dt.timedelta(seconds=seconds)
            return f"{taxi},{stamp:%Y-%m-%d %H:%M:%S},{lon},39.9\n"

        # One jump that must not make the valid return ping fail the speed test.
        pings = [ping(i * 60) for i in range(10)] + [ping(30, 120), ping(0), ping(9, taxi="8")]
        pings += [ping(2400 + i * 60) for i in range(10)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "beijing.zip"
            with ZipFile(source, "w") as archive:
                archive.writestr(str(base), "".join(reversed(pings)))
                archive.writestr("readme.txt", "not a taxi file")
            etl.build_layer(root, "test1", "beijing", "bronze", source=source)
            silver = etl.build_layer(root, "test1", "beijing", "silver")
            gold = etl.build_layer(root, "test1", "beijing", "gold")
            rows = pl.read_parquet(silver / "part_0000.parquet")
            self.assertEqual(rows["n_points"].to_list(), [10, 10])
            self.assertEqual(rows["start_ts"][0],
                             int(dt.datetime(2008, 2, 2, tzinfo=dt.timezone.utc).timestamp()))
            counts = json.loads((silver / "manifest.json").read_text())["counts"]
            self.assertEqual(counts, {"source_pings": 23, "invalid_pings": 1, "duplicate_pings": 1,
                                      "speed_rejected_pings": 1, "trips": 2})
            g = pl.read_parquet(gold / "shard_0000.parquet").row(0, named=True)
            self.assertEqual(g["min_of_day"][:4], [0, 0, 1, 2])
            self.assertEqual(g["day_of_week"][:4], [0, 5, 5, 5])
            self.assertNotIn("taxi_id", g)

    def test_failure_does_not_publish_and_modified_bronze_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "porto.csv"
            source.write_text(porto_csv([("short", "false", [[-8.61, 41.15]])]))
            bronze = etl.build_layer(root, "v1", "porto", "bronze", source=source)
            with self.assertRaisesRegex(ValueError, "no usable trajectories"):
                etl.build_layer(root, "v1", "porto", "silver")
            self.assertFalse((bronze.parents[1] / "silver" / "porto").exists())
            (bronze / "train.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "differ from manifest"):
                etl.build_layer(root, "v1", "porto", "silver")

    def test_https_source_is_staged_and_query_is_not_saved(self):
        blob = io.BytesIO()
        with ZipFile(blob, "w") as archive:
            archive.writestr("train.csv", porto_csv([("trip", "False", [[-8.61, 41.15]] * 10)]))
        with TemporaryDirectory() as tmp, patch("pipelines.trajectories.sources.requests.get") as get:
            root = Path(tmp)
            response = get.return_value.__enter__.return_value
            response.iter_content.return_value = [blob.getvalue()]
            url = "https://example.invalid/trips.zip?signature=test-secret"
            bronze = etl.build_layer(root, "v1", "porto", "bronze", url=url)
            get.assert_called_once_with(url, stream=True, timeout=(15, 120))
            self.assertTrue((bronze / "train.csv").is_file())
            self.assertNotIn("test-secret", (bronze / "manifest.json").read_text())
