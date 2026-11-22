import hashlib
import io
import json
import signal
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipelines.trajectories import hf_model_upload, train
from pipelines.trajectories.config import BACKBONE_CONFIG, GOLD_CONTRACT
from pipelines.trajectories.train_tools import capacity, log_metrics, plot
from pipelines.trajectories.training_split import training_rows


class TrajectoryToolsTests(unittest.TestCase):
    def test_train_partition_fails_closed_and_filters_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "split/porto"
            split.mkdir(parents=True)
            part = split / "train.parquet"
            pq.write_table(pa.table({"trajectory_id": ["train"]}), part)
            rows = [dict(trajectory_id=trip, h3_tokens=[1, token, 2], dt_buckets=[0] * 3,
                         min_of_day=[0] * 3, day_of_week=[0] * 3) for trip, token in (("test", 11), ("train", 12))]
            shard = root / "shard.parquet"
            pq.write_table(pa.Table.from_pylist(rows), shard)
            sha = hashlib.sha256(part.read_bytes()).hexdigest()
            (split / "manifest.json").write_text(json.dumps(dict(
                schema_version=1, policy="prospective_chronological_utc_v1", region="porto",
                counts={"train": 1}, inputs={"gold": {"manifest_sha256": "pinned"}}, files={part.name: sha})))
            selected, provenance = training_rows(split.parent, "porto", "gold", "pinned", [shard])
            self.assertEqual(provenance["train_sha256"], sha)
            self.assertEqual(next(train.batches([shard], 2, 42, offset=7, allowed=selected))["tok"].tolist(), [[1, 12, 2]])
            with self.assertRaisesRegex(ValueError, "does not match"):
                training_rows(split.parent, "porto", "gold", "changed", [shard])
    def fixture(self, root):
        gold = root / "gold/porto"
        gold.mkdir(parents=True)
        files = {}
        for i, lengths in enumerate(((4, 6), (3,))):
            rows = [dict(n_tokens=n, h3_tokens=[1, *([10 + i] * (n - 2)), 2], dt_buckets=[0] * n,
                         min_of_day=[0] * n, day_of_week=[0] * n) for n in lengths]
            shard = gold / f"shard_{i:04}.parquet"
            pq.write_table(pa.Table.from_pylist(rows), shard)
            files[shard.name] = hashlib.sha256(shard.read_bytes()).hexdigest()
        (gold / "manifest.json").write_text(json.dumps(dict(stage="gold", schema_version=1, version="test",
                                                            region="porto", settings=GOLD_CONTRACT, files=files)))
        return gold.parent

    def test_interrupted_backbone_resumes_exactly_and_checks_contract(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            root = Path(tmp)
            gold = self.fixture(root)
            args = ["--gold", str(gold), "--region", "porto", "--cpu", "--tiny", "--batch", "2", "--steps", "3"]
            train.main([*args, "--out", str(root / "full")])
            adam_step = torch.optim.AdamW.step

            def interrupt(optimizer):
                adam_step(optimizer)
                signal.raise_signal(signal.SIGTERM)

            with patch.object(torch.optim.AdamW, "step", interrupt), self.assertRaises(SystemExit) as result:
                train.main([*args, "--out", str(root / "interrupted")])
            self.assertEqual(result.exception.code, 143)
            self.assertTrue(log.getvalue().rstrip().endswith("TRAIN_INTERRUPTED step=1"))
            checkpoint = root / "interrupted/ckpt_step_000001.pt"
            train.main([*args, "--out", str(root / "resumed"), "--resume", str(checkpoint)])
            full = torch.load(root / "full/ckpt_step_000003.pt", weights_only=True)
            resumed = torch.load(root / "resumed/ckpt_step_000003.pt", weights_only=True)
            for key in full["model"]:
                torch.testing.assert_close(full["model"][key], resumed["model"][key], rtol=0, atol=0)
            self.assertTrue(torch.equal(full["rng"], resumed["rng"]))
            with self.assertRaisesRegex(ValueError, "resume contract"):
                train.main([*args, "--steps", "4", "--out", str(root / "bad"), "--resume", str(checkpoint)])
            self.assertFalse((root / "bad").exists())

    def test_capacity_and_native_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = capacity(self.fixture(root), "porto", 2)
            self.assertEqual(result["total_tokens"], 13)
            self.assertEqual(result["token_lengths"]["p50"], 4)
            self.assertEqual(result["token_lengths"]["p95"], 6)
            self.assertEqual(result["stored_order_batch_slots"], 15)
            log = root / "train.log"
            log.write_text("TRAIN_START\nstep=1 loss=2 ar=3 mtm=1 grad=2 lr=1e-4 tokens_per_sec=12\n"
                           "step=2 loss=1 ar=2 mtm=0 grad=1 lr=2e-4 tokens_per_sec=15\nTRAIN_DONE\n")
            self.assertEqual(log_metrics(log)[0][1]["ar"], 3)
            out = root / "plot.png"
            plot(log, out)
            self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_hub_preview_commit_and_expert_lineage(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as stdout:
            root = Path(tmp)
            backbone, expert = root / "backbone.pt", root / "expert.pt"
            torch.save(dict(model={"weight": torch.zeros(1)}, model_config=BACKBONE_CONFIG, step=1,
                            optim={"do_not_ship": True}), backbone)
            args = ["--repo", "user/native-demo", "--backbone", str(backbone)]
            with patch.object(hf_model_upload, "publish") as publish:
                hf_model_upload.main(args)
                publish.assert_not_called()
            self.assertEqual(json.loads(stdout.getvalue())["files"], ["backbone.pt", "README.md", "SHA256SUMS"])

            def check_commit(repo, folder, names):
                self.assertEqual(repo, "user/native-demo")
                self.assertEqual(names, ["backbone.pt", "README.md", "SHA256SUMS"])
                self.assertEqual(set(torch.load(folder / "backbone.pt", weights_only=True)), hf_model_upload.BACKBONE_KEYS)
                return type("Commit", (), {"commit_url": "mock"})()

            with patch.object(hf_model_upload, "publish", side_effect=check_commit) as publish:
                hf_model_upload.main([*args, "--apply"])
                publish.assert_called_once()

            contract = dict(region="porto", backbone_sha256=hf_model_upload.digest(backbone),
                            road_gold_manifest_sha256="a" * 64, seed=42, batch=1, device="cpu", bf16=False)
            torch.save(dict(expert={"weight": torch.zeros(1)}, contract=contract, step=1), expert)
            export = root / "export"
            export.mkdir()
            names, _ = hf_model_upload.stage(export, backbone, [expert], hf_model_upload.CARD, expert_only=True)
            self.assertEqual(names, ["README.md", "expert_porto.pt", "SHA256SUMS"])
            torch.save(dict(expert={"weight": torch.zeros(1)}, contract={**contract, "backbone_sha256": "b" * 64},
                            step=1), expert)
            with self.assertRaisesRegex(ValueError, "contract"):
                hf_model_upload.stage(export, backbone, [expert], hf_model_upload.CARD, expert_only=True)
