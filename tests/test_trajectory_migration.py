import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import networkx as nx
import polars as pl
import torch

from pipelines.trajectories.backbone import TrajectoryBackbone, collate
from pipelines.trajectories.config import BACKBONE_CONFIG
from pipelines.trajectories.etl import build_layer, verify_layer
from pipelines.trajectories.experts import main as expert_main
from pipelines.trajectories.infer import run as infer
from pipelines.trajectories.road_gold import CRS, RoadIndex, build
from pipelines.trajectories.road_graph import build as build_road_graph
from ops.deploy_trajectories import bundle_files
from pipelines.trajectories.train import losses
from pipelines.trajectories.train_tools import audit_road_gold


class MigrationTests(unittest.TestCase):
    def test_padding_cannot_change_live_hidden_states(self):
        torch.manual_seed(1)
        model = TrajectoryBackbone(12, d_model=8, n_layers=1, n_heads=2).eval()
        row = {key: [1, 5, 2] if key == "h3_tokens" else [0] * 3
               for key in ("h3_tokens", "dt_buckets", "min_of_day", "day_of_week")}
        longer = {key: value + [0] for key, value in row.items()}
        with torch.no_grad():
            expected = model.trunk(*collate([row]).values())
            actual = model.trunk(*collate([row, longer]).values())
        torch.testing.assert_close(expected[0], actual[0, :3])
        self.assertIs(model.ar_head.weight, model.mtm_head.weight)

    def test_empty_mtm_mask_still_backpropagates(self):
        model = TrajectoryBackbone(12, d_model=8, n_layers=1, n_heads=2)
        tok = torch.tensor([[1, 5, 7, 2]])
        aux = torch.zeros_like(tok)
        ar, mtm = losses(model, dict(tok=tok, dt=aux, mod=aux, dow=aux), point_rate=0.0)
        self.assertEqual(mtm.item(), 0)
        (ar + mtm).backward()
        self.assertTrue(model.ar_head.weight.grad.isfinite().all())

    @staticmethod
    def graph():
        graph = nx.MultiDiGraph()
        graph.add_node("1", x=-8.61, y=41.15)
        graph.add_node("2", x=-8.609, y=41.15)
        graph.add_node("3", x=-8.608, y=41.15)
        graph.add_edge("1", "2", highway="residential")
        graph.add_edge("2", "3", highway="motorway")
        return graph

    def test_road_index_missing_id_and_incident_normalization(self):
        index = RoadIndex(self.graph(), CRS["porto"])
        self.assertEqual(index.match([-8.61, -8.80], [41.15, 41.15], 50).tolist(), [1, 0])
        self.assertEqual(index.match([-8.80], [41.15], 50).tolist(), [0])
        self.assertEqual(index.x[2, 2:4].tolist(), [0.5, 0.5])

    def test_road_graph_prefers_pinned_pbf_and_osmnx_is_explicit(self):
        import hashlib

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pbf = root / "fixture.pbf"
            pbf.write_bytes(b"fixture")
            digest = hashlib.sha256(pbf.read_bytes()).hexdigest()
            url = "https://download.geofabrik.de/europe/portugal/portugal-261120.osm.pbf"
            graph = self.graph()
            graph.graph["crs"] = "EPSG:4326"
            graph.nodes["2"]["tags"] = '{"highway":"traffic_signals"}'
            with patch("pipelines.trajectories.road_graph.geofabrik_graph", return_value=(graph, "test")) as primary, \
                    patch("pipelines.trajectories.road_graph.osmnx_graph", return_value=(graph, "test")) as fallback:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    build_road_graph(root, "bad", "porto", pbf=pbf, source_url=url, expected_sha256="0" * 64)
                primary.assert_not_called()
                manifest = build_road_graph(root, "v2", "porto", pbf=pbf, source_url=url, expected_sha256=digest)
                primary.assert_called_once_with("porto", pbf)
                fallback.assert_not_called()
                self.assertEqual(manifest["provider"], "geofabrik")
                self.assertEqual(manifest["pbf_sha256"], digest)
                path = root / "versions/v2/road_graph/porto/drive.graphml"
                self.assertEqual(manifest["files"][path.name], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(nx.read_graphml(path).nodes["2"]["highway"], "traffic_signals")
                with self.assertRaises(FileExistsError):
                    build_road_graph(root, "v2", "porto", provider="osmnx")
                self.assertEqual(build_road_graph(root, "fallback", "porto", provider="osmnx")["builder"], "osmnx")
                fallback.assert_called_once_with("porto")

    def test_road_gold_preserves_pinned_gold_and_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory).resolve()
            root = repo / "data/trajectories"
            root.mkdir(parents=True)
            csv = root / "train.csv"
            csv.write_text('TRIP_ID,TAXI_ID,TIMESTAMP,MISSING_DATA,POLYLINE\n'
                           't,1,1350000000,false,"[' + ','.join(['[-8.61,41.15]'] * 10) + ']"\n')
            build_layer(root, "test", "porto", "bronze", source=csv)
            build_layer(root, "test", "porto", "silver")
            gold = build_layer(root, "test", "porto", "gold")
            graph = root / "versions/test/road_graph/porto/drive.graphml"
            graph.parent.mkdir(parents=True)
            nx.write_graphml(self.graph(), graph)

            manifest = build(root, "test", "porto")
            self.assertEqual(manifest["counts"]["matched"], 10)
            roads = root / "versions/test/road_gold/porto"
            row = pl.read_parquet(roads / "shard_0000.parquet").row(0, named=True)
            self.assertEqual(row["seg_ids"], [0] + [1] * 10 + [0])
            self.assertEqual(row["n_tokens"], len(row["seg_ids"]))
            audit = audit_road_gold(roads, "porto")
            self.assertEqual(audit["spatial_tokens"], 10)
            self.assertEqual(audit["unmatched_fraction"], 0)
            verify_layer(gold, stage="gold", region="porto", version="test")
            verify_layer(roads, stage="road_gold", region="porto", version="test")
            with self.assertRaises(FileExistsError):
                build(root, "test", "porto")

            new_graph = root / "versions/new/road_graph/porto/drive.graphml"
            new_graph.parent.mkdir(parents=True)
            nx.write_graphml(self.graph(), new_graph)
            new_manifest = build(root, "new", "porto", input_version="test")
            new_roads = root / "versions/new/road_gold/porto"
            self.assertEqual(new_manifest["input_version"], "test")
            self.assertEqual(new_manifest["inputs"], manifest["inputs"])
            with patch("ops.deploy_trajectories.CODE", ()):
                bundle = bundle_files(repo, "new", ["porto"], road_gold=True)
            for layer in (gold, new_roads):
                self.assertIn((layer / "manifest.json").relative_to(repo), bundle)

            backbone = root / "backbone.pt"
            config = dict(BACKBONE_CONFIG, d_model=8, n_layers=1, n_heads=2)
            torch.save(dict(model=TrajectoryBackbone(**config).state_dict(), model_config=config), backbone)
            args = ["--road-gold", str(roads.parent), "--region", "porto", "--backbone", str(backbone),
                    "--batch", "1", "--cpu", "--checkpoint-every", "1"]
            expert_main([*args, "--steps", "2", "--out", str(root / "expert")])
            expert_main([*args, "--steps", "2", "--out", str(root / "resumed"), "--resume",
                         str(root / "expert/expert_step_000001.pt")])
            original = torch.load(root / "expert/expert_step_000002.pt", weights_only=True)
            resumed = torch.load(root / "resumed/expert_step_000002.pt", weights_only=True)
            for key in original["expert"]:
                torch.testing.assert_close(original["expert"][key], resumed["expert"][key], rtol=0, atol=0)

            silver = root / "versions/test/silver/porto"
            report = infer(gold, "porto", backbone, root / "demo", trajectory_id=row["trajectory_id"], silver=silver)
            self.assertEqual(len(report["spatial_nll"]), 10)
            self.assertFalse(report["calibrated"])
            self.assertEqual((root / "demo/route.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            expert_path = root / "expert/expert_step_000002.pt"
            report = infer(roads, "porto", backbone, root / "expert-demo", expert_path=expert_path)
            self.assertEqual(report["spatial_token_count"], 10)
            self.assertIn("expert_sha256", report["inputs"])
            new_args = [*args[:1], str(new_roads.parent), *args[2:]]
            expert_main([*new_args, "--steps", "1", "--out", str(root / "new-expert")])
            report = infer(new_roads, "porto", backbone, root / "new-expert-demo", silver=silver,
                           expert_path=root / "new-expert/expert_step_000001.pt")
            self.assertEqual(report["spatial_token_count"], 10)
            other = root / "other.pt"
            torch.save(dict(model=TrajectoryBackbone(**config).state_dict(), model_config=config), other)
            with self.assertRaisesRegex(ValueError, "does not match"):
                infer(roads, "porto", other, root / "wrong-expert", expert_path=expert_path)
            self.assertFalse((root / "wrong-expert").exists())
