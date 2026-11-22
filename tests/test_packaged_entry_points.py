"""Checks for packaged entry points and their subprocess dispatch (no VM calls)."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class PackagedEntryPointTests(unittest.TestCase):
    def test_no_root_wrappers(self):
        names = ("chicago", "chicago_graph", "chicago_geo", "chicago_street", "chicago_versions",
                 "reload_chicago_crimes", "pipeline", "osm", "map", "pdf_to_md", "deploy_data", "setup_cloud")
        for path in (*(f"{name}.py" for name in names), "chicago_queue.sh"):
            with self.subTest(path=path):
                self.assertFalse((ROOT / path).exists())

    def test_repo_relative_lima_paths(self):
        from pipelines.lima import map as lima_map, osm, sidpol

        self.assertEqual(sidpol.ROOT, ROOT)
        self.assertEqual(osm.ROOT, ROOT)
        self.assertEqual(lima_map.ROOT, ROOT)
        self.assertEqual(sidpol.bronze_path(2023, 1),
                         ROOT / "data/lima/bronze/sidpol/anio=2023/mes=01/part-0.parquet")
        self.assertIs(sidpol.osm, osm)

    def test_chicago_research_module_help(self):
        for name in ("graph", "geo", "street"):
            with self.subTest(experiment=name):
                new = subprocess.check_output([sys.executable, "-m", f"research.chicago.{name}", "--help"],
                                              cwd=ROOT, text=True)
                self.assertIn("--stage", new)
                self.assertIn("--out", new)

    def test_etl_dispatches_to_research_modules(self):
        from pipelines.chicago import etl

        for stage in ("model", "graph", "graph-model"):
            with self.subTest(stage=stage), patch.object(sys, "argv", ["etl", "--stage", stage]), \
                    patch("research.chicago.legacy_model.run_model") as model, patch("subprocess.run") as run:
                etl.main()
                if stage == "model":
                    model.assert_called_once()
                    self.assertEqual(model.call_args.args[0].out, "data/chicago")
                    run.assert_not_called()
                else:
                    run.assert_called_once_with(
                        [sys.executable, "-m", "research.chicago.graph", "--out", "data/chicago",
                         "--stage", "build" if stage == "graph" else "model"], check=True)
                    model.assert_not_called()

    def test_reload_uses_repo_env_and_shared_session(self):
        from pipelines.chicago import reload_crimes, socrata

        self.assertIs(reload_crimes.session, socrata.session)
        with patch.object(sys, "argv", ["reload_crimes"]), \
                patch.object(reload_crimes, "load_dotenv") as load, patch.object(reload_crimes, "run"):
            reload_crimes.main()
        load.assert_called_once_with(ROOT / ".env")

    def test_graph_tabular_dispatch_uses_repo_root_and_resolved_output(self):
        from research.chicago import graph

        with patch.object(sys, "argv", ["graph", "--stage", "model", "--out", "output", "--boost-rounds", "2"]), \
                patch.object(graph, "neural") as neural, patch.object(graph.subprocess, "run") as run:
            graph.main()
        run.assert_called_once_with(
            [sys.executable, "-m", "research.chicago.graph", "--stage", "tabular",
             "--out", str(Path("output").resolve()), "--boost-rounds", "2"], cwd=ROOT, check=True)
        neural.assert_called_once()

    def test_cloud_data_deploy_invokes_module_without_changing_policy(self):
        with patch("shutil.which", return_value="/not-executed/nebius"), patch("dotenv.load_dotenv"):
            from ops import setup_cloud

        with patch.object(setup_cloud, "run") as run:
            setup_cloud.deploy_remote_data("127.0.0.1", Path("key"), "data/chicago", gold_only=True)
        run.assert_called_once_with(
            [sys.executable, "-m", "ops.deploy_data", "--source", str(ROOT / "data/chicago"),
             "--destination", "project/data/chicago", "--host", "ubuntu@127.0.0.1",
             "--ssh", setup_cloud.ssh_e(Path("key")), "--gold-only"], cwd=str(ROOT))

    def test_reload_dry_run_keeps_cwd_relative_paths(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp).resolve()
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            result = subprocess.run([sys.executable, "-m", "pipelines.chicago.reload_crimes", "--dry-run",
                                     "--end", "2023-02-01"], cwd=cwd, env=env, capture_output=True, text=True, check=True)
            plan = json.loads(result.stdout)
            self.assertEqual(plan["window"], ["2023-01-01", "2023-02-01"])
            self.assertEqual(plan["targets"], [str(cwd / "data/chicago/bronze/crimes/2023-01.json")])
            self.assertFalse((cwd / "data").exists())

    def test_cloud_default_run_uses_sidpol_module_and_log(self):
        with patch("shutil.which", return_value="/not-executed/nebius"), patch("dotenv.load_dotenv"):
            from ops import setup_cloud

        with patch.object(setup_cloud, "ssh_run", return_value=(0, "", "")) as ssh, \
                patch.object(setup_cloud, "ensure_remote_tools"), patch.object(setup_cloud, "run"), \
                patch.object(setup_cloud, "log"):
            setup_cloud.run_pipeline("127.0.0.1", Path("key"), "--stage silver")
        self.assertIn("uv run -m pipelines.lima.sidpol --stage silver", ssh.call_args.args[2])
        self.assertIn("tee -a ~/project/pipelines.lima.sidpol.log", ssh.call_args.args[2])
