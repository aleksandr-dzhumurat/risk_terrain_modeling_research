"""
H3 crime-probability pipeline (docs/archive/crime_h3_gnn_plan.md, ST-SHN: docs/archive/st_shn_implementation_plan.md).

    uv run -m crime_h3.run                       # all stages
    uv run -m crime_h3.run --stage osm graph     # selected stages, in pipeline order
    H3_RES=8 uv run -m crime_h3.run --stage cells osm prep graph   # another resolution

Stages: cells → osm → prep → graph → panel → baselines → gnn → stshn_tensor → stshn_baselines → stshn.
Outputs go to data/lima/h3/res<R>/ (ST-SHN: data/lima/h3/res<R>/stshn/).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from .common import log, out_dir, setup_logging

STAGES = {
    "cells": "build_cells", "osm": "osm_features", "prep": "prep_crimes", "graph": "build_graph",
    "panel": "build_panel", "baselines": "baselines", "gnn": "gnn.train",
    "stshn_tensor": "stshn.build_tensor", "stshn_baselines": "stshn.baselines_day", "stshn": "stshn.train",
    "stshn_v2": "stshn.v2.train",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", nargs="+", choices=[*STAGES, "all"], default=["all"])
    args = p.parse_args()
    setup_logging()
    todo = list(STAGES) if "all" in args.stage else [s for s in STAGES if s in args.stage]
    for s in todo:
        t = time.perf_counter()
        log.info("=== %s ===", s)
        # each stage in a fresh process: LightGBM and torch ship different OpenMP runtimes and deadlock
        # on macOS when both run in one process
        subprocess.run([sys.executable, "-c", f"from crime_h3.common import setup_logging; setup_logging(); "
                        f"import crime_h3.{STAGES[s]} as m; m.run()"], check=True)
        log.info("=== %s done in %.0fs ===", s, time.perf_counter() - t)
    log.info("outputs in %s", out_dir())


if __name__ == "__main__":
    main()
