"""ST-SHN subpackage (docs/archive/st_shn_implementation_plan.md). Outputs go to data/lima/h3/res<R>/stshn/."""
from __future__ import annotations

import json
from pathlib import Path

from ..common import out_dir


def sdir() -> Path:
    d = out_dir() / "stshn"
    d.mkdir(parents=True, exist_ok=True)
    return d


def spath(name: str) -> Path:
    return sdir() / name


def save_json(obj, name: str) -> None:
    spath(name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
