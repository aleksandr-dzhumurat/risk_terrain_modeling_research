"""JSON outputs and stage metadata shared by Chicago ETL and the legacy model."""

import json
from pathlib import Path


def load_manifest(out: Path) -> dict:
    f = out / "metadata" / "run_manifest.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"runs": []}


def save_manifest(out: Path, entry: dict) -> None:
    m = load_manifest(out)
    m["runs"].append(entry)
    d = out / "metadata"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_manifest.json").write_text(json.dumps(m, indent=2, default=str))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
