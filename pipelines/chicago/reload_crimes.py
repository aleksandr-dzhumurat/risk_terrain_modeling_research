"""Reload Chicago Crimes into monthly Bronze JSON, retaining ALL public source fields.

Default window: [2023-01-01, 2026-01-01). No Silver/Gold rebuild, trips or OSM download.
Existing months are backed up before atomic replacement. Resume only explicitly with
--resume RUN_ID; successful months are reused only when their SHA-256 still matches.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile

from dotenv import load_dotenv

from .socrata import CRIMES_ID, SOCRATA, session

log = logging.getLogger("reload_chicago_crimes")
REQUIRED_FIELDS = {"id", "date", "primary_type", "description", "domestic", "arrest",
                   "community_area", "latitude", "longitude", "block", "location_description", "iucr"}


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, data):
    atomic_bytes(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def month_windows(start, end):
    if start.day != 1 or end.day != 1 or end <= start:
        raise ValueError("start/end must be first days of months, with end > start (end is exclusive)")
    cur = start
    while cur < end:
        nxt = (cur + dt.timedelta(days=32)).replace(day=1)
        yield cur, nxt
        cur = nxt


def get_json(client, url, params, token):
    response = client.get(url, params=params, headers={"X-App-Token": token} if token else {}, timeout=300)
    response.raise_for_status()
    return response.json()


def source_schema(client, token):
    metadata = get_json(client, f"{SOCRATA}/api/views/{CRIMES_ID}.json", {}, token)
    fields = [{"name": c["fieldName"], "type": c.get("dataTypeName")}
              for c in metadata["columns"] if not c["fieldName"].startswith(":")]
    missing = REQUIRED_FIELDS - {f["name"] for f in fields}
    if missing:
        raise ValueError(f"source schema is missing required fields: {sorted(missing)}")
    return fields


def fetch_month(client, start, end, token=None, page_size=50_000):
    url = f"{SOCRATA}/resource/{CRIMES_ID}.json"
    where = f"date >= '{start}T00:00:00' AND date < '{end}T00:00:00'"
    def count():
        value = get_json(client, url, {"$select": "count(*) AS n", "$where": where}, token)
        return int(value[0]["n"])
    expected = count()
    rows, last = [], -1
    while True:
        batch = get_json(client, url, {"$select": "*", "$where": f"({where}) AND id > {last}",
                                      "$order": "id ASC", "$limit": page_size}, token)
        if not isinstance(batch, list):
            raise ValueError(f"unexpected API response for {start:%Y-%m}")
        for row in batch:
            identifier = int(row["id"])
            if identifier <= last:
                raise ValueError("non-increasing/duplicate crime IDs; month not replaced")
            day = dt.date.fromisoformat(row["date"][:10])
            if not start <= day < end:
                raise ValueError("API returned an event outside the requested month")
            # Keep native values and omitted/null fields exactly as the API returned them.
            rows.append(row)
            last = identifier
        if len(batch) < page_size:
            break
    final_count = count()
    if len(rows) != expected or final_count != expected:
        raise ValueError(f"source changed or incomplete month {start:%Y-%m}: "
                         f"before={expected}, fetched={len(rows)}, after={final_count}; retry the run")
    if not rows:
        raise ValueError(f"empty month {start:%Y-%m}; refusing to replace Bronze")
    return rows, {"source_count_before": expected, "source_count_after": final_count}


def reload_month(client, out, run_id, start, end, token, page_size):
    month = f"{start:%Y-%m}"
    target = out / "bronze/crimes" / f"{month}.json"
    previous = sha256(target) if target.exists() else None
    began = utc_now()
    rows, counts = fetch_month(client, start, end, token, page_size)
    # Do not overwrite a month changed by another process while this download ran.
    current = sha256(target) if target.exists() else None
    if current != previous:
        raise RuntimeError(f"{target} changed during download; refusing replacement")
    backup = None
    if previous:
        backup = out / "bronze/crimes_archive" / run_id / f"{month}.{previous}.json"
        if not backup.exists():
            atomic_bytes(backup, target.read_bytes())
        if sha256(backup) != previous:
            raise RuntimeError("backup checksum mismatch; original month not replaced")
    write_json(target, rows)
    coordinate_rows = sum(r.get("latitude") is not None and r.get("longitude") is not None for r in rows)
    return {"status": "complete", "started_utc": began, "finished_utc": utc_now(),
        "window": [str(start), str(end)], "rows": len(rows), **counts,
        "path": str(target.relative_to(out)), "sha256": sha256(target),
        "previous_sha256": previous, "backup": str(backup.relative_to(out)) if backup else None,
        "rows_with_coordinates": coordinate_rows, "rows_without_coordinates": len(rows) - coordinate_rows}


def run(args):
    out = Path(args.out).resolve()
    run_id = args.resume or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("invalid run ID")
    manifest_path = out / "metadata/crimes_reload" / run_id / "manifest.json"
    if args.resume:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("dataset") != CRIMES_ID or manifest.get("select") != "*":
            raise ValueError("resume manifest belongs to another source/field selection")
        start, end = map(dt.date.fromisoformat, manifest["window"])
        if args.start is not None and args.start != start or args.end is not None and args.end != end:
            raise ValueError("resume window differs from the original run")
    else:
        start, end = args.start or dt.date(2023, 1, 1), args.end or dt.date(2026, 1, 1)
        manifest = {"run_id": run_id, "dataset": CRIMES_ID,
            "endpoint": f"{SOCRATA}/resource/{CRIMES_ID}.json", "select": "*",
            "window": [str(start), str(end)], "started_utc": utc_now(), "months": {},
            "note": "Retrospective public data; counts checked before/after each month, not an atomic source snapshot. "
                    "Existing Silver/Gold/models remain based on their previous inputs until explicitly rebuilt."}
    windows = list(month_windows(start, end))
    log.info("run_id=%s; window=[%s,%s); months=%d; out=%s", run_id, start, end, len(windows), out)
    if args.dry_run:
        print(json.dumps({"run_id": run_id, "select": "* (all public fields)",
            "required_fields": sorted(REQUIRED_FIELDS), "window": [str(start), str(end)],
            "targets": [str(out / "bronze/crimes" / f"{lo:%Y-%m}.json") for lo, _ in windows],
            "backups": str(out / "bronze/crimes_archive" / run_id),
            "manifest": str(manifest_path)}, indent=2))
        return
    # Exclusive per-run lock prevents two explicit resumes from racing.
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock = manifest_path.parent / ".lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"run is locked: {lock}; check that its process has stopped before removing this file")
    try:
        os.write(lock_fd, str(os.getpid()).encode())
        manifest["status"] = "running"
        manifest.pop("error", None)
        write_json(manifest_path, manifest)
        with session() as client:
            manifest["source_fields"] = source_schema(client, args.token)
            write_json(manifest_path, manifest)
            for lo, hi in windows:
                month = f"{lo:%Y-%m}"
                record = manifest["months"].get(month, {})
                target = out / "bronze/crimes" / f"{month}.json"
                if record.get("status") == "complete" and target.exists() and sha256(target) == record["sha256"]:
                    log.info("%s: verified completed month, reused", month)
                    continue
                log.info("%s: downloading all source fields", month)
                manifest["months"][month] = reload_month(client, out, run_id, lo, hi, args.token, args.page_size)
                write_json(manifest_path, manifest)
                log.info("%s: %d rows, %d with coordinates", month,
                         manifest["months"][month]["rows"], manifest["months"][month]["rows_with_coordinates"])
        manifest.update(status="complete", finished_utc=utc_now())
        write_json(manifest_path, manifest)
        log.info("Completed. Manifest: %s", manifest_path)
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=str(exc), updated_utc=utc_now())
        write_json(manifest_path, manifest)
        log.error("Resume with: uv run -m pipelines.chicago.reload_crimes --out %s --resume %s", out, run_id)
        raise
    finally:
        os.close(lock_fd)
        lock.unlink(missing_ok=True)


def main():
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/chicago")
    p.add_argument("--start", type=dt.date.fromisoformat, help="inclusive, first day of month; default 2023-01-01")
    p.add_argument("--end", type=dt.date.fromisoformat, help="exclusive, first day of month; default 2026-01-01")
    p.add_argument("--resume", metavar="RUN_ID", help="resume an existing run using its saved window")
    p.add_argument("--dry-run", action="store_true", help="show plan without network requests or file changes")
    p.add_argument("--page-size", type=int, default=50_000)
    p.add_argument("--token", default=os.environ.get("SOCRATA_APP_TOKEN"), help="optional; also loaded from .env")
    args = p.parse_args()
    if not 1 <= args.page_size <= 50_000:
        p.error("page-size must be between 1 and 50000")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run(args)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
