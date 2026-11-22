"""Immutable Chicago Silver/Gold builds and active-version pointers.

 uv run -m pipelines.chicago.versions list --out data/chicago
 uv run -m pipelines.chicago.versions activate --layer silver --version VERSION
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile

log = logging.getLogger("chicago_versions")
ROOT = Path(__file__).resolve().parents[2]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def version_id():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def validate_version(version):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", version) or version in (".", ".."):
        raise ValueError("version must contain only letters, numbers, dots, underscores and hyphens")
    return version


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hashes(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def current_version(out, layer):
    pointer = out / layer
    if not pointer.exists():
        return None
    data = pointer.resolve()
    manifest = data.parent / "manifest.json"
    if data.name == "data" and manifest.exists():
        m = json.loads(manifest.read_text())
        if m.get("layer") == layer:
            return m["version"]
    return "unversioned"


def validate_snapshot(directory):
    m = json.loads((directory / "manifest.json").read_text())
    if m.get("status") != "complete":
        raise ValueError("cannot activate an incomplete version")
    if hashes(directory / "data") != m["outputs"]:
        raise ValueError(f"version files changed: {directory}")
    return m


def switch_pointer(out, layer, directory):
    pointer = out / layer
    if pointer.exists() and not pointer.is_symlink():
        # Preserve the old real directory once, before converting it into a pointer.
        legacy = out / "versions" / layer / ("legacy-" + version_id())
        legacy.mkdir(parents=True)
        old_hashes = hashes(pointer)
        # Copy first: a crash cannot strand the only original copy in a half-migration.
        shutil.copytree(pointer, legacy / "data")
        if hashes(legacy / "data") != old_hashes:
            raise RuntimeError("legacy snapshot verification failed")
        if (out / "reports").exists():
            shutil.copytree(out / "reports", legacy / "reports")
        write_json(legacy / "manifest.json", {"layer": layer, "version": legacy.name,
            "status": "complete", "kind": "legacy_snapshot", "created_utc": now(),
            "outputs": old_hashes, "lineage": "unknown (predates versioning)"})
        # Rename rather than delete the old directory; remove this redundant copy only
        # after the pointer has been installed. Recover it if pointer installation fails.
        original = out / ("." + layer + "-migration-" + version_id())
        pointer.rename(original)
        try:
            switch_pointer(out, layer, directory)
        except BaseException:
            original.rename(pointer)
            raise
        shutil.rmtree(original)
        return
    temp = out / ("." + layer + "-pointer-" + version_id())
    try:
        temp.symlink_to(os.path.relpath(directory / "data", out), target_is_directory=True)
        os.replace(temp, pointer)
    finally:
        temp.unlink(missing_ok=True)


def activate(out, layer, version):
    version = validate_version(version)
    directory = out / "versions" / layer / version
    m = validate_snapshot(directory)
    switch_pointer(out, layer, directory)
    # Preserve the old report entry points, while immutable reports remain in each version.
    for p in (directory / "reports").glob("*.md"):
        target = out / "reports" / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        shutil.copy2(p, tmp)
        os.replace(tmp, target)
    log.info("Active %s version: %s", layer, version)
    if layer == "gold" and m.get("silver_version") not in (None, current_version(out, "silver")):
        log.warning("Gold uses Silver %s; active Silver is %s", m.get("silver_version"), current_version(out, "silver"))


def check_crime_reload(out):
    manifests = sorted((out / "metadata/crimes_reload").glob("*/manifest.json"))
    if not manifests:
        return
    newest = max(manifests, key=lambda p: p.stat().st_mtime_ns)
    m = json.loads(newest.read_text())
    if m.get("status") != "complete":
        raise ValueError(f"latest crime reload is {m.get('status')}: {newest}; finish/resume it before Silver")
    for month, record in m.get("months", {}).items():
        target = out / "bronze/crimes" / f"{month}.json"
        if not target.exists() or digest(target) != record.get("sha256"):
            raise ValueError(f"crime Bronze differs from completed reload: {month}; reload before Silver")


def bronze_hashes(out):
    # Only inputs to Silver, not old archives or unrelated city files.
    paths = sorted((out / "bronze/crimes").glob("*.json"))
    paths += sorted((out / "bronze/trips").glob("*.json"))
    paths += [out / "bronze/boundaries/community_areas.json"]
    poi = out / "bronze/osm/poi.geojson"
    if poi.exists():
        paths.append(poi)
    return {str(p.relative_to(out)): digest(p) for p in paths}


def build_version(args, layer, builder, copy_current=False):
    """Build in isolation, verify provenance, then publish immutable data + pointer."""
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    version = validate_version(getattr(args, "version", None) or version_id())
    target = out / "versions" / layer / version
    if target.exists():
        raise ValueError(f"version already exists: {target}; choose a new --version")
    lock = out / ".layers.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"layer build/activation already locked: {lock}; check its process before removing a stale lock")
    staging = None
    try:
        os.write(lock_fd, str(os.getpid()).encode())
        if layer == "silver":
            check_crime_reload(out)
        pinned_silver = None
        silver_version = None
        if layer == "gold":
            requested = getattr(args, "silver_version", None)
            if requested:
                silver_dir = out / "versions/silver" / validate_version(requested)
                validate_snapshot(silver_dir)
                pinned_silver = silver_dir / "data"
                silver_version = requested
            else:
                pinned_silver = (out / "silver").resolve()
                silver_version = current_version(out, "silver")
                if silver_version == "unversioned":
                    raise ValueError("build versioned Silver before Gold (uv run -m pipelines.chicago.etl --stage silver)")
                if silver_version is None:
                    raise ValueError("Silver does not exist; build Silver first")
                validate_snapshot(pinned_silver.parent)
        inputs = bronze_hashes(out) if layer == "silver" else hashes(pinned_silver)
        source_silver = (out / "silver").resolve() if copy_current and (out / "silver").exists() else None
        if copy_current and source_silver is None:
            raise ValueError("build Silver first before updating its POI tables")
        parent_hashes = hashes(source_silver) if source_silver else None
        parent_version = current_version(out, "silver") if source_silver else None
        staging_root = out / ".layer_builds"
        staging_root.mkdir(exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f"{layer}-{version}-", dir=staging_root))
        (staging / "bronze").symlink_to(out / "bronze", target_is_directory=True)
        if pinned_silver:
            (staging / "silver").symlink_to(pinned_silver, target_is_directory=True)
        elif source_silver:
            shutil.copytree(source_silver, staging / "silver")
        # Gold appends its checks to Silver's report, pinned to that Silver version.
        report_parent = pinned_silver or source_silver
        reports_source = (report_parent.parent / "reports" if report_parent and
                          (report_parent.parent / "manifest.json").exists() else out / "reports")
        (staging / "reports").mkdir()
        for name in ("etl_quality.md", "poi_coverage.md"):
            f = reports_source / name
            if f.exists():
                shutil.copy2(f, staging / "reports" / name)
        build_args = copy.copy(args)
        build_args.out = str(staging)
        started = now()
        builder(build_args)
        after = bronze_hashes(out) if layer == "silver" else hashes(pinned_silver)
        if inputs != after or source_silver and hashes(source_silver) != parent_hashes:
            raise RuntimeError("inputs changed during build; new layer not published")
        if layer == "silver":
            check_crime_reload(out)
        data = staging / layer
        if not data.is_dir() or data.is_symlink() or not list(data.glob("*.parquet")):
            raise RuntimeError("builder did not produce Parquet data")
        target.mkdir(parents=True)
        shutil.move(str(data), target / "data")
        shutil.move(str(staging / "reports"), target / "reports")
        local_manifest = staging / "metadata/run_manifest.json"
        if local_manifest.exists():
            shutil.copy2(local_manifest, target / "build_details.json")
        manifest = {"version": version, "layer": layer, "status": "complete",
            "schema_version": 2 if layer == "silver" else 1, "started_utc": started,
            "finished_utc": now(), "stage": "poi" if copy_current else layer,
            "window": [str(args.start), str(args.end)], "inputs": inputs,
            "outputs": hashes(target / "data"), "silver_version": silver_version,
            "parent_silver_version": parent_version,
            "parent_silver_hashes": parent_hashes,
            "code_sha256": {name: digest(ROOT / name) for name in (
                "pipelines/chicago/versions.py", "pipelines/chicago/etl.py",
                "pipelines/chicago/constants.py", "pipelines/chicago/socrata.py",
                "pipelines/chicago/io.py")}}
        write_json(target / "manifest.json", manifest)
        activate(out, layer, version)
        return manifest
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        os.close(lock_fd)
        lock.unlink(missing_ok=True)


def list_versions(out):
    for layer in ("silver", "gold"):
        active = current_version(out, layer)
        for p in sorted((out / "versions" / layer).glob("*/manifest.json")):
            m = json.loads(p.read_text())
            print(f"{layer}\t{m['version']}\t{'active' if m['version']==active else '-'}"
                  f"\t{m.get('status')}\tsilver={m.get('silver_version') or '-'}")
        if active == "unversioned":
            print(f"{layer}\tunversioned\tactive\tlegacy directory")
    gold = out / "gold"
    if gold.is_symlink():
        m = json.loads((gold.resolve().parent / "manifest.json").read_text())
        if m.get("silver_version") and m["silver_version"] != current_version(out, "silver"):
            print("Gold is stale relative to active Silver; rebuild Gold or explicitly select matching versions.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("list", "activate"))
    p.add_argument("--out", default="data/chicago")
    p.add_argument("--layer", choices=("silver", "gold"))
    p.add_argument("--version")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out).resolve()
    if args.action == "list":
        list_versions(out)
    else:
        if not args.layer or not args.version:
            p.error("activate requires --layer and --version")
        lock = out / ".layers.lock"
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            activate(out, args.layer, args.version)
        finally:
            os.close(fd)
            lock.unlink(missing_ok=True)
        list_versions(out)


if __name__ == "__main__":
    main()
