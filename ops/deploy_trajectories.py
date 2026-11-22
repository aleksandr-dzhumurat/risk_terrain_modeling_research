"""Plan or upload an immutable trajectory bundle to the training VM."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import tempfile
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE = (
    "ops/run_trajectory_training.sh",
    "ops/trajectory_full_queue.sh",
    "pipelines/trajectories/__init__.py",
    "pipelines/trajectories/backbone.py",
    "pipelines/trajectories/config.py",
    "pipelines/trajectories/experts.py",
    "pipelines/trajectories/infer.py",
    "pipelines/trajectories/train_tools.py",
    "pipelines/trajectories/train.py",
    "pipelines/trajectories/training_split.py",
)
SAFE_ID = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
LAYERS = ("bronze", "silver", "gold")
REGIONS = ("porto", "beijing")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_files(root, version, regions, all_layers=False, road_gold=False, holdout=None):
    base = Path("data/trajectories/versions") / version
    paths = {Path(path): None for path in CODE}
    for region in regions:
        input_version = version
        stages = LAYERS if all_layers else ("gold",)
        if road_gold:
            road_manifest = base / "road_gold" / region / "manifest.json"
            input_version = json.loads((root / road_manifest).read_bytes()).get("input_version", version)
            if not isinstance(input_version, str) or not re.fullmatch(SAFE_ID, input_version):
                raise ValueError(f"Wrong input version: {road_manifest}")
            stages = (*stages, "road_gold")
        source_base = base.parent / input_version
        for stage in stages:
            layer = (base if stage == "road_gold" else source_base) / stage / region
            manifest_file = layer / "manifest.json"
            raw = (root / manifest_file).read_bytes()
            manifest = json.loads(raw)
            if any(manifest.get(k) != v for k, v in dict(
                stage=stage, region=region, version=version if stage == "road_gold" else input_version, schema_version=1
            ).items()):
                raise ValueError(f"Wrong manifest identity: {manifest_file}")
            if all_layers and stage in ("silver", "gold"):
                parent = source_base / LAYERS[LAYERS.index(stage) - 1] / region / "manifest.json"
                if manifest["input"]["manifest_sha256"] != paths[parent]:
                    raise ValueError(f"Parent manifest changed: {parent}")
            if stage == "road_gold":
                for previous in ("silver", "gold") if all_layers else ("gold",):
                    parent = source_base / previous / region / "manifest.json"
                    if manifest["inputs"][f"{previous}_manifest_sha256"] != paths[parent]:
                        raise ValueError(f"Road Gold input manifest changed: {parent}")
            paths[manifest_file] = hashlib.sha256(raw).hexdigest()
            if not manifest["files"]:
                raise ValueError(f"Empty layer: {layer}")
            for name, expected in manifest["files"].items():
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                    raise ValueError(f"Unexpected filename: {layer / name}")
                paths[layer / name] = expected
        graph = base / "road_graph" / region
        graph_ml = graph / "drive.graphml"
        paths[graph_ml] = manifest["inputs"]["graph_sha256"] if road_gold else None
        graph_manifest = graph / "manifest.json"
        if region == "beijing" or (root / graph_manifest).is_file():
            raw = (root / graph_manifest).read_bytes()
            graph_meta = json.loads(raw)
            expected = graph_meta["files"]
            if road_gold and paths[graph_ml] != expected[graph_ml.name]:
                raise ValueError(f"Road Gold graph disagrees with graph manifest: {graph_ml}")
            names = ("drive.graphml",)
            if region == "beijing" and "provider" not in graph_meta:
                names += ("beijing.osm.pbf",)  # Historical bundle contract.
            for name in names:
                paths[graph / name] = expected[name]
            paths[graph_manifest] = hashlib.sha256(raw).hexdigest()
        if holdout:
            if not re.fullmatch(SAFE_ID, holdout):
                raise ValueError("Invalid holdout name")
            folder = base.parent.parent / "holdout" / holdout / region
            split_path = folder / "manifest.json"
            raw = (root / split_path).read_bytes()
            split = json.loads(raw)
            if split.get("region") != region or split.get("policy") != "prospective_chronological_utc_v1":
                raise ValueError(f"Invalid holdout manifest: {split_path}")
            for stage in ("gold", "road_gold") if road_gold else ("gold",):
                layer = (base if stage == "road_gold" else source_base) / stage / region / "manifest.json"
                if split["inputs"][stage]["manifest_sha256"] != paths[layer]:
                    raise ValueError(f"Holdout lineage mismatch: {layer}")
            paths[split_path] = hashlib.sha256(raw).hexdigest()
            paths[folder / "train.parquet"] = split["files"]["train.parquet"]
    if any(not (root / p).is_file() or (root / p).resolve() != root / p for p in paths):
        raise ValueError("Bundle requires regular files and must not traverse symlinks")
    checksums = {}
    for p, expected in sorted(paths.items()):
        digest = sha256(root / p)
        if expected is not None and digest != expected:
            raise ValueError(f"Checksum differs from manifest: {p}")
        checksums[p] = digest
    return checksums


def deploy(root, files, ssh, host, target):
    parent = target.rsplit("/", 1)[0]
    stage = f"{parent}/.upload-{uuid.uuid4().hex}"

    def remote(command):
        subprocess.run([*ssh, host, command], check=True)

    remote(f"umask 077; mkdir -p {parent} && test ! -e {target} && test ! -L {target} && mkdir {stage}")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sums = Path(tmp) / "SHA256SUMS"
            sums.write_text("".join(f"{digest}  {p.as_posix()}\n" for p, digest in files.items()))
            rsync = ["rsync", "-rt", "-e", shlex.join(ssh)]
            subprocess.run([*rsync, "--files-from=-", str(root) + "/", f"{host}:{stage}/"],
                           input="".join(f"{p.as_posix()}\n" for p in files), text=True, check=True)
            subprocess.run([*rsync, str(sums), f"{host}:{stage}/"], check=True)
        remote(f"(cd {stage} && sha256sum --strict --check --quiet SHA256SUMS) && "
               f"mv -T -n {stage} {target} && test ! -e {stage}")
    except (OSError, subprocess.CalledProcessError):
        print(f"Upload was not confirmed; check {stage} and {target} on the VM.", flush=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="ubuntu@89.169.127.219")
    parser.add_argument("--identity", type=Path, default=Path.home() / ".ssh/nebius")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--bundle", required=True, help="unique, immutable remote bundle ID")
    parser.add_argument("--region", choices=(*REGIONS, "all"), action="append",
                        help="repeat for multiple regions, or use all; default: porto")
    parser.add_argument("--all-layers", action="store_true", help="include Bronze and Silver; training only uses Gold")
    parser.add_argument("--road-gold", action="store_true", help="include pinned road features for Phase 2")
    parser.add_argument("--holdout", help="include a named holdout's manifest and train IDs only")
    parser.add_argument("--tdrive-transfer-authorized", action="store_true",
                        help="confirm you have permission for this VM transfer, including derivatives")
    parser.add_argument("--apply", action="store_true", help="actually connect and upload (default: offline plan)")
    args = parser.parse_args(argv)
    selected = set(args.region or ["porto"])
    regions = [region for region in REGIONS if region in selected or "all" in selected]
    if not all(re.fullmatch(SAFE_ID, x) for x in (args.version, args.bundle)):
        parser.error("invalid version or bundle ID")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*", args.host):
        parser.error("expected user@hostname or user@IPv4")
    if args.apply and "beijing" in regions and not args.tdrive_transfer_authorized:
        parser.error("T-Drive transfer (including Gold) requires --tdrive-transfer-authorized")
    target = f"project/data/trajectories/bundles/{args.bundle}"
    try:
        files = bundle_files(ROOT, args.version, regions, args.all_layers, args.road_gold, args.holdout)
        size = sum((ROOT / p).stat().st_size for p in files)
        print(f"{args.host}:{target}: {len(files)} files, {size / 2**30:.2f} GiB ({', '.join(regions)})", flush=True)
        if args.apply:
            identity = args.identity.expanduser().resolve(strict=True)
            ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-i", str(identity)]
            deploy(ROOT, files, ssh, args.host, target)
            print(f"DEPLOY_VERIFIED {target}", flush=True)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
