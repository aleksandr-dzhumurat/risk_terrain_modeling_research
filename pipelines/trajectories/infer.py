"""Score one pinned trajectory offline and optionally render a GPS score map."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from .backbone import TrajectoryBackbone, collate
from .config import BACKBONE_CONFIG, BOS, EOS, GOLD_CONTRACT, MASK
from .train import COLUMNS


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(folder, stage, region, trajectory_id, columns):
    manifest_path = folder / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("stage"), manifest.get("region"), manifest.get("schema_version")) != (stage, region, 1):
        raise ValueError(f"Unexpected manifest: {manifest_path}")
    if stage != "silver" and any(manifest["settings"].get(k) != v for k, v in GOLD_CONTRACT.items()):
        raise ValueError("Incompatible tokenizer")
    prefix = "part" if stage == "silver" else "shard"
    shards = sorted(folder.glob(f"{prefix}_*.parquet"))
    expected = {p.name for p in shards}
    if stage == "road_gold":
        expected.add("road_graph.npz")
    if not shards or expected != manifest["files"].keys():
        raise ValueError(f"Snapshot file list differs from manifest: {folder}")
    for path in shards:
        if digest(path) != manifest["files"][path.name]:
            raise ValueError(f"Shard checksum differs: {path}")
        file = pq.ParquetFile(path)
        ids = file.read(columns=["trajectory_id"]).column(0).to_pylist()
        if trajectory_id is not None and trajectory_id not in ids:
            continue
        if ids:
            index = 0 if trajectory_id is None else ids.index(trajectory_id)
            row = file.read(columns=["trajectory_id", "region", *columns]).slice(index, 1).to_pylist()[0]
            if row["region"] != region:
                raise ValueError("Row region differs from manifest")
            return row, manifest, hashlib.sha256(raw).hexdigest()
    raise ValueError(f"Trajectory not found in {folder}: {trajectory_id}")


@torch.inference_mode()
def scores(model, row, device, expert_context=None):
    tokens = row["h3_tokens"]
    if (len(tokens) < 3 or len(tokens) != row["n_tokens"] or tokens[0] != BOS or tokens[-1] != EOS
            or any(not MASK < tok < model.embed.tok.num_embeddings for tok in tokens[1:-1])):
        raise ValueError("Unexpected token sequence")
    batch = {k: v.to(device) for k, v in collate([row]).items()}
    if expert_context is None:
        hidden = model.trunk(*(batch[k][:, :-1] for k in ("tok", "dt", "mod", "dow")), is_causal=True)
        nll = F.cross_entropy(model.ar_head(hidden[0]), batch["tok"][0, 1:], reduction="none")
    else:
        from .experts import token_scores

        expert, x, edges = expert_context
        if any(not 0 <= value < len(x) for value in row["seg_ids"]) or row["seg_ids"][0] != 0 or row["seg_ids"][-1] != 0:
            raise ValueError("Road node IDs do not match the graph")
        nll, _ = token_scores(model, expert, batch, x, edges)
    if nll.numel() != len(tokens) - 1 or not nll.isfinite().all().item():
        raise ValueError("Invalid next-token scores")
    return nll.tolist()


def map_png(gps, nll, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lons, lats = gps["lons"][:len(nll)], gps["lats"][:len(nll)]
    fig, axis = plt.subplots(layout="constrained")
    axis.plot(lons, lats, color="0.5", linewidth=1, zorder=1)
    points = axis.scatter(lons, lats, c=nll, cmap="viridis", zorder=2)
    axis.set(xlabel="Longitude", ylabel="Latitude", title="Trajectory: next-token surprise")
    fig.colorbar(points, ax=axis, label="Negative log likelihood (nats)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(snapshot, region, checkpoint, out, *, trajectory_id=None, silver=None, expert_path=None, device="cpu"):
    road = expert_path is not None
    stage = "road_gold" if road else "gold"
    fields = (*COLUMNS, "n_tokens", *(("seg_ids",) if road else ()))
    row, manifest, input_hash = select(snapshot, stage, region, trajectory_id, fields)
    backbone_hash = digest(checkpoint)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = ckpt.get("model_config", BACKBONE_CONFIG)
    if any(cfg[k] != BACKBONE_CONFIG[k] for k in ("vocab_size", "max_seq_len", "n_dt_buckets")):
        raise ValueError("Backbone checkpoint tokenizer differs from Gold")
    model = TrajectoryBackbone(**cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    del ckpt

    expert_context = None
    provenance = {"input_manifest_sha256": input_hash, "backbone_sha256": backbone_hash}
    if road:
        from .experts import GeographicExpert, inputs

        expert_ckpt = torch.load(expert_path, map_location="cpu", weights_only=True, mmap=True)
        contract = expert_ckpt["contract"]
        if any(contract.get(k) != v for k, v in dict(region=region, backbone_sha256=backbone_hash,
                                                     road_gold_manifest_sha256=input_hash).items()):
            raise ValueError("Expert checkpoint does not match region, backbone or road Gold")
        _, verified_input, x, edges = inputs(snapshot, region)
        if verified_input != input_hash:
            raise ValueError("Road Gold changed during validation")
        expert = GeographicExpert(cfg["d_model"], x.size(0), x.size(1))
        expert.load_state_dict(expert_ckpt["expert"], strict=True)
        expert_context = expert.to(device).eval(), x.to(device), edges.to(device)
        provenance["expert_sha256"] = digest(expert_path)
    nll = scores(model, row, device, expert_context)
    spatial = nll[:-1]  # EOS is a separate prediction, not a GPS point.
    gps = None
    if silver is not None:
        gps, silver_manifest, silver_hash = select(silver, "silver", region, row["trajectory_id"],
                                                  ("lons", "lats", "n_points"))
        expected = manifest["inputs"]["silver_manifest_sha256"] if road else manifest["input"]["manifest_sha256"]
        if silver_hash != expected or silver_manifest["version"] != manifest.get("input_version", manifest["version"]):
            raise ValueError("Silver does not match the snapshot lineage")
        if not len(spatial) <= gps["n_points"] == len(gps["lats"]) == len(gps["lons"]):
            raise ValueError("GPS positions do not align with spatial tokens")
        provenance["silver_manifest_sha256"] = silver_hash

    report = {"schema_version": 1, "region": region, "trajectory_id": row["trajectory_id"],
              "mode": stage, "score": "causal_next_token_nll_nats", "calibrated": False,
              "spatial_token_count": len(spatial), "spatial_nll": spatial,
              "mean_spatial_nll": sum(spatial) / len(spatial), "eos_nll": nll[-1], "inputs": provenance}
    out.mkdir(parents=True, exist_ok=False)
    if gps is not None:
        map_png(gps, spatial, out / "route.png")
    with (out / "scores.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="single region Gold or road Gold directory")
    parser.add_argument("--region", choices=("porto", "beijing"), required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--expert", type=Path, help="use a Phase 2 checkpoint and road Gold")
    parser.add_argument("--trajectory-id", help="exact ID; defaults to first trajectory in the snapshot")
    parser.add_argument("--silver", type=Path, help="matching single region Silver directory; writes an offline route map")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    try:
        result = run(args.snapshot, args.region, args.backbone, args.out, trajectory_id=args.trajectory_id,
                     silver=args.silver, expert_path=args.expert, device=args.device)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"INFERENCE_DONE {result['spatial_token_count']} spatial scores; {args.out}")


if __name__ == "__main__":
    main()
