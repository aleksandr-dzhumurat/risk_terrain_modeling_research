"""Train one road GAT expert with a frozen, strictly loaded Phase 1 backbone."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv

from .backbone import TrajectoryBackbone
from .config import BACKBONE_CONFIG, GOLD_CONTRACT, PAD
from .train import COLUMNS, batches


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class GeographicExpert(nn.Module):
    """Per-city road encoder and next-token projection (adapted from the MIT reference)."""

    def __init__(self, width, n_road_nodes, n_features, hidden=128, heads=4):
        super().__init__()
        self.road_id = nn.Embedding(n_road_nodes, hidden, padding_idx=0)
        self.entity_proj = nn.Linear(n_features, hidden)
        self.gat1 = GATConv(hidden, hidden // heads, heads=heads, dropout=0.1)
        self.gat2 = GATConv(hidden, hidden, heads=1, dropout=0.1)
        self.fuse = nn.Sequential(nn.Linear(width + hidden, width), nn.GELU(), nn.LayerNorm(width))
        self.tok_head = nn.Linear(width, width, bias=False)

    def road_context(self, x, edges):
        hidden = self.road_id.weight + self.entity_proj(x)
        hidden = self.gat2(self.gat1(hidden, edges).relu(), edges)
        return torch.cat((torch.zeros_like(hidden[:1]), hidden[1:]))

    def forward(self, hidden, seg_ids, road_context):
        return self.tok_head(self.fuse(torch.cat((hidden, road_context[seg_ids]), dim=-1)))


def token_scores(backbone, expert, batch, x, edges):
    """Return next-token negative log likelihood per valid target, not calibrated anomalies."""
    tok, dt, mod, dow = (batch[k] for k in ("tok", "dt", "mod", "dow"))
    target = tok[:, 1:]
    valid = target != PAD
    with torch.no_grad():
        features = backbone.trunk(tok[:, :-1], dt[:, :-1], mod[:, :-1], dow[:, :-1], is_causal=True)
    proj = expert(features[valid], batch["seg_ids"][:, :-1][valid], expert.road_context(x, edges))
    scores = F.cross_entropy(F.linear(proj, backbone.embed.tok.weight), target[valid], reduction="none")
    return scores, valid


def inputs(folder, region):
    manifest_path = folder / "manifest.json"
    raw = manifest_path.read_bytes()
    doc = json.loads(raw)
    if (doc.get("stage"), doc.get("schema_version"), doc.get("region")) != ("road_gold", 1, region):
        raise ValueError(f"Unexpected road Gold manifest: {manifest_path}")
    if any(doc["settings"].get(k) != v for k, v in GOLD_CONTRACT.items()):
        raise ValueError("Invalid road Gold tokenizer contract")
    shards = sorted(folder.glob("shard_*.parquet"))
    graph = folder / "road_graph.npz"
    if not shards or doc["files"].keys() != {p.name for p in [*shards, graph]}:
        raise ValueError("Unexpected road Gold files")
    for path in [*shards, graph]:
        if sha256(path) != doc["files"][path.name]:
            raise ValueError(f"Road Gold SHA-256 mismatch: {path}")
    with np.load(graph, allow_pickle=False) as packed:
        x, edges = packed["x"], packed["edge_index"]
    if (x.ndim != 2 or x.shape != (doc["counts"]["graph_nodes"] + 1, 6) or not np.isfinite(x).all()
            or np.any(x[0]) or edges.ndim != 2 or edges.shape[0] != 2 or not edges.size
            or not np.issubdtype(edges.dtype, np.integer) or edges.min() <= 0 or edges.max() >= len(x)):
        raise ValueError("Malformed road graph tensors")
    return shards, hashlib.sha256(raw).hexdigest(), torch.from_numpy(x).float(), torch.from_numpy(edges).long()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--road-gold", type=Path, required=True, help="road_gold directory containing region subdirectories")
    parser.add_argument("--region", choices=("porto", "beijing"), required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new run directory, even on resume")
    parser.add_argument("--resume", type=Path, help="local checkpoint from a prior Phase 2 run")
    parser.add_argument("--holdout", type=Path, help="split directory with per-city manifests and train.parquet")
    parser.add_argument("--steps", type=int, required=True, help="total steps including resumed ones")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="use explicitly for local smoke tests")
    args = parser.parse_args(argv)
    if min(args.steps, args.batch, args.checkpoint_every) < 1 or (not args.cpu and not torch.cuda.is_available()):
        parser.error("positive steps, batch, checkpoint interval and CUDA (or explicit --cpu) required")
    device = torch.device("cpu" if args.cpu else "cuda")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    shards, manifest_hash, x, edges = inputs(args.road_gold / args.region, args.region)
    x, edges = x.to(device), edges.to(device)

    digest = sha256(args.backbone)
    weights = torch.load(args.backbone, map_location="cpu", weights_only=True)
    allowed, split = None, None
    if args.holdout:
        from .training_split import training_rows

        allowed, split = training_rows(args.holdout, args.region, "road_gold", manifest_hash, shards)
        if weights.get("resume_contract", {}).get("train_splits") != {args.region: split}:
            raise ValueError("Backbone was not trained on the same pinned city train split")
        print(f"TRAIN_SPLIT {args.region} {json.dumps(split, sort_keys=True)}", flush=True)
    elif weights.get("resume_contract", {}).get("train_splits"):
        raise ValueError("A split-trained backbone requires --holdout for expert training")
    cfg = weights.get("model_config", BACKBONE_CONFIG)
    if any(cfg[k] != BACKBONE_CONFIG[k] for k in ("vocab_size", "max_seq_len", "n_dt_buckets")):
        raise ValueError("Backbone checkpoint tokenizer differs from road Gold")
    backbone = TrajectoryBackbone(**cfg)
    backbone.load_state_dict(weights["model"], strict=True)
    backbone.to(device).eval().requires_grad_(False)
    del weights
    expert = GeographicExpert(cfg["d_model"], x.size(0), x.size(1)).to(device)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=2e-4, weight_decay=0.05)
    contract = dict(region=args.region, backbone_sha256=digest, road_gold_manifest_sha256=manifest_hash,
                    seed=args.seed, batch=args.batch, device=device.type, bf16=bf16)
    if split:
        contract["train_split"] = split
    start = 0
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume["contract"] != contract:
            raise ValueError("Resume contract does not match this run")
        start = resume["step"]
        if not 0 < start < args.steps:
            raise ValueError("Resume step must precede the target step")
        expert.load_state_dict(resume["expert"], strict=True)
        optimizer.load_state_dict(resume["optim"])
        torch.set_rng_state(resume["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(resume["cuda_rng"])
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(contract, indent=2) + "\n")
    stream = batches(shards, args.batch, args.seed, start, allowed=allowed, columns=(*COLUMNS, "seg_ids"))
    print(f"EXPERT_START region={args.region} device={device} step={start}", flush=True)
    interval_start = time.perf_counter()
    interval_tokens, last_log = 0, start
    for step in range(start + 1, args.steps + 1):
        cpu_batch = next(stream)
        interval_tokens += int((cpu_batch["tok"] != PAD).sum())
        batch = {k: v.to(device) for k, v in cpu_batch.items()}
        ids = batch["seg_ids"]
        if (ids.min() < 0).item() or (ids.max() >= x.size(0)).item():
            raise ValueError("Road segment ID outside the pinned graph")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
            scores, _ = token_scores(backbone, expert, batch, x, edges)
            loss = scores.mean()
        if not torch.isfinite(loss).item():
            raise ValueError(f"Non-finite expert loss at step {step}")
        loss.backward()
        grad = nn.utils.clip_grad_norm_(expert.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 1 or step % 50 == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            elapsed = max(now - interval_start, 1e-9)
            print(f"expert={args.region} step={step} loss={loss.item():.4f} grad={grad.item():.3f} "
                  f"steps_per_sec={(step - last_log) / elapsed:.4g} tokens_per_sec={interval_tokens / elapsed:.4g}",
                  flush=True)
            interval_start, interval_tokens, last_log = now, 0, step
        if step == args.steps or step % args.checkpoint_every == 0:
            path = args.out / f"expert_step_{step:06d}.pt"
            save(path, dict(expert=expert.state_dict(), optim=optimizer.state_dict(), step=step,
                            contract=contract, rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None))
            print(f"CHECKPOINT_WRITTEN {path}", flush=True)
    print("EXPERT_DONE", flush=True)


if __name__ == "__main__":
    main()
