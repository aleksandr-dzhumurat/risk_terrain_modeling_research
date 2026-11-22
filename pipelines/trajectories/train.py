"""Pretrain the reference H3 backbone on pinned Gold shards (no road features)."""

import argparse
import hashlib
import json
import os
import random
import signal
import time
from contextlib import nullcontext
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from .backbone import TrajectoryBackbone, collate, lr_schedule
from .config import BACKBONE_CONFIG, GOLD_CONTRACT, MASK, PAD


COLUMNS = ("h3_tokens", "dt_buckets", "min_of_day", "day_of_week")


def losses(model, batch, point_rate=0.15, span_len=4):
    tok, dt, mod, dow = (batch[k] for k in ("tok", "dt", "mod", "dow"))
    real_cells = tok > MASK
    seeds = (torch.rand_like(tok, dtype=torch.float) < point_rate) & real_cells
    mask = seeds.clone()
    for offset in range(1, min(span_len, tok.size(1))):
        mask[:, offset:] |= seeds[:, :-offset]
    mask &= real_cells
    mtm_hidden = model.trunk(tok.masked_fill(mask, MASK), dt, mod, dow)
    mtm_logits = model.mtm_head(mtm_hidden[mask])
    # Summation over zero targets is zero; a mean with ignore_index would be NaN.
    mtm = F.cross_entropy(mtm_logits, tok[mask], reduction="sum") / mask.sum().clamp_min(1)

    labels = tok[:, 1:]
    valid = labels != PAD
    ar_hidden = model.trunk(tok[:, :-1], dt[:, :-1], mod[:, :-1], dow[:, :-1], is_causal=True)
    ar = F.cross_entropy(model.ar_head(ar_hidden[valid]), labels[valid], reduction="sum") / valid.sum().clamp_min(1)
    return ar, mtm


def batches(shards, batch_size, seed, offset=0, *, allowed=None, columns=COLUMNS):
    sizes = [((len(allowed[p]) if allowed is not None else pq.ParquetFile(p).metadata.num_rows)
              + batch_size - 1) // batch_size for p in shards]
    if not sum(sizes):
        raise ValueError("No training rows")
    epoch, offset = divmod(offset, sum(sizes))
    while True:
        order = list(range(len(shards)))
        random.Random(seed + epoch).shuffle(order)
        for i in order:
            if offset >= sizes[i]:
                offset -= sizes[i]
                continue
            table = pq.ParquetFile(shards[i]).read(columns=list(columns))
            rows = (table if allowed is None else table.take(allowed[shards[i]])).to_pylist()
            random.Random(f"{seed}/{epoch}/{i}").shuffle(rows)
            for j in range(offset * batch_size, len(rows), batch_size):
                yield collate(rows[j:j + batch_size])
            offset = 0
        epoch += 1


def gold_inputs(gold, regions, *, verify=False):
    shards, provenance = [], {}
    for region in regions:
        folder = gold / region
        raw = (folder / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        if (manifest.get("stage"), manifest.get("region"), manifest.get("schema_version")) != ("gold", region, 1):
            raise ValueError(f"Unexpected Gold manifest: {folder}")
        settings = manifest["settings"]
        if any(settings.get(k) != v for k, v in GOLD_CONTRACT.items()):
            raise ValueError(f"Incompatible tokenizer or timezone: {folder}")
        paths = sorted(folder.glob("shard_*.parquet"))
        if not paths or {p.name for p in paths} != manifest["files"].keys():
            raise ValueError(f"Gold shard list differs from manifest: {folder}")
        if verify:
            for path in paths:
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != manifest["files"][path.name]:
                        raise ValueError(f"Gold SHA-256 mismatch: {path}")
        shards.extend(paths)
        provenance[region] = {"version": manifest["version"], "manifest_sha256": hashlib.sha256(raw).hexdigest()}
    return shards, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new checkpoint directory")
    parser.add_argument("--region", choices=("porto", "beijing"), action="append", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--resume", type=Path, help="full native Phase 1 checkpoint; keep the original --steps target")
    parser.add_argument("--holdout", type=Path, help="split directory with per-city manifests and train.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="explicitly allow local CPU smoke tests")
    parser.add_argument("--tiny", action="store_true", help="small model for tests; not a full backbone")
    args = parser.parse_args(argv)
    if min(args.steps, args.batch, args.checkpoint_every) < 1:
        parser.error("steps, batch and checkpoint interval must be positive")
    if not args.cpu and not torch.cuda.is_available():
        parser.error("CUDA unavailable; CPU is only used when explicitly requested")
    device = torch.device("cpu" if args.cpu else "cuda")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)

    shards, provenance = gold_inputs(args.gold, sorted(set(args.region)), verify=True)
    allowed, splits = None, {}
    if args.holdout:
        from .training_split import training_rows

        allowed = {}
        for region, source in provenance.items():
            rows, splits[region] = training_rows(args.holdout, region, "gold", source["manifest_sha256"],
                                                 [p for p in shards if p.parent == args.gold / region])
            allowed.update(rows)
    model_config = BACKBONE_CONFIG.copy()
    if args.tiny:
        model_config.update(d_model=32, n_layers=1, n_heads=4)
    model = TrajectoryBackbone(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95))
    warmup = min(5000, max(1, args.steps // 10))
    contract = dict(schema_version=1, inputs=provenance, model_config=model_config, batch=args.batch,
                    seed=args.seed, steps=args.steps, warmup=warmup, device=device.type, bf16=bf16,
                    torch=str(torch.__version__))
    if splits:
        contract["train_splits"] = splits
        print(f"TRAIN_SPLITS {json.dumps(splits, sort_keys=True)}", flush=True)
    start = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("resume_contract") != contract:
            raise ValueError("Phase 1 resume contract differs or checkpoint predates exact resume")
        start = checkpoint["step"]
        if type(start) is not int or not 0 < start < args.steps:
            raise ValueError("Resume step must precede the original target step")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optim"])
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        del checkpoint

    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(inputs=provenance, model=model_config, args=vars(args), torch=torch.__version__,
                    device=str(device), bf16=bf16, resume_contract=contract, start_step=start)
    (args.out / "run.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    print(f"TRAIN_START device={device} bf16={bf16} regions={list(provenance)} shards={len(shards)} start={start}", flush=True)

    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    previous = signal.signal(signal.SIGTERM, request_stop)
    try:
        (args.out / "trainer.pid").write_text(f"{os.getpid()}\n")
        train_loop(args, model, optimizer, device, bf16, contract, shards, start, lambda: stop, allowed=allowed)
    finally:
        signal.signal(signal.SIGTERM, previous)


def train_loop(args, model, optimizer, device, bf16, contract, shards, start, stopping, *, allowed=None):
    stream = batches(shards, args.batch, args.seed, start, allowed=allowed)
    interval_start = time.perf_counter()
    interval_tokens, last_log = 0, start
    for step in range(start + 1, args.steps + 1):
        cpu_batch = next(stream)
        interval_tokens += int((cpu_batch["tok"] != PAD).sum())
        batch = {k: v.to(device) for k, v in cpu_batch.items()}
        lr = lr_schedule(max(1, step - 1), contract["warmup"], args.steps, 3e-4)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
            ar, mtm = losses(model, batch)
            loss = 0.6 * ar + 0.4 * mtm
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 1 or step == args.steps or step % 50 == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            elapsed = max(now - interval_start, 1e-9)
            print(f"step={step} loss={loss.item():.4f} ar={ar.item():.4f} mtm={mtm.item():.4f} "
                  f"grad={grad.item():.3f} lr={lr:.3g} steps_per_sec={(step - last_log) / elapsed:.4g} "
                  f"tokens_per_sec={interval_tokens / elapsed:.4g}", flush=True)
            interval_start, interval_tokens, last_log = now, 0, step
        interrupted = stopping()
        if interrupted or step == args.steps or step % args.checkpoint_every == 0:
            checkpoint = args.out / f"ckpt_step_{step:06d}.pt"
            staged = checkpoint.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optim=optimizer.state_dict(), step=step,
                             model_config=contract["model_config"], inputs=contract["inputs"],
                             resume_contract=contract, rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None), staged)
            staged.replace(checkpoint)
            print(f"CHECKPOINT_WRITTEN {checkpoint}", flush=True)
        if interrupted or (step == args.steps and stopping()):
            print(f"TRAIN_INTERRUPTED step={step}", flush=True)
            raise SystemExit(128 + signal.SIGTERM)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
