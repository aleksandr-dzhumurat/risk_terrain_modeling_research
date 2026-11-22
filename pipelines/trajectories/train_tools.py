"""Inspect pinned training inputs, plot native training logs, or export weights locally."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from .config import BACKBONE_CONFIG, BOS, EOS, GOLD_CONTRACT, MASK, MAX_SEQ_LEN


def capacity(gold, region, batch):
    import pyarrow.parquet as pq
    import torch

    from .backbone import TrajectoryBackbone
    from .train import gold_inputs

    shards, provenance = gold_inputs(gold, [region])
    with torch.device("meta"):
        model = TrajectoryBackbone(**BACKBONE_CONFIG)
    params = sum(parameter.numel() for parameter in model.parameters())
    if batch < 1:
        raise ValueError("batch must be positive")
    lengths = [0] * (MAX_SEQ_LEN + 1)
    padded = 0
    for shard in shards:
        pending = []
        for group in pq.ParquetFile(shard).iter_batches(columns=["n_tokens"]):
            for n in group.column(0).to_pylist():
                if n is None or not 3 <= n <= MAX_SEQ_LEN:
                    raise ValueError(f"Invalid Gold token length: {shard}")
                lengths[n] += 1
                pending.append(n)
                if len(pending) == batch:
                    padded += max(pending) * batch
                    pending.clear()
        if pending:
            padded += max(pending) * len(pending)
    rows = sum(lengths)
    if not rows:
        raise ValueError("No Gold training rows")
    tokens = sum(n * count for n, count in enumerate(lengths))

    def percentile(q):
        rank = max(1, math.ceil(q * rows))
        for n, count in enumerate(lengths):
            rank -= count
            if rank <= 0:
                return n

    return dict(inputs=provenance, shards=len(shards), rows=rows, parameters=params, batch=batch,
                total_tokens=tokens, token_lengths=dict(min=percentile(0), max=percentile(1),
                                                       mean=tokens / rows, p50=percentile(.50), p95=percentile(.95),
                                                       p99=percentile(.99)),
                stored_order_batch_slots=padded, stored_order_padding_fraction=(padded - tokens) / padded,
                fp32_weights_grads_adam_gib=round(16 * params / 2**30, 2),
                max_one_bf16_logits_tensor_gib=round(
                    2 * batch * BACKBONE_CONFIG["max_seq_len"] * BACKBONE_CONFIG["vocab_size"] / 2**30, 2),
                excludes="activations, second objective, optimizer temporaries, allocator and CUDA runtime")


def log_points(log):
    points = {}
    for line in log.read_text().splitlines():
        match = re.search(r"\bstep=(\d+)\s+loss=([\d.eE+-]+)\s", line)
        if match:
            points[int(match[1])] = float(match[2])
    if not points:
        raise ValueError("No native training loss records found")
    return sorted(points.items())


def log_metrics(log):
    records = []
    with log.open() as lines:
        for line in lines:
            fields = dict(word.split("=", 1) for word in line.split() if "=" in word)
            if "step" not in fields or "loss" not in fields:
                continue
            records.append((int(fields["step"]), {key: float(fields[key]) for key in
                            ("loss", "ar", "mtm", "grad", "lr", "steps_per_sec", "tokens_per_sec") if key in fields}))
    if not records:
        raise ValueError("No native training loss records found")
    if any(a[0] >= b[0] for a, b in zip(records, records[1:])):
        raise ValueError("Expected a single run with increasing steps, not a merged queue log")
    return records


def plot(log, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = log_metrics(log)
    panels = [(title, keys) for title, keys in (("Training loss", ("loss", "ar", "mtm")),
              ("Gradient norm (before clipping)", ("grad",)), ("Learning rate", ("lr",)),
              ("Measured steps/s", ("steps_per_sec",)), ("Measured input tokens/s", ("tokens_per_sec",)))
              if any(key in row for _, row in rows for key in keys)]
    fig, axes = plt.subplots(len(panels), 1, squeeze=False, figsize=(8, 2.8 * len(panels)))
    for (title, keys), axis in zip(panels, axes[:, 0]):
        for key in keys:
            points = [(step, row[key]) for step, row in rows if key in row]
            if points:
                axis.plot(*zip(*points), label=key)
        axis.set(xlabel="Step", ylabel=title)
        if len(axis.lines) > 1:
            axis.legend()
    fig.suptitle(log.parent.name)
    fig.tight_layout()
    with out.open("xb") as f:
        fig.savefig(f, format="png")
    plt.close(fig)


def audit_road_gold(snapshot, region):
    import pyarrow.parquet as pq

    from .experts import inputs
    from .train import COLUMNS

    shards, digest, nodes, _ = inputs(snapshot, region)
    raw = (snapshot / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Road Gold manifest changed during validation")
    manifest = json.loads(raw)
    trips = spatial = matched = 0
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(
            batch_size=512, columns=[*COLUMNS, "trajectory_id", "region", "seg_ids", "n_tokens"]
        ):
            for row in batch.to_pylist():
                n, tokens, ids = row["n_tokens"], row["h3_tokens"], row["seg_ids"]
                if (row["region"] != region or not row["trajectory_id"] or n is None or not 3 <= n <= MAX_SEQ_LEN
                        or any(row[k] is None or len(row[k]) != n for k in (*COLUMNS, "seg_ids"))
                        or tokens[0] != BOS or tokens[-1] != EOS or ids[0] != 0 or ids[-1] != 0
                        or any(type(t) is not int or not MASK < t < GOLD_CONTRACT["vocab_size"] for t in tokens[1:-1])
                        or any(type(i) is not int or not 0 <= i < len(nodes) for i in ids)):
                    raise ValueError(f"Invalid Road Gold row {row['trajectory_id']!r} in {shard}")
                trips += 1
                spatial += n - 2
                matched += sum(i != 0 for i in ids[1:-1])
    totals = dict(trips=trips, spatial_tokens=spatial, matched=matched, graph_nodes=len(nodes) - 1)
    if not spatial or any(manifest["counts"].get(k) != v for k, v in totals.items()):
        raise ValueError("Road Gold audit counts disagree with the manifest or the snapshot is empty")
    return dict(region=region, manifest_sha256=digest, shards=len(shards), **totals,
                unmatched=spatial - matched, unmatched_fraction=(spatial - matched) / spatial)


def export_weights(checkpoint, output):
    import torch

    src = torch.load(checkpoint, map_location="cpu", weights_only=True)
    keys = (("expert", "contract", "step") if "expert" in src else ("model", "model_config", "step"))
    data = {k: src[k] for k in keys}
    # Only explicit checkpoint keys; never copy source directories, optimizer state or credentials.
    with output.open("xb") as stream:
        torch.save(data, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sizing = sub.add_parser("capacity")
    sizing.add_argument("--gold", type=Path, required=True)
    sizing.add_argument("--region", choices=("porto", "beijing"), required=True)
    sizing.add_argument("--batch", type=int, default=2)
    plotter = sub.add_parser("plot")
    plotter.add_argument("log", type=Path)
    plotter.add_argument("out", type=Path, help="new PNG path")
    exporter = sub.add_parser("export-weights")
    exporter.add_argument("checkpoint", type=Path)
    exporter.add_argument("out", type=Path, help="new local checkpoint path; no upload")
    audit = sub.add_parser("audit-road-gold")
    audit.add_argument("--snapshot", type=Path, required=True, help="single-city Road Gold directory")
    audit.add_argument("--region", choices=("porto", "beijing"), required=True)
    args = parser.parse_args()
    if args.action == "capacity":
        if args.batch < 1:
            parser.error("batch must be positive")
        print(json.dumps(capacity(args.gold, args.region, args.batch), indent=2))
    elif args.action == "plot":
        plot(args.log, args.out)
    elif args.action == "audit-road-gold":
        print(json.dumps(audit_road_gold(args.snapshot, args.region), indent=2))
    else:
        export_weights(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
