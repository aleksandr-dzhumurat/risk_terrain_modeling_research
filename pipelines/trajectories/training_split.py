"""Read the pinned training partition without opening calibration or test IDs."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq


def training_rows(split, region, stage, manifest_sha, shards):
    folder = split / region
    raw = (folder / "manifest.json").read_bytes()
    doc = json.loads(raw)
    if (doc.get("schema_version"), doc.get("policy"), doc.get("region")) != (
        1, "prospective_chronological_utc_v1", region
    ) or doc["inputs"][stage]["manifest_sha256"] != manifest_sha:
        raise ValueError(f"Train split does not match {stage} for {region}")
    part = folder / "train.parquet"
    with part.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if doc["files"][part.name] != sha:
        raise ValueError(f"Train IDs hash mismatch: {part}")
    ids = pq.ParquetFile(part).read(columns=["trajectory_id"]).column(0).to_pylist()
    remaining = set(ids)
    if not ids or None in remaining or len(ids) != len(remaining) or len(ids) != doc["counts"]["train"]:
        raise ValueError(f"Invalid or duplicate train IDs: {part}")
    allowed = {}
    for shard in shards:
        indices = []
        for i, trip in enumerate(pq.ParquetFile(shard).read(columns=["trajectory_id"]).column(0).to_pylist()):
            if trip in remaining:
                indices.append(i)
                remaining.remove(trip)
        allowed[shard] = pa.array(indices, type=pa.int32())
    if remaining:
        raise ValueError(f"{len(remaining)} train IDs absent from {stage} for {region}")
    return allowed, dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), train_sha256=sha, trips=len(ids))
