"""Preview or publish an explicit native trajectory weight bundle to a new private Hub repo."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path


BACKBONE_KEYS = {"model", "model_config", "step"}
EXPERT_KEYS = {"expert", "contract", "step"}
CARD = Path(__file__).parent / "docs/hf_model_card.md"
SHA256 = re.compile(r"[a-f0-9]{64}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(destination, backbone, experts, card, *, expert_only=False):
    import torch

    from .config import BACKBONE_CONFIG

    def load(path, keys, state):
        doc = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(doc, dict) or not keys <= doc.keys() or type(doc["step"]) is not int or doc["step"] < 1:
            raise ValueError(f"Not a native {state} checkpoint: {path}")
        if not isinstance(doc[state], dict) or not doc[state] or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in doc[state].items()
        ):
            raise ValueError(f"Invalid tensor state: {path}")
        return doc

    base = load(backbone, BACKBONE_KEYS, "model")
    config = base["model_config"]
    if not isinstance(config, dict) or config.keys() != BACKBONE_CONFIG.keys() or any(
        type(v) is not int or v < 1 for v in config.values()
    ) or any(config[k] != BACKBONE_CONFIG[k] for k in ("vocab_size", "max_seq_len", "n_dt_buckets")):
        raise ValueError("Invalid native backbone configuration")
    target = destination / "backbone.pt"
    if expert_only:
        if not experts:
            raise ValueError("--expert-only requires at least one expert")
        backbone_hash = digest(backbone)
    elif base.keys() == BACKBONE_KEYS:
        shutil.copyfile(backbone, target)  # Preserve the bytes pinned by an expert.
    elif experts:
        raise ValueError("Expert bundles require the exact weights-only backbone used during expert training")
    else:
        torch.save({key: base[key] for key in sorted(BACKBONE_KEYS)}, target)
    if not expert_only:
        backbone_hash = digest(target)
    del base
    names = ["README.md"] if expert_only else ["backbone.pt", "README.md"]
    for path in experts:
        doc = load(path, EXPERT_KEYS, "expert")
        contract = doc["contract"]
        if (not isinstance(contract, dict) or contract.keys() - {"train_split"} !=
                {"region", "backbone_sha256", "road_gold_manifest_sha256", "seed", "batch", "device", "bf16"}
                or contract["region"] not in ("porto", "beijing") or contract["backbone_sha256"] != backbone_hash
                or not isinstance(contract["road_gold_manifest_sha256"], str)
                or not SHA256.fullmatch(contract["road_gold_manifest_sha256"])
                or type(contract["seed"]) is not int or type(contract["batch"]) is not int
                or contract["batch"] < 1 or contract["device"] not in ("cpu", "cuda")
                or type(contract["bf16"]) is not bool):
            raise ValueError(f"Expert contract does not match the native release or backbone: {path}")
        if "train_split" in contract:
            split = contract["train_split"]
            if (not isinstance(split, dict) or split.keys() != {"manifest_sha256", "train_sha256", "trips"}
                    or any(not isinstance(split[k], str) or not SHA256.fullmatch(split[k])
                           for k in ("manifest_sha256", "train_sha256"))
                    or type(split["trips"]) is not int or split["trips"] < 1):
                raise ValueError(f"Invalid expert train split provenance: {path}")
        name = f"expert_{contract['region']}.pt"
        if name in names:
            raise ValueError(f"Only one expert per city: {name}")
        torch.save({key: doc[key] for key in sorted(EXPERT_KEYS)}, destination / name)
        names.append(name)
    shutil.copyfile(card, destination / "README.md")
    checksums = {name: digest(destination / name) for name in names}
    (destination / "SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for name, sha in checksums.items()))
    return [*names, "SHA256SUMS"], checksums


def publish(repo, folder, names):
    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        raise ValueError("Install the Hub client with uv run --with huggingface-hub ...") from exc

    api = HfApi(endpoint="https://huggingface.co")
    api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=False)
    return api.create_commit(repo_id=repo, repo_type="model", commit_message="Publish native trajectory weights",
                             operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(folder / name))
                                         for name in names])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", required=True, help="unused namespace/model name")
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--expert", type=Path, action="append", default=[], help="optional; repeat for a second city")
    parser.add_argument("--expert-only", action="store_true", help="verify the required backbone but do not upload it")
    parser.add_argument("--card", type=Path, default=CARD, help="reviewed Markdown model card")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="create a new private repo and upload")
    mode.add_argument("--dry-run", action="store_true", help="preview only (the default)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo, re.ASCII):
        parser.error("--repo must be namespace/model")
    with tempfile.TemporaryDirectory(prefix="trajectory-release-") as tmp:
        folder = Path(tmp)
        try:
            names, sums = stage(folder, args.backbone, args.expert, args.card, expert_only=args.expert_only)
            print(json.dumps(dict(repo=args.repo, private=True, apply=args.apply, files=names, sha256=sums), indent=2),
                  flush=True)
            if args.apply:
                result = publish(args.repo, folder, names)
                print(result.commit_url)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
