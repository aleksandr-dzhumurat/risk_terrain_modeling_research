# Exporting and publishing native weights

Local export and Hub publishing are separate from VM training. The [original model card](archive/hf_model_card.md)
describes different weights and should not be used for native releases.

From the repository root, use a verified local checkpoint and a fresh output filename:

```bash
mkdir -p data/trajectories/exports
uv run -m pipelines.trajectories.train_tools export-weights \
  /path/to/ckpt_step_020000.pt data/trajectories/exports/porto-backbone.pt
uv run -m pipelines.trajectories.train_tools export-weights \
  /path/to/expert_step_005000.pt data/trajectories/exports/porto-road-expert.pt
```

The exporter keeps `model`, `model_config`, and `step` for a backbone, or `expert`, `contract`,
and `step` for an expert. It drops optimizer and RNG state, so keep the original checkpoints
for provenance and Phase 2 resume. It does not copy datasets, code, or credentials.

**Exporting the backbone changes its file hash.** A Phase 2 expert contract still refers to
the exact original backbone bytes. The native inference CLI rejects an expert paired with the
re-exported backbone even if the tensors match. Use the verified original backbone with the
expert; a backbone-only weight export can be used for Phase 1 inference.

## Preview or publish a Hub release

Preview locally first. No credentials, Hub client, or network are needed for a preview:

```bash
uv run -m pipelines.trajectories.hf_model_upload --repo your-org/native-porto \
  --backbone /path/to/ckpt_step_020000.pt --card /path/to/reviewed-card.md
```

The command stages the allowlisted files, reports their SHA-256 hashes, and removes the temporary
staging directory. It never includes optimizer or RNG state, datasets, or run directories.
After review, sign in with a Hugging Face credential with write permission and use:

```bash
uv run --with huggingface-hub -m pipelines.trajectories.hf_model_upload --repo your-org/native-porto \
  --backbone /path/to/ckpt_step_020000.pt --card /path/to/reviewed-card.md --apply
```

`--apply` creates a **new private** model repository and uploads the staged files in one commit.
It will not reuse an existing repository. If the upload fails after repository creation, inspect
the new repository before retrying. The uploader does not make repositories public.

Add `--expert` once per city to include road experts. A combined bundle requires the exact
**weights-only backbone file** used during expert training, so the uploader can preserve its hash
without including optimizer state. For an expert trained against a full checkpoint, pass that
original checkpoint for verification with `--backbone` and add `--expert-only --expert /path/to/expert.pt`.
This publishes only the expert weights, card, and checksums; recipients must obtain the exact
backbone and pinned Road Gold separately. Expert contracts are never rewritten.

Before any separately authorized release, verify artifact hashes, record the exact dataset and
graph lineage, and confirm the redistribution terms for each artifact, including any use of
T-Drive-derived material. Review an explicit allowlist of files; do not publish snapshots, run
directories, private route maps, or credentials by default. Adapt the [native model card](hf_model_card.md)
to the specific artifact and distinguish verified training completion from detection quality.
