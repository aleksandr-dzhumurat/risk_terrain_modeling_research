# Native trajectory training on an existing Nebius VM

The trajectory workflow uses VM disk and checksum-verified rsync bundles. It does not provision
VMs or require S3, a container registry, or Serverless AI Jobs. For general VM administration,
see the [project Nebius guide](../../../docs/nebius_cli.md).

## Plan and publish a bundle

From the repository root, run the tests before deployment. Verify the VM's SSH host key against
a trusted source and add it to `known_hosts`; the deploy command enforces strict host-key checking.
The VM needs `uv`, `rsync`, GNU coreutils, CUDA, and enough disk for bundles and checkpoints.

```bash
uv run python -m unittest discover -s tests
uv run -m ops.deploy_trajectories --region porto --version v1 --bundle porto-backbone-example
uv run -m ops.deploy_trajectories --region porto --version v1 --bundle porto-backbone-example --apply
uv run -m ops.deploy_trajectories --region porto --version v2 --road-gold --bundle porto-expert-example
uv run -m ops.deploy_trajectories --region porto --version v2 --road-gold --bundle porto-expert-example --apply
```

Without `--apply` the plan verifies local input files and does not connect. Override the target
with `--host` and `--identity` if needed; check the plan before applying. The baseline bundle
contains Gold, the graph, and allowlisted training code. `--road-gold` includes Road Gold and
its pinned Gold lineage. `--all-layers` adds Bronze and Silver. Uploads stage and verify
`SHA256SUMS` before publishing to `~/project/data/trajectories/bundles/<bundle>/`; use unused names.
For Beijing (or `--region all`), add `--tdrive-transfer-authorized` to the apply command only if
your permission covers the selected VM and the transferred T-Drive data, including derived layers.

## Prepare the VM and launch

On the VM, create the environment once. Use PyTorch wheels compatible with the VM's CUDA driver.
Phase 2 needs `torch-geometric`; include `matplotlib` only if plotting or route rendering there.

```bash
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 "$HOME/project/.venv-trajectory"
uv pip install --python "$HOME/project/.venv-trajectory/bin/python" torch pyarrow torch-geometric
uv run --no-project --python "$HOME/project/.venv-trajectory/bin/python" python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'

cd ~/project/data/trajectories/bundles/porto-backbone-example
bash ops/run_trajectory_training.sh v1 backbone-smoke --region porto --steps 5 --batch 1
```

After the smoke run passes the checks below, use a separate run ID:

```bash
bash ops/run_trajectory_training.sh v1 backbone-full --region porto --steps 20000 --batch 2 --checkpoint-every 5000
```

For Phase 2, use the expert bundle and the SHA-256-verified final Phase 1 checkpoint:

```bash
cd ~/project/data/trajectories/bundles/porto-expert-example
BACKBONE="$HOME/project/data/trajectories/bundles/porto-backbone-example/runs/backbone-full/checkpoints/ckpt_step_020000.pt"
bash ops/run_trajectory_training.sh v2 expert-smoke --phase2 --region porto \
  --backbone "$BACKBONE" --steps 5 --batch 1
```

After success, launch with a new ID (for example `expert-full`) and `--steps 5000`. Use a
new run ID for resume too, with `--resume` pointing to a full expert checkpoint and `--steps`
giving the total target. Resume requires the same city, Road Gold, backbone bytes, batch, seed,
device type, and BF16 setting. The launcher is GPU-only and uses `$VIRTUAL_ENV` if set;
otherwise it uses `~/project/.venv-trajectory`.

### Resume an interrupted Phase 1 run

For a planned stop, verify that the PID in `runs/<run-id>/checkpoints/trainer.pid` still belongs
to the active Python trainer (it is not the launcher PID), then send that process `SIGTERM`.
Once the handler is installed, the trainer finishes the current step, writes a checkpoint,
logs `TRAIN_INTERRUPTED`, and exits with status `143`, not `TRAIN_DONE`. Abrupt loss of the VM
or `SIGKILL` cannot save a checkpoint; use the latest full checkpoint already copied off the VM.

From a bundle with identical Gold, start a different run ID and retain the original total
`--steps`, batch, seed, model configuration, PyTorch version, device type, and BF16 setting:

```bash
bash ops/run_trajectory_training.sh v1 backbone-resumed --region porto --steps 20000 --batch 2 \
  --checkpoint-every 5000 --resume /path/to/verified/ckpt_step_005000.pt
```

Only checkpoints written by the resume-capable trainer contain the needed RNG and training
contract. Older Phase 1 files still work for inference and as Phase 2 backbones. Exact replay
has been verified on CPU; bitwise CUDA reproducibility is not guaranteed.

## Verify and save results

The launcher returns a PID after detaching, not proof that training succeeded. Check
`runs/<run-id>/train.pid`, `train.log`, GPU activity, and `run.status`. Before starting a full
run, confirm exit status `0`, the exact `TRAIN_DONE` (Phase 1) or `EXPERT_DONE` (Phase 2) marker,
and the expected checkpoint in `checkpoints/`. On failure, retain logs and stop rather than
retrying blindly. Copy logs and completed checkpoints off the VM and compare SHA-256 against the
remote files. Preserve run IDs and the full checkpoints needed for resume.

See [verified run history](../../../docs/trajectory_migration.md) and the
[archived original Serverless guide](archive/nebius_cli.md).
