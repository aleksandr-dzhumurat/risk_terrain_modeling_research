# Nebius CLI — GPU VM setup (eu-north1)

For the project runbook, see [docs/nebius_cli.md](docs/nebius_cli.md), including the separate
[Porto and Beijing VM training](docs/nebius_cli.md#porto-and-beijing-trajectory-training-on-an-existing-vm)
and [Serverless AI Jobs and S3](docs/nebius_cli.md#serverless-ai-jobs-and-s3-reference-workflow) sections.

Automated by `ops.setup_cloud` in this repo (create preemptible H100 VM, wait for IP, log it,
`--setup-remote` installs env + rsyncs `./data`).

## CLI version matters

The CLI must be **>= 0.12.306** (Nov 2026). Older builds (e.g. May 2026):
- have no `--follows-spot-price` flag → `Error: unknown flag` (exit 2)
- no way to set the pricing model at all → API rejects with
  `spec.pricing_model: pricing model must be specified for a preemptible instance` (exit 3)

Update:
```shell
curl -sSL https://storage.eu-north1.nebius.cloud/cli/install.sh | bash
nebius version --full
```

## Create a preemptible H100 VM

`--platform` / `--preset` / `--ssh-key` / `--image-family` flags do not exist.
Correct flags: `--resources-platform`, `--resources-preset`, SSH key via `--cloud-init-user-data`,
image via `--boot-disk-managed-disk-source-image-id`.

```shell
nebius compute instance create \
  --parent-id project-e00k4rxqpr00w5gx8c3ent \
  --name my-h100-vm \
  --resources-platform gpu-h100-sxm \
  --resources-preset 1gpu-16vcpu-200gb \
  --recovery-policy FAIL \
  --preemptible-on-preemption STOP \
  --follows-spot-price \
  --boot-disk-managed-disk-name my-h100-vm-disk \
  --boot-disk-managed-disk-type network_ssd \
  --boot-disk-managed-disk-size-gibibytes 100 \
  --boot-disk-managed-disk-source-image-id computeimage-e00vbaf7yyn7v8a6f3 \
  --boot-disk-attach-mode read_write \
  --network-interfaces '[{"name":"eth0","subnet_id":"vpcsubnet-e00kq5p36ty3gad3vf","ip_address":{},"public_ip_address":{}}]' \
  --cloud-init-user-data "$CLOUD_INIT" \
  --format json
```

`$CLOUD_INIT` injects the SSH public key (`--ssh-key` does not exist):
```yaml
#cloud-config
users:
  - name: ubuntu
    sudo: ALL=(ALL) NOPASSWD:ALL
    ssh_authorized_keys:
      - <contents of ~/.ssh/nebius1.pub>
```

## Image choice — match CUDA to your wheels

| Image ID | Image | Use for |
|---|---|---|
| `computeimage-e00vbaf7yyn7v8a6f3` | ubuntu24.04-**cuda13** | torch/nvidia `*-cu13` wheels (default in `ops.setup_cloud`) |
| `computeimage-e00ckjm576pedy5rwv` | ubuntu22.04-**cuda12** | torch cu12 wheels only |

A cuda12 image with CUDA-13 wheels installs fine, but `torch.cuda.is_available()` fails on the
old driver. Verify on the VM:
```shell
cd ~/project && .venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

## Platform verification

`gpu-h100-sxm` must show `"allowed_for_preemptibles": true`:
```shell
nebius compute platform list --parent-id project-e00k4rxqpr00w5gx8c3ent
```

## Gotchas

- The returned public IP has a `/32` suffix — strip it before use with SSH
  (`status.network_interfaces[0].public_ip_address.address`)
- Boot disks survive VM deletion — delete the disk explicitly or the next create fails with
  `AlreadyExists: disk with name ... already exists`
- A freshly created VM can appear RUNNING but never become SSH-reachable (Nebius terminates
  it internally). Just re-run — transient SSH states `timed out → refused → reset → ok` are normal
- Preemptible H100 (`gpu-h100-sxm`, 1gpu-16vcpu-200gb): ~$2.15/h vs $3.85/h on-demand
- Nebius may terminate a preemptible VM at any time (`--preemptible-on-preemption STOP` leaves it
  stopped, restartable; `--recovery-policy FAIL` deletes it on failure)

## Accessing S3 data as a local dir

### AI serverless jobs — native FUSE volumes

Buckets can be FUSE-mounted into a job's container **at infrastructure level, before the process
starts** — the container just sees a normal directory, no staging code:

```shell
nebius ai job create \
  --image cr.eu-north1.nebius.cloud/<registry>/<image>:latest \
  --volume s3://geo-trajectories:/app/data/gold:ro:nebius@nebius-s3-creds \
  --volume s3://geo-trajectories-checkpoints:/app/data/checkpoints:rw:nebius@nebius-s3-creds \
  --env S3_ENDPOINT_URL=https://storage.eu-north1.nebius.cloud \
  --platform gpu-h100-sxm \
  --preset 1gpu-16vcpu-200gb \
  --preemptible \
  --subnet-id vpcsubnet-e00kq5p36ty3gad3vf
```

Volume spec format: `s3://BUCKET:/path/in/container:MODE:PROFILE@SECRET_NAME`

- Credentials come from the `nebius-s3-creds` MysteryBox secret
  (`S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` keys) — `--env` vars do **not** reach the mount
- `PROFILE` is validated against the **local** `~/.aws/credentials` before submission but
  ignored at runtime (the runner uses the secret's keys)
- `ro` for training data, `rw` for checkpoints (written there, they survive job restarts and
  spot preemption)
- Mount failures are **silent** — the job dies with `Job failed before startup completed` (code 9)
  and no logs. Usual cause: the HMAC key doesn't cover the bucket (Nebius HMAC keys are
  bucket-scoped; generate a new key covering all buckets and recreate the secret)
- S3 buckets must exist before job submission (volumes are resolved upfront)

### Regular compute VMs — manual S3-FUSE mount

`nebius compute instance create` has **no** `--volume` S3 option. On a VM, mount the bucket
yourself with s3fs (or `rclone mount`) using the same credentials and endpoint:

```bash
# on the VM (ubuntu24.04)
sudo apt install s3fs
echo "ACCESS_KEY:SECRET_KEY" > ~/.passwd-s3fs && chmod 600 ~/.passwd-s3fs
mkdir -p ~/mnt/geo
s3fs geo-trajectories ~/mnt/geo \
  -o passwd_file=$HOME/.passwd-s3fs \
  -o url=https://storage.eu-north1.nebius.cloud \
  -o use_path_request_style \
  -o ro
```

Rule of thumb: **jobs** → native `--volume` mounts; **one-shot pipeline runs on a VM** (the
`ops.setup_cloud` flow) → plain `rsync` staging, which is simpler and faster than a FUSE mount.
