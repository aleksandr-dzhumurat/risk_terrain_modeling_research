# Nebius CLI — GPU VM setup (eu-north1)

Automated by `ops.setup_cloud` in this repo (create preemptible H100 VM, wait for IP, log it,
`--setup-remote` installs env + rsyncs `./data`).

## Working pattern: create → run → check → pull → down

Every step is wrapped by `ops.setup_cloud`; run it through the project env
(plain `python3` lacks `python-dotenv`). The SSH key (`SSH_KEY` in `.env`, currently
`~/.ssh/nebius`) must support non-interactive authentication; a passphrase-protected key can be loaded into ssh-agent.

```shell
# 1. Create (or reuse) the VM: preemptible H100 + env (uv, osmium-tool) + ./data -> ~/project/data
uv run -m ops.setup_cloud --setup-remote

# 2. Run a pipeline stage: deploys code+data (make deploy-code/deploy-data), sets
#    GNN_DEVICE=cuda, appends to ~/project/<module>.log. NB: --run BLOCKS one ssh
#    session until the job exits — for hours-long trainings wrap it in nohup/tmux
#    on the VM (or run the whole command as a local background process), otherwise
#    an ssh disconnect kills the job.
uv run -m ops.setup_cloud --run --run-module crime_h3.run --run-args "--stage stshn"

# 3. Check periodically: pull fresh logs (rsyncs ~/project/*.log -> ./remote_logs/), combines with --run
uv run -m ops.setup_cloud --pull
ssh -i ~/.ssh/nebius ubuntu@<ip> 'tail -n 50 ~/project/crime_h3.run.log'   # or peek directly

# 4. After the run: pull logs + results (VM:~/project/<path> -> ./<path>)
uv run -m ops.setup_cloud --pull --pull-results --results-path data/lima/h3/res8/stshn

# 5. Down: ops.setup_cloud has NO teardown flag — delete the instance AND its boot disk
nebius compute instance list --parent-id project-e00k4rxqpr00w5gx8c3ent --format json   # -> metadata.id
nebius compute instance delete --id computeinstance-…
nebius compute disk list --parent-id project-e00k4rxqpr00w5gx8c3ent --format json      # disk survives VM!
nebius compute disk delete --id computedisk-…
```

Notes:
- **Reuse:** every command first tries the VM recorded in `cloud_setup.log`, then a cloud
  lookup by name — steps can be re-run in any order without recreating.
- **Preemption:** `--preemptible-on-preemption STOP` leaves the VM stopped (no public IP);
  the next `--run`/`--setup-remote` deletes it together with the disk and stages everything
  again. Only what was pulled with `--pull-results` survives.
- **Cost:** the VM bills ~$2.15/h while RUNNING, including idle time between steps —
  don't leave it up overnight without a job; step 5 is cheap and re-creating takes ~2 min.

## Make helpers (VM-related targets)

The Makefile wraps the same flow with one addition: it auto-parses the VM IP from the last
`is up` record in `cloud_setup.log` (`REMOTE_IP`) and reuses the ssh multiplex connection
(`ControlMaster`), so no flags are needed once `ops.setup_cloud` has run once.

| Target | What it does |
|---|---|
| `make deploy-code` | rsync code → `VM:project/` (excludes `.venv/`, `data/`, `references/`, `.env`, logs, maps) |
| `make deploy-data` | `ops.deploy_data`: rsync other layers with `--update`; replace remote Gold and its version history with the active local Gold snapshot |
| `make deploy` | deploy-code + deploy-data (what `uv run -m ops.setup_cloud --run` does before each job) |

`make deploy-code` does not delete remote files. To verify the wrapper-free layout on a VM,
use a fresh release directory rather than assuming a sync removed obsolete root scripts.
| `make attach [REMOTE_LOG=…]` | `tail -50 -f` on the VM: latest `~/project/*.log` or the named one |
| `make pull-tensorboard-log [H3_RES=<R>]` | rsync `VM:project/data/lima/h3/res*/tb/` → `./data/lima/h3/` (one res with `H3_RES`); `TB_REMOTE_DIR=<dir>` pulls an arbitrary remote dir → `./tb/` |
| `make tensorboard [TB_PORT=6006]` | pull-tensorboard-log + serve at http://localhost:6006; `SKIP_PULL=1` serves local logs only |
| `make prepare_dirs` | create the local dirs that receive pulled artifacts: `remote_logs/`, `tb/`, `data/lima/h3/res{7,8,9}` |

### Gold replacement semantics

`make deploy-data` stages the active local Gold snapshot and verifies checksums,
then removes remote `gold` and `versions/gold` and installs only that snapshot
with its active link. Local versions are preserved. Other layers use incremental
rsync; this is not a policy for deleting remote result/run directories.
`setup_remote` also refreshes Gold when the remote dataset already exists.

```shell
# Before every VM deployment
uv run python -m unittest discover -s tests
make deploy-code
make deploy-data DATA_SRC=./data/chicago/ REMOTE_DATA_DEST=project/data/chicago/
```

`--data-path data/chicago` scopes the setup/run dataset to Chicago; an unscoped
deployment may also send Lima data. Verify the selected data source and active
Gold version before deployment. VM IP/key come from configuration and the latest
`is up` entry in `cloud_setup.log`, not from historical addresses in reports.

Typical session:

```shell
make prepare_dirs                 # once: local dirs for pulls
uv run -m ops.setup_cloud --run --run-module crime_h3.run --run-args "--stage stshn"
make attach                       # watch the job live (or repeat while it runs)
make pull-tensorboard-log H3_RES=8
make tensorboard                  # inspect training curves
uv run -m ops.setup_cloud --pull --pull-results --results-path data/lima/h3/res8/stshn
```



## Logging (implementation)

Three layers, all in `ops.setup_cloud`:

1. **Local setup log — `cloud_setup.log`** (flag `--log`, append-only). The `Logger` class
   writes every `[cloud]` message to stdout *and* to the file with an ISO timestamp:
   `2026-11-13T19:39:52 [cloud] VM 'my-h100-vm' is up: id=… ip=…`.
   The last "is up" record is also **state, not just logging**: later runs parse it
   (`load_vm_from_log`, regex `VM '([^']+)' is up: id=(\S+) ip=(\S+)`) to reuse the VM
   without cloud API queries; if the logged VM no longer exists, the script falls back to
   a cloud lookup by name and re-creates. Only `[cloud]` lines land here — streamed job
   output and CLI JSON responses stay on stdout.

2. **Remote job log — `~/project/<module>.log` on the VM.** `run_pipeline` executes the job
   as `cd ~/project && … 2>&1 | tee -a ~/project/<module>.log`, so the output is
   (a) streamed live over ssh into your local console (prefixed with two spaces, stdout and
   stderr on separate threads by `_stream`), and (b) appended on the VM, surviving an ssh
   disconnect after the fact. Module name defines the file: `pipelines.lima.sidpol` (default) → `pipelines.lima.sidpol.log`,
   `crime_h3.run` → `crime_h3.run.log`. On a failed command `run()` raises with the last
   500 chars of stderr.

3. **Pulled logs — `./remote_logs/`.** `--pull` rsyncs `VM:~/project/*.log` into the local
   `remote_logs/` dir (created on first pull; `check=False` — no remote logs yet is not an
   error). `--run --pull` runs the job and fetches the fresh log in one go.

Caveats:
- `cloud_setup.log` has no rotation and also accumulates CLI retries — truncate freely
  between sessions, but keep the last `is up` line of the current VM (or delete the file
  entirely: the cloud lookup will still find the VM by name).
- Remote logs append (`tee -a`): a re-run of the same module grows the same file on the VM;
  `rsync` in `--pull` copies it whole, not just the delta.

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

## Porto and Beijing trajectory training on an existing VM

This workflow uses private VM disk, not S3 or Serverless AI Jobs. It does not replace
`~/project` or mutate earlier bundles. Run the full test suite locally and verify the VM's SSH
host key before transferring anything. See the [trajectory VM runbook](../pipelines/trajectories/docs/nebius_cli.md)
for CUDA setup, single-run commands, and resume.

From the repository root, choose an unused bundle name and preview the checksummed deployment:

```bash
OMP_NUM_THREADS=2 uv run python -m unittest discover -s tests
BUNDLE=traj-chrono-example
uv run -m ops.deploy_trajectories --version v2 --region all --road-gold \
  --holdout chronological-v1 --bundle "$BUNDLE"
uv run -m ops.deploy_trajectories --version v2 --region all --road-gold \
  --holdout chronological-v1 --bundle "$BUNDLE" --tdrive-transfer-authorized --apply
```

Use the T-Drive authorization flag only if your permission covers the chosen VM and all data
being transferred. The bundle contains Gold `v1`, Geofabrik Road Gold `v2`, the training code,
and each split manifest and `train.parquet`. Calibration and test **ID lists** are not included;
the pinned source shards still contain all trips. Both trainers explicitly filter to train IDs
and record their hashes. Phase 2 refuses a backbone from a different split.

On the VM, after `DEPLOY_VERIFIED`, launch from the new bundle using an unused queue ID:

```bash
cd ~/project/data/trajectories/bundles/traj-chrono-example
export VIRTUAL_ENV="$HOME/project/.venv"  # existing CUDA Torch, PyArrow and torch-geometric environment
QUEUE=chrono-example
nohup bash ops/trajectory_full_queue.sh "$QUEUE" > "$QUEUE.log" 2>&1 < /dev/null &
echo "$!" > "$QUEUE.pid"
```

One GPU runs the queue serially: five-step CUDA smoke tests and a 20,000-step backbone run
per city, then five-step CUDA smoke tests and a 5,000-step road expert per city. A failed stage
stops the queue without retry. Inspect `<queue>.log`, `queues/<queue>/run.status`, and the stage
logs under `runs/<queue>-<city>-<stage>/`. A successful queue has exit status `0` and the exact
marker `FULL_TRAJECTORY_QUEUE_DONE`. Copy completed checkpoints and logs off the VM and verify
their SHA-256 hashes. Training completion does not imply anomaly detection quality.

Run one watcher locally from the repository root to pull and verify completed stages:

```bash
uv run -m ops.watch_trajectory_queue traj-chrono-example chrono-example
```

The watcher checks immediately, then every five minutes by default, and writes logs, checkpoints,
and its verification summary under `data/trajectories/remote_logs/<queue>/`.

## Serverless AI Jobs and S3 (reference workflow)

The original Serverless orchestration stays in the
[reference checkout](../references/road_graph_anomalies_detection/). Use it to reproduce the
original container-based runs. It is not part of the [native trajectory VM workflow](#porto-and-beijing-trajectory-training-on-an-existing-vm),
which uses checksummed bundles on VM disk and enforces a chronological train split. The reference
jobs do not enforce that split; their checkpoints are not interchangeable with the native runs.

| Step | Reference workflow |
| --- | --- |
| Build and publish the image | Reference `Dockerfile` and Makefile: `build-local` and `push` for a local Docker build, or `build-remote` for the original remote builder. Review its provisioning and cleanup before using it. |
| Prepare storage and credentials | Create only the [required buckets](#creating-s3-buckets). Verify bucket access with the intended credentials, then configure the `nebius-s3-creds` MysteryBox secret. Keep the project, subnet, registry, and bucket settings specific to the deployment. |
| Submit jobs | Reference `run-cloud` runs Phase 1; `run-cloud-phase02` and `run-cloud-phase02-multi` run the original expert training. Inspect the expanded recipe with `make -n` from the configured reference checkout before submitting. |
| Check results | Follow the Serverless job ID in the Nebius CLI, verify its terminal state, and retrieve checkpoints from the configured S3 output bucket. The native VM watcher does not monitor Serverless job IDs. |

Use only data and artifacts approved for the selected Serverless project and buckets. Permission
to transfer T-Drive to the private VM does not authorize a Serverless or S3 transfer. See the
[archived Serverless runbook](../pipelines/trajectories/docs/archive/nebius_cli.md) for the original
configuration and troubleshooting; treat its resource IDs and bucket names as examples, not defaults
to apply to a different deployment.

### Creating S3 buckets

Use AWS CLI with a `nebius` profile configured with Nebius Object Storage HMAC credentials.
The credentials must have permission to create buckets. Use the endpoint for your project’s
region (`eu-north1` in this example). Do not commit access keys to the repository.

```shell
S3_ENDPOINT_URL=https://storage.eu-north1.nebius.cloud
BUCKET=geo-trajectories  # Replace with an available name if this one is taken.

aws s3 mb "s3://$BUCKET" --profile nebius --endpoint-url "$S3_ENDPOINT_URL"
aws s3 ls "s3://$BUCKET/" --profile nebius --endpoint-url "$S3_ENDPOINT_URL"
```

The second command checks that the profile can list objects in the bucket. An empty bucket
produces no output on success. For a Serverless job, also check access using the credentials
that will be stored in the MysteryBox secret for the mount.

The reference pipeline uses `geo-trajectories` for Gold data,
`geo-trajectories-road-enhanced` for road-enhanced Gold, `geo-trajectories-checkpoints`
for model checkpoints, and `geo-trajectories-code` for scripts. Create only the buckets
your job needs and update the `s3://` volume paths if you use different names. The current
[VM trajectory pipeline](trajectory_migration.md) stages data directly on disk and does not
require these buckets.

Source: [original Serverless Nebius CLI guide](../pipelines/trajectories/docs/archive/nebius_cli.md#L134).

### Accessing S3 data as a local dir

#### AI serverless jobs — native FUSE volumes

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
  --subnet-id "$SUBNET_ID"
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

#### Regular compute VMs — manual S3-FUSE mount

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
