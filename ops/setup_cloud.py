#!/usr/bin/env python3
"""
Create a preemptible H100 VM on Nebius via the CLI, wait for its public IP,
and save the IP to a log file.

One-time setup:
    ssh-keygen -t ed25519 -f ~/.ssh/nebius -C "nebius-cloud" -N ""

Usage:
    uv run python -m ops.setup_cloud
    uv run python -m ops.setup_cloud --name my-h100-vm --ssh-key ~/.ssh/nebius
    uv run python -m ops.setup_cloud --log cloud_setup.log --ssh-timeout 360
    uv run python -m ops.setup_cloud --setup-remote
    uv run python -m ops.setup_cloud --run
    uv run python -m ops.setup_cloud --run --run-args "--stage silver"
    uv run python -m ops.setup_cloud --run --run-module crime_h3.run
    uv run python -m ops.setup_cloud --run --run-module crime_h3.run --run-args "--stage gnn"
    uv run python -m ops.setup_cloud --pull
    uv run python -m ops.setup_cloud --run --pull
    uv run python -m ops.setup_cloud --pull-results
    uv run python -m ops.setup_cloud --run --run-module crime_h3.run --pull-results
    uv run python -m ops.setup_cloud --run --run-module pipelines.chicago.etl \
        --run-args "--stage model --out data/chicago" --data-path data/chicago \
        --pull --pull-results --results-path data/chicago    # train the Chicago model on the VM
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

VM_NAME = "my-h100-vm"
VM_USER = "ubuntu"
PROJECT_ID = "project-e00k4rxqpr00w5gx8c3ent"
SUBNET_ID = "vpcsubnet-e00kq5p36ty3gad3vf"
PLATFORM = "gpu-h100-sxm"
PRESET = "1gpu-16vcpu-200gb"
GPU_IMAGE_ID = "computeimage-e00vbaf7yyn7v8a6f3"
DISK_SIZE_GIB = "100"


def _find_bin(name: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    candidates = [
        Path.home() / ".nebius" / "bin" / name,
        Path("/usr/local/bin") / name,
        Path("/opt/homebrew/bin") / name,
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(
        f"'{name}' not found. "
        f"Install: curl -sSL https://storage.eu-north1.nebius.cloud/cli/install.sh | bash"
    )


NEBIUS = _find_bin("nebius")


class Logger:
    def __init__(self, log_file: Path) -> None:
        self.log_file = log_file

    def __call__(self, msg: str, prefix: str = "[cloud]") -> None:
        line = f"{prefix} {msg}"
        print(line, flush=True)
        with self.log_file.open("a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {line}\n")


log: Optional[Logger] = None

VM_RECORD_RE = re.compile(r"VM '([^']+)' is up: id=(\S+) ip=(\S+)")


def load_vm_from_log(log_file: Path, vm_name: str) -> Optional["tuple[str, str]"]:
    """Return (vm_id, ip) from the most recent 'is up' record of vm_name in the log."""
    if not log_file.exists():
        return None
    found: Optional["tuple[str, str]"] = None
    for line in log_file.read_text().splitlines():
        m = VM_RECORD_RE.search(line)
        if m and m.group(1) == vm_name:
            found = (m.group(2), m.group(3))
    return found


def _stream(stream, sink: list) -> None:
    for line in iter(stream.readline, b""):
        text = line.decode(errors="replace").rstrip()
        print(f"  {text}", flush=True)
        sink.append(text)


def run(cmd: list, check: bool = True, cwd: "Optional[str]" = None) -> "tuple[int, str, str]":
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
    out_lines: list = []
    err_lines: list = []
    t_out = threading.Thread(target=_stream, args=(proc.stdout, out_lines))
    t_err = threading.Thread(target=_stream, args=(proc.stderr, err_lines))
    t_out.start()
    t_err.start()
    proc.wait()
    t_out.join()
    t_err.join()

    if check and proc.returncode != 0:
        detail = ("\n".join(err_lines) or "\n".join(out_lines)).strip()[-500:]
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(str(c) for c in cmd)}\n  stderr: {detail}"
        )
    return proc.returncode, "\n".join(out_lines), "\n".join(err_lines)


def ssh_opts() -> list:
    return [
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=10",
        "-o", "ControlMaster=auto",
        "-o", "ControlPath=~/.ssh/cm-nebius-%C",
        "-o", "ControlPersist=10m",
    ]


def ssh_e(key: Path) -> str:
    return shlex.join(["ssh", "-i", str(key), *ssh_opts()])


def ssh_run(ip: str, key: Path, cmd: str, check: bool = True) -> "tuple[int, str, str]":
    return run(
        [
            "ssh",
            "-i", str(key),
            *ssh_opts(),
            f"{VM_USER}@{ip}",
            cmd,
        ],
        check=check,
    )


def verify_platform() -> None:
    rc, stdout, _ = run(
        [NEBIUS, "compute", "platform", "list", "--parent-id", PROJECT_ID, "--format", "json"],
        check=False,
    )
    if rc != 0:
        log("Could not list platforms, skipping verification")
        return
    try:
        items = json.loads(stdout).get("items", [])
    except json.JSONDecodeError:
        log("Could not parse platform list, skipping verification")
        return
    names = [i.get("metadata", {}).get("name", "") for i in items]
    if PLATFORM not in names:
        raise RuntimeError(f"Platform '{PLATFORM}' not available in project (found: {names})")
    log(f"Platform '{PLATFORM}' verified as available")


def cleanup_stale_resources(vm_name: str) -> None:
    found = False
    rc, stdout, _ = run(
        [NEBIUS, "compute", "instance", "list", "--parent-id", PROJECT_ID, "--format", "json"],
        check=False,
    )
    if rc == 0:
        for item in json.loads(stdout).get("items", []):
            if item["metadata"].get("name") == vm_name:
                vm_id = item["metadata"]["id"]
                log(f"Removing stale VM {vm_id}...")
                run([NEBIUS, "compute", "instance", "delete", "--id", vm_id], check=False)
                found = True
    rc, stdout, _ = run(
        [NEBIUS, "compute", "disk", "list", "--parent-id", PROJECT_ID, "--format", "json"],
        check=False,
    )
    if rc == 0:
        for item in json.loads(stdout).get("items", []):
            if item["metadata"].get("name") == f"{vm_name}-disk":
                disk_id = item["metadata"]["id"]
                log(f"Removing stale disk {disk_id}...")
                run([NEBIUS, "compute", "disk", "delete", "--id", disk_id], check=False)
                found = True
    if found:
        log("Waiting 15s for Nebius API to settle after cleanup...")
        time.sleep(15)


def create_vm(vm_name: str, ssh_key: Path) -> str:
    pub_key_path = ssh_key.with_suffix(".pub")
    if not pub_key_path.exists():
        raise FileNotFoundError(f"SSH public key not found: {pub_key_path}")
    pub_key = pub_key_path.read_text().strip()

    cloud_init = (
        f"#cloud-config\nusers:\n  - name: {VM_USER}\n"
        f"    sudo: ALL=(ALL) NOPASSWD:ALL\n    ssh_authorized_keys:\n      - {pub_key}\n"
    )
    network_interfaces = json.dumps([{
        "name": "eth0",
        "subnet_id": SUBNET_ID,
        "ip_address": {},
        "public_ip_address": {},
    }])

    _, stdout, _ = run([
        NEBIUS, "compute", "instance", "create",
        "--parent-id", PROJECT_ID,
        "--name", vm_name,
        "--resources-platform", PLATFORM,
        "--resources-preset", PRESET,
        "--recovery-policy", "FAIL",
        "--preemptible-on-preemption", "STOP",
        "--follows-spot-price",
        "--boot-disk-managed-disk-name", f"{vm_name}-disk",
        "--boot-disk-managed-disk-type", "network_ssd",
        "--boot-disk-managed-disk-size-gibibytes", DISK_SIZE_GIB,
        "--boot-disk-managed-disk-source-image-id", GPU_IMAGE_ID,
        "--boot-disk-attach-mode", "read_write",
        "--network-interfaces", network_interfaces,
        "--cloud-init-user-data", cloud_init,
        "--format", "json",
    ])
    vm_id = json.loads(stdout)["metadata"]["id"]
    log(f"VM created: {vm_id}")
    return vm_id


def get_vm_ip(vm_id: str, timeout: int = 300) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        rc, stdout, _ = run(
            [NEBIUS, "compute", "instance", "get", "--id", vm_id, "--format", "json"],
            check=False,
        )
        if rc == 0:
            try:
                ifaces = json.loads(stdout)["status"]["network_interfaces"]
                ip = ifaces[0]["public_ip_address"]["address"].split("/")[0]
                if ip:
                    log(f"Public IP: {ip}")
                    return ip
            except (KeyError, IndexError, json.JSONDecodeError):
                pass
        time.sleep(10)
    raise TimeoutError("Timed out waiting for VM public IP")


def wait_for_ssh(ip: str, key: Path, timeout: int = 360) -> bool:
    log(f"Waiting for SSH (VM boot takes 1-2 min; timeouts/refusals during the wait are normal)...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        rc, _, _ = ssh_run(ip, key, "echo ok", check=False)
        if rc == 0:
            log("SSH ready")
            return True
        time.sleep(10)
    log("WARNING: SSH not reachable within timeout — VM may still be booting "
        "or was terminated internally; re-run the script if it stays unreachable")
    return False


def find_vm_by_name(vm_name: str) -> Optional[str]:
    rc, stdout, _ = run(
        [NEBIUS, "compute", "instance", "list", "--parent-id", PROJECT_ID, "--format", "json"],
        check=False,
    )
    if rc != 0:
        return None
    try:
        items = json.loads(stdout).get("items", [])
    except json.JSONDecodeError:
        return None
    for item in items:
        if item["metadata"].get("name") == vm_name:
            return item["metadata"]["id"]
    return None


def get_boot_image_id(vm_id: str) -> Optional[str]:
    rc, stdout, _ = run(
        [NEBIUS, "compute", "instance", "get", "--id", vm_id, "--format", "json"],
        check=False,
    )
    if rc != 0:
        return None
    try:
        return json.loads(stdout)["spec"]["boot_disk"]["managed_disk"]["spec"]["source_image_id"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return None


def reuse_existing_vm(vm_name: str, ssh_key: Path) -> Optional["tuple[str, str]"]:
    vm_id = find_vm_by_name(vm_name)
    if not vm_id:
        return None
    boot_image = get_boot_image_id(vm_id)
    if boot_image and boot_image != GPU_IMAGE_ID:
        log(f"Existing VM uses image {boot_image}, but this setup expects {GPU_IMAGE_ID}, recreating...")
        return None
    log(f"Found existing VM {vm_id}, checking reachability...")
    try:
        ip = get_vm_ip(vm_id, timeout=30)
    except TimeoutError:
        log("Existing VM has no public IP, recreating...")
        return None
    deadline = time.time() + 60
    while time.time() < deadline:
        rc, _, _ = ssh_run(ip, ssh_key, "echo ok", check=False)
        if rc == 0:
            log(f"Reusing running VM {vm_id} at {ip}")
            return vm_id, ip
        time.sleep(10)
    log("Existing VM not reachable over SSH, recreating...")
    return None


def ensure_remote_tools(ip: str, ssh_key: Path) -> None:
    rc, _, _ = ssh_run(ip, ssh_key, "command -v osmium", check=False)
    if rc != 0:
        log("Installing osmium-tool on remote (required by the OSM stage)...")
        ssh_run(ip, ssh_key, "sudo apt-get update -qq && sudo apt-get install -y osmium-tool")


def deploy_remote_data(ip: str, ssh_key: Path, data_path: str, gold_only: bool = False) -> None:
    """Use the same Gold-replacement policy as make deploy-data."""
    from .deploy_data import remote_path
    root = ROOT
    destination = remote_path(f"project/{data_path}")
    command = [sys.executable, "-m", "ops.deploy_data", "--source", str(root / data_path),
               "--destination", destination, "--host", f"{VM_USER}@{ip}", "--ssh", ssh_e(ssh_key)]
    if gold_only:
        command.append("--gold-only")
    run(command, cwd=str(root))


def setup_remote(ip: str, ssh_key: Path, data_path: str = "data") -> None:
    log("Setting up remote environment...")
    project_root = ROOT
    uv_prefix = "export PATH=$HOME/.local/bin:$PATH"

    rc, _, _ = ssh_run(ip, ssh_key, "command -v uv || test -x ~/.local/bin/uv", check=False)
    if rc != 0:
        log("Installing uv on remote...")
        ssh_run(
            ip, ssh_key,
            "command -v curl >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y curl)",
        )
        ssh_run(ip, ssh_key, "curl -LsSf https://astral.sh/uv/install.sh | sh")

    ssh_run(ip, ssh_key, "mkdir -p ~/project")

    ensure_remote_tools(ip, ssh_key)

    files = [
        f for f in ("requirements.txt", "pyproject.toml", "uv.lock", ".python-version")
        if (project_root / f).exists()
    ]
    if files:
        log(f"Syncing {', '.join(files)} to remote ~/project/...")
        run(
            [
                "rsync", "-av",
                "-e", ssh_e(ssh_key),
                *[str(project_root / f) for f in files],
                f"{VM_USER}@{ip}:project/",
            ],
        )
        if "requirements.txt" in files:
            log("Creating venv and installing requirements.txt (like 'create-env')...")
            ssh_run(
                ip, ssh_key,
                f"cd ~/project && {uv_prefix} && uv venv --python 3.12 && uv pip install -r requirements.txt",
            )
        else:
            log("Installing environment from lockfile (uv sync)...")
            ssh_run(ip, ssh_key, f"cd ~/project && {uv_prefix} && uv sync")
    else:
        log("No requirements.txt or pyproject.toml found locally, skipping env install")

    from .deploy_data import remote_path
    remote_data = remote_path(f"project/{data_path}")
    rc, _, _ = ssh_run(ip, ssh_key, shlex.join(["test", "-d", remote_data]), check=False)
    if rc == 0:
        if (project_root / data_path).is_dir():
            log(f"Remote ~/{remote_data} exists; refreshing active Gold snapshots only")
            deploy_remote_data(ip, ssh_key, data_path, gold_only=True)
        else:
            log(f"No local ./{data_path}; keeping existing remote data")
    elif (project_root / data_path).is_dir():
        log(f"Remote ~/{remote_data} not found, deploying ./{data_path} ...")
        deploy_remote_data(ip, ssh_key, data_path)
    else:
        log(f"No local ./{data_path} dir, creating empty ~/project/{data_path} on remote")
        ssh_run(ip, ssh_key, shlex.join(["mkdir", "-p", remote_data]))

    log("Remote setup complete")


def run_pipeline(ip: str, ssh_key: Path, run_args: str, module: str = "pipelines.lima.sidpol",
                 data_path: str = "data") -> None:
    project_root = ROOT

    rc, _, _ = ssh_run(ip, ssh_key, "test -d project/.venv", check=False)
    if rc != 0:
        log("Remote env missing, running setup first...")
        setup_remote(ip, ssh_key, data_path)

    ensure_remote_tools(ip, ssh_key)

    log("Deploying code (make deploy-code)...")
    run(["make", "deploy-code", f"REMOTE_HOST={VM_USER}@{ip}", f"SSH_KEY={ssh_key}"], cwd=str(project_root))

    log(f"Deploying data (make deploy-data, DATA_SRC=./{data_path}/)...")
    run(["make", "deploy-data", f"REMOTE_HOST={VM_USER}@{ip}",
         f"DATA_SRC={project_root / data_path}/", f"REMOTE_DATA_DEST=project/{data_path}/", f"SSH_KEY={ssh_key}"],
        cwd=str(project_root))

    log(f"Running {module} on remote...")
    if module.endswith(".py"):
        run_cmd = f"uv run {module} {run_args}".rstrip()
    else:
        run_cmd = f"uv run -m {module} {run_args}".rstrip()
    remote_log = f"~/project/{Path(module).name}.log"
    inner = (
        f"set -o pipefail; "
        f"cd ~/project && export PATH=$HOME/.local/bin:$PATH && export GNN_DEVICE=cuda && "
        f"{run_cmd} 2>&1 | tee -a {remote_log}"
    )
    ssh_run(ip, ssh_key, f"bash -c '{inner}'")
    log(f"Pipeline finished (remote log kept at {remote_log})")


def pull_logs(ip: str, ssh_key: Path) -> None:
    project_root = ROOT
    dest = project_root / "remote_logs"
    dest.mkdir(exist_ok=True)
    log(f"Pulling run logs from {VM_USER}@{ip}:~/project/*.log ...")
    run(
        [
            "rsync", "-av",
            "-e", ssh_e(ssh_key),
            f"{VM_USER}@{ip}:project/*.log",
            f"{dest}/",
        ],
        check=False,
    )
    files = sorted(p.name for p in dest.glob("*.log"))
    if files:
        log(f"Pulled: {', '.join(files)} -> {dest}/")
    else:
        log("No .log files found on the remote (they appear after the first --run with logging)")


def pull_results(ip: str, ssh_key: Path, subpath: str = "data/lima/h3") -> None:
    project_root = ROOT
    src = f"{VM_USER}@{ip}:project/{subpath}"
    dest = project_root / subpath
    log(f"Pulling results from {src} ...")
    rc, _, _ = run(
        [
            "rsync", "-av", "--progress",
            "-e", ssh_e(ssh_key),
            f"{src}/",
            f"{dest}/",
        ],
        check=False,
    )
    if rc != 0:
        log(f"No results found at {src} (does the remote have this path?)")
        return
    files = [p for p in dest.rglob("*") if p.is_file()]
    log(f"Results pulled into {dest}/ ({len(files)} files)")


DEFAULT_SSH_KEY = os.environ.get("SSH_KEY", "~/.ssh/nebius")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a preemptible Nebius H100 VM and log its IP.")
    parser.add_argument("--name", default=VM_NAME, help=f"VM name (default: {VM_NAME})")
    parser.add_argument(
        "--ssh-key",
        type=lambda p: Path(p).expanduser(),
        default=Path(DEFAULT_SSH_KEY).expanduser(),
        help=f"Path to SSH private key (default: $SSH_KEY from .env, currently {DEFAULT_SSH_KEY})",
    )
    parser.add_argument(
        "--log",
        type=lambda p: Path(p).expanduser(),
        default=ROOT / "cloud_setup.log",
        help="Log file path (default: cloud_setup.log next to this script)",
    )
    parser.add_argument("--ssh-timeout", type=int, default=360, help="SSH wait timeout in seconds")
    parser.add_argument(
        "--setup-remote",
        action="store_true",
        help="After the VM is ready: install uv + Python env on the VM "
             "(requirements.txt or uv sync, like the reference 'create-env'/'setup' targets) "
             "and rsync ./data to the VM if ~/data does not exist there",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Deploy code and data (make deploy-code / deploy-data) and run the pipeline "
             "(uv run -m pipelines.lima.sidpol) on the VM",
    )
    parser.add_argument(
        "--run-args",
        default="",
        help='Arguments forwarded to the run target when using --run, e.g. --run-args "--stage silver"',
    )
    parser.add_argument(
        "--run-module",
        default="pipelines.lima.sidpol",
        help="What --run executes on the VM: a script file or a module run with -m "
             "(default: %(default)s; e.g. crime_h3.run for H3/GNN training)",
    )
    parser.add_argument(
        "--data-path",
        default="data",
        help="Local project data subpath deployed by --run/--setup-remote "
             "(default: all of ./data; e.g. data/chicago to deploy only the Chicago dataset)",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="Pull run logs (VM:~/project/*.log) into ./remote_logs/ and exit; "
             "combines with --run to pull the fresh log right after a run",
    )
    parser.add_argument(
        "--pull-results",
        action="store_true",
        help="Pull pipeline/training results from the VM into the local project "
             "(default: VM:~/project/data/lima/h3/ → ./data/lima/h3/)",
    )
    parser.add_argument(
        "--results-path",
        default="data/lima/h3",
        help="Remote project subpath pulled by --pull-results (default: data/lima/h3)",
    )
    return parser.parse_args()


def main() -> None:
    global log
    args = parse_args()
    log = Logger(args.log)
    log(f"Log file: {args.log}")

    vm_id: Optional[str] = None
    ip: Optional[str] = None

    if args.setup_remote or args.run or args.pull or args.pull_results:
        record = load_vm_from_log(args.log, args.name)
        if record:
            vm_id, ip = record
            log(f"Loaded VM '{args.name}' id={vm_id} ip={ip} from {args.log}")
            boot_image = get_boot_image_id(vm_id)
            if boot_image is None:
                log("Logged VM no longer exists (preempted/deleted), falling back to cloud lookup...")
                vm_id, ip = None, None
            elif boot_image != GPU_IMAGE_ID:
                log(f"Logged VM uses image {boot_image}, but this setup expects {GPU_IMAGE_ID}, recreating...")
                vm_id, ip = None, None
            elif wait_for_ssh(ip, args.ssh_key, timeout=30):
                log("VM from log is reachable, skipping cloud queries")
            else:
                log("VM from log not reachable, falling back to cloud lookup...")
                vm_id, ip = None, None
        else:
            log("No usable VM record in log, falling back to cloud lookup...")

    if vm_id is None:
        verify_platform()

        existing = reuse_existing_vm(args.name, args.ssh_key)
        if existing:
            vm_id, ip = existing
        else:
            for attempt in range(1, 4):
                try:
                    cleanup_stale_resources(args.name)
                    vm_id = create_vm(args.name, args.ssh_key)
                    break
                except (RuntimeError, FileNotFoundError) as e:
                    if attempt == 3:
                        log(f"ERROR: VM creation failed: {e}")
                        sys.exit(1)
                    log(f"VM creation failed (attempt {attempt}/3), retrying in 20s: {e}")
                    time.sleep(20)
            ip = get_vm_ip(vm_id)
            wait_for_ssh(ip, args.ssh_key, timeout=args.ssh_timeout)

    if args.setup_remote:
        setup_remote(ip, args.ssh_key, args.data_path)

    if args.run:
        run_pipeline(ip, args.ssh_key, args.run_args, args.run_module, args.data_path)

    if args.pull:
        pull_logs(ip, args.ssh_key)

    if args.pull_results:
        pull_results(ip, args.ssh_key, args.results_path)

    log(f"VM '{args.name}' is up: id={vm_id} ip={ip}")
    log(f"Connect with: ssh -i {args.ssh_key} {VM_USER}@{ip}")
    print(f"\nIP saved to {args.log}: {ip}")


if __name__ == "__main__":
    main()
