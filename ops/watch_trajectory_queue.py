"""Watch one full trajectory queue and preserve checksummed completed stages locally."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("queue")
    p.add_argument("--host", default="ubuntu@89.169.127.219")
    p.add_argument("--identity", type=Path, default=Path.home() / ".ssh/nebius")
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--checks", type=int, default=144)
    a = p.parse_args()
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", v) for v in (a.bundle, a.queue)):
        p.error("invalid bundle or queue ID")
    if min(a.interval, a.checks) < 1 or not re.fullmatch(r"[\w.-]+@[\w.-]+", a.host, re.ASCII):
        p.error("invalid watcher settings")
    ssh = ["ssh", "-oStrictHostKeyChecking=yes", "-oBatchMode=yes", "-oConnectTimeout=12",
           "-i", str(a.identity.expanduser())]
    base = f"project/data/trajectories/bundles/{a.bundle}"
    out = Path("data/trajectories/remote_logs") / a.queue
    out.mkdir(parents=True, exist_ok=True)
    verified = set()
    status = "running or not yet verified"

    def remote(command):
        return subprocess.check_output([*ssh, a.host, f"cd {base} && {command}"], text=True, timeout=180)

    def pull(path, destination):
        subprocess.run(["rsync", "-rt", "--timeout=180", "-e", shlex.join(ssh),
                        f"{a.host}:{base}/{path}", str(destination)], check=True)

    for i in range(a.checks):
        try:
            log = remote(f"cat {a.queue}.log")
            (out / "queue.log").write_text(log)
            code = remote(f"if test -f queues/{a.queue}/run.status; then cat queues/{a.queue}/run.status; fi").strip()
            if code:
                (out / "run.status").write_text(code + "\n")
            for city, stage in re.findall(r"^STAGE_DONE (porto|beijing) ((?:backbone|expert)-(?:smoke|full)) ", log, re.M):
                name = f"{a.queue}-{city}-{stage}"
                if name in verified:
                    continue
                run = f"runs/{name}"
                target = out / name
                target.mkdir(exist_ok=True)
                checksums = remote(f"cd {run} && sha256sum checkpoints/*.pt")
                for line in checksums.splitlines():
                    sha, path = line.split()
                    if not re.fullmatch(r"checkpoints/(ckpt|expert)_step_\d{6}\.pt", path):
                        raise ValueError(f"unexpected checkpoint: {path}")
                    path_target = target / path
                    path_target.parent.mkdir(exist_ok=True)
                    pull(f"{run}/{path}", path_target)
                    with path_target.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                            raise ValueError(f"checkpoint checksum differs: {path_target}")
                (target / "SHA256SUMS").write_text(checksums)
                for path in ("train.log", "run.status", "checkpoints/run.json"):
                    pull(f"{run}/{path}", target / path)
                verified.add(name)
                print(f"VERIFIED {name}", flush=True)
            if code:
                success = code == "0" and "FULL_TRAJECTORY_QUEUE_DONE" in log.splitlines() and len(verified) == 8
                status = "verified" if success else f"failed or incomplete (remote exit {code})"
                break
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            print(f"WATCH_CHECK_FAILED {error}", flush=True)
        if i + 1 < a.checks:
            time.sleep(a.interval)
    print(status, flush=True)
    (out / "watch-summary.json").write_text(json.dumps(dict(status=status, verified=sorted(verified)), indent=2) + "\n")
    return 0 if status == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
