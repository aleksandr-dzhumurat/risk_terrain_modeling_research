"""TensorBoard logging (plan §12). Event files go to out_dir()/tb/<run>/ — inside data/lima/h3/res<R>/,
so they come back with the other outputs (ops.setup_cloud --pull-results) and survive VM restarts.
Set TB_LOGDIR to relocate the root (plan §12.1 uses /tmp/tb on serverless jobs) and
TB_SYNC_DEST=s3://bucket/prefix to mirror the logdir to Object Storage every TB_SYNC_EVERY
seconds (mandatory on Serverless AI, where the container disk is wiped after the job).
"""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from .common import log, out_dir

DEFAULT_S3_ENDPOINT = "https://storage.eu-north1.nebius.cloud"


class TB:
    """SummaryWriter wrapper: no-op if tensorboard is missing, optional S3 mirroring (plan §12.1)."""

    def __init__(self, run: str) -> None:
        self._stop = threading.Event()
        self._dest = os.environ.get("TB_SYNC_DEST", "")
        self._w = None
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:                                   # training must not crash without TB
            log.warning("tb: tensorboard not installed (%s), logging disabled", e)
            return
        root = Path(os.environ.get("TB_LOGDIR") or out_dir() / "tb")
        self._w = SummaryWriter(root / run)
        if self._dest:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        every = float(os.environ.get("TB_SYNC_EVERY", "60"))
        while not self._stop.wait(every):
            self._sync()

    def _sync(self) -> None:
        try:
            subprocess.run(["aws", "s3", "sync", self._w.get_logdir(), self._dest,   # plan §12.1
                            "--endpoint-url", os.environ.get("S3_ENDPOINT_URL", DEFAULT_S3_ENDPOINT),
                            "--only-show-errors"], check=False)
        except OSError as e:
            log.warning("tb: sync to %s failed (%s)", self._dest, e)

    def scalar(self, tag: str, value: float, step: int) -> None:
        if self._w is not None:
            self._w.add_scalar(tag, float(value), step)

    def scalars(self, prefix: str, values: dict, step: int) -> None:
        """One tag per entry, under a shared prefix (e.g. test/PAI@5%)."""
        for tag, v in values.items():
            if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
                self.scalar(f"{prefix}/{tag}", float(v), step)

    def histogram(self, tag: str, values, step: int) -> None:
        if self._w is not None:
            self._w.add_histogram(tag, values, step)

    def flush(self) -> None:
        """Push buffered events to disk — call each epoch so logs survive a killed process
        (preemptible VMs / Serverless preemption lose the 120 s writer buffer otherwise)."""
        if self._w is not None:
            self._w.flush()

    def pr_curve(self, tag: str, labels: np.ndarray, predictions: np.ndarray) -> None:
        """labels: boolean ground truth, predictions: probabilities, same shape."""
        if self._w is not None:
            self._w.add_pr_curve(tag, labels.ravel(), predictions.ravel())

    def close(self) -> None:
        self._stop.set()
        if self._w is not None:
            self._w.close()
            if self._dest:                                         # final flush (plan §12.1)
                self._sync()
