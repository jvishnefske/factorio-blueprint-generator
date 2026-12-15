"""The on-disk replay buffer, the learning-rate schedule and the CSV log (numpy only).

Self-play workers write one ``.npz`` shard each (features, visit-count policy
targets, value targets); the trainer reads a window of the newest shards. The
total size is capped, oldest shards deleted first, and nothing is written when
the filesystem is nearly full.
"""

from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path

import numpy as np

#: Hard limits from the brief: the replay + checkpoints stay under this, and no
#: shard is written when the filesystem has less than MIN_FREE_BYTES left.
CAP_BYTES = 2 * 1024**3
MIN_FREE_BYTES = 6 * 1024**3


def disk_ok(path: Path, min_free: int = MIN_FREE_BYTES) -> bool:
    """Is there at least `min_free` bytes free on the filesystem holding `path`?"""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free >= min_free


def write_shard(
    root: Path, name: str, feats: np.ndarray, pi: np.ndarray, value: np.ndarray
) -> Path | None:
    """Write one shard; returns None (and writes nothing) when the disk is too full."""
    root.mkdir(parents=True, exist_ok=True)
    if not disk_ok(root):
        return None
    path = root / f"{name}.npz"
    tmp = root / f"{name}.tmp.npz"
    np.savez(
        tmp,
        feats=np.asarray(feats, dtype=np.float32),
        pi=np.asarray(pi, dtype=np.float32),
        value=np.asarray(value, dtype=np.float32),
    )
    tmp.replace(path)
    return path


def shards(root: Path) -> list[Path]:
    """Finished shards, oldest first (names sort by iteration, then worker)."""
    return sorted(p for p in root.glob("*.npz") if ".tmp." not in p.name)


def enforce_cap(root: Path, cap: int = CAP_BYTES) -> list[Path]:
    """Delete the oldest shards until the directory holds at most `cap` bytes."""
    files = shards(root)
    total = sum(p.stat().st_size for p in files)
    gone = []
    for p in files[:-1]:  # the newest shard always stays
        if total <= cap:
            break
        total -= p.stat().st_size
        p.unlink()
        gone.append(p)
    return gone


def load_window(
    root: Path, last: int | None = None, max_samples: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate the newest `last` shards (all if None), keeping the newest `max_samples`."""
    files = shards(root)
    if last is not None:
        files = files[-last:]
    if not files:
        raise FileNotFoundError(f"no replay shards in {root}")
    f, p, v = [], [], []
    for path in files:
        with np.load(path) as z:
            f.append(z["feats"])
            p.append(z["pi"])
            v.append(z["value"])
    feats, pi, value = np.concatenate(f), np.concatenate(p), np.concatenate(v)
    if max_samples is not None and len(feats) > max_samples:
        feats, pi, value = feats[-max_samples:], pi[-max_samples:], value[-max_samples:]
    return feats, pi, value


def lr_at(step: int, total: int, peak: float, warmup: int = 0, floor: float = 0.05) -> float:
    """Linear warmup to `peak`, then cosine decay to `floor` * peak."""
    if total <= 0:
        return peak
    if warmup and step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t)))


class CsvLog:
    """Append rows to a CSV file, writing the header once (plain files, no tensorboard)."""

    def __init__(self, path: Path, fields: list[str]):
        self.path = path
        self.fields = fields
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.stat().st_size == 0:
            with path.open("w", newline="") as fh:
                csv.writer(fh).writerow(fields)

    def row(self, **values) -> None:
        unknown = set(values) - set(self.fields)
        if unknown:
            raise KeyError(f"not in the CSV header: {sorted(unknown)}")
        with self.path.open("a", newline="") as fh:
            csv.writer(fh).writerow([values.get(f, "") for f in self.fields])
