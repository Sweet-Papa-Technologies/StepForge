"""cache.py — per-detector result cache (FR-14).

A detector's output is stored under a key made of everything it depends on: the audio's sha256,
the timing digest of the grid, the backend it ran on, its version, its resolved thresholds, the
shared analysis settings, and the keys of the detectors it needs. Entries are gzip-compressed
JSON, one small file per detector and key, written atomically.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..model import TPB, Grid

SCHEMA = 1                                           # bump to drop every existing entry


def timing_digest(grid: Grid, n_ticks: int) -> str:
    """A short hash of the tick -> seconds table at beat resolution, from tick 0 to `n_ticks`.
    Two grids with the same digest place every beat line at the same time (to a microsecond)."""
    n_ticks = int(n_ticks)
    ticks = np.arange(0, max(n_ticks, 0) + 1, TPB, dtype=np.int64)
    if len(ticks) == 0 or ticks[-1] != n_ticks:
        ticks = np.append(ticks, n_ticks)
    times = np.round(grid.times(ticks), 6) + 0.0             # +0.0 turns -0.0 into 0.0
    h = hashlib.sha256()
    h.update(f"{TPB}:{n_ticks}:".encode())
    h.update(np.ascontiguousarray(times, "<f8").tobytes())
    return h.hexdigest()[:16]


def digest(obj) -> str:
    """sha256 of the canonical JSON of `obj`."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DetectorCache:
    def __init__(self, cache_dir):
        self.root = Path(cache_dir)

    def _path(self, audio_sha: str, detector_id: str, key: str) -> Path:
        return self.root / audio_sha[:16] / f"{detector_id}-{key[:24]}.json.gz"

    def load(self, audio_sha: str, detector_id: str, key: str) -> dict | None:
        path = self._path(audio_sha, detector_id, key)
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError, EOFError):
            return None                                   # missing or unreadable: a miss
        if not isinstance(data, dict) or data.get("key") != key or data.get("schema") != SCHEMA:
            return None
        return data

    def store(self, audio_sha: str, detector_id: str, key: str, fields: dict, version: str) -> None:
        path = self._path(audio_sha, detector_id, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": SCHEMA, "key": key, "detector": detector_id, "version": version, "fields": fields}
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
                gz.write(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        os.replace(tmp, path)
