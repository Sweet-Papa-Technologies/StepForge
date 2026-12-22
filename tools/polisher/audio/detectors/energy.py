"""energy — how intense each beat is: loudness plus onset density, smoothed over about a bar and
ranked within the song.

`per_beat` is that rank (0 = the song's quietest beat, 1 = its busiest), so every song uses the
whole range; `raw` is the beat's own loudness in dB re full scale, unsmoothed, for anything that
needs the real level (a fade-out, a comparison between songs). Confidence says how much contrast
the song has: in a song that never changes, the ranks separate beats that barely differ.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from .base import Detector, clip01, r4


def unit_range(x: np.ndarray, lo_pct: float = 5.0, hi_pct: float = 95.0) -> np.ndarray:
    lo, hi = np.percentile(x, [lo_pct, hi_pct])
    if hi - lo < 1e-9:
        return np.full(len(x), 0.5)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def beat_intensity(ctx, grid, cfg: dict) -> tuple:
    """(smoothed intensity per beat on a 0..1 scale, loudness per beat in dB)."""
    bv = ctx.beat_view(grid)
    loud = np.maximum(bv.loud_db, float(cfg["floor_db"]))
    dens = bv.flux("full", "full")
    wl, wd = float(cfg["loudness_weight"]), float(cfg["density_weight"])
    mix = (wl * unit_range(loud) + wd * unit_range(dens)) / max(wl + wd, 1e-9)
    width = max(1, int(round(float(cfg["smooth_beats"]) / 2.0))) | 1
    return dsp.smooth(dsp.smooth(mix, width), width), loud


class EnergyDetector(Detector):
    id = "energy"
    version = "1"
    fields = ("energy",)

    def run(self, ctx, grid, cfg, songmap) -> dict:
        level, loud = beat_intensity(ctx, grid, cfg)
        spread = float(np.percentile(level, 90) - np.percentile(level, 10)) if len(level) else 0.0
        return {"energy": {"per_beat": [r4(v) for v in dsp.rank01(level)],
                           "raw": [round(float(v), 2) for v in loud],
                           "level": [r4(v) for v in level],
                           "confidence": r4(clip01(0.3 + 2.0 * spread)), "backend": "dsp"}}
