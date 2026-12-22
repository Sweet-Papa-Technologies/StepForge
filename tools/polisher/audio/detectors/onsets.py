"""onsets — spectral-flux peaks in the low, mid and high bands and over the full spectrum, snapped
to the chart grid.

Strength is the peak's height over the local mean on a per-band, per-song scale (1.0 is the band's
98th percentile). Confidence is how clearly the peak clears the detection threshold, scaled down by
how far it had to move to reach a grid line; an onset that is on no 16th or triplet line keeps its
nearest line and its real `snap_error_s`, with `on_grid` false and a low confidence ceiling.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from ..context import BANDS
from .base import Detector, grid_factor, r4, snap_of, snap_points


def flux_peaks(ctx, component: str, band: str, cfg: dict) -> tuple:
    """(heard time in seconds, height, margin 0..1, frame) of the onset-strength peaks of one band."""
    rate = ctx.frame_rate
    env = ctx.flux(component, band)
    span = max(1, int(round(float(cfg["max_span_s"]) * rate)))
    frames, height, mar = dsp.pick_peaks(
        env, avg_pre=max(1, int(round(float(cfg["avg_pre_s"]) * rate))),
        avg_post=max(1, int(round(float(cfg["avg_post_s"]) * rate))),
        max_pre=span, max_post=span, delta=float(cfg["delta"]),
        wait=max(1, int(round(float(cfg["min_gap_s"]) * rate))))
    return ctx.onset_time(dsp.parabolic(env, frames), band), height, mar, frames


class OnsetsDetector(Detector):
    id = "onsets"
    version = "1"
    fields = ("onsets",)

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        best: dict = {}
        for bi, band in enumerate(BANDS):
            t, height, mar, _ = flux_peaks(ctx, "full", band, cfg)
            if len(t) == 0:
                continue
            snap = snap_points(grid, t, cfg["snap_tolerance_s"], cfg["snap_tolerance_16ths"], cfg["triplet_bias"])
            strength = dsp.robust_unit(height, float(cfg["strength_pct"]))
            conf = np.clip(0.3 + 0.7 * mar, 0.0, 1.0) * grid_factor(snap, cfg["offgrid_confidence"])
            for i in range(len(t)):
                tick = int(snap["tick"][i])
                if tick < 0 or tick > bv.n_ticks:
                    continue
                key = (tick, bi)
                if key in best and best[key]["strength"] >= strength[i]:
                    continue
                best[key] = {"tick": tick, "time_s": r4(snap["time_s"][i]), "band": band,
                             "strength": r4(strength[i]), "snap_error_s": r4(snap["error_s"][i]),
                             "snap": snap_of(tick), "on_grid": bool(snap["on_grid"][i]),
                             "confidence": r4(conf[i]), "backend": "dsp"}
        return {"onsets": [best[k] for k in sorted(best)]}
