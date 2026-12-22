"""silence — full silences and percussion dropouts.

A silence is the mix staying under a floor set relative to the song's own loud level for at least
`min_beats`. A dropout is the percussion falling away for at least `dropout_min_beats` while the
harmony carries on, after a stretch where the percussion was playing (an intro that has not
brought the drums in yet is not a dropout). Silences are cut to 16th lines inside the quiet span;
dropouts are whole beats.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from .base import TPB, Detector, clip01, r4, span_item, span_ticks


class SilenceDetector(Detector):
    id = "silence"
    version = "1"
    fields = ("silences",)
    uses_stems = True

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        out = []
        # ---- full silences ----
        loud = ctx.loud_db
        ref = float(np.percentile(loud, float(cfg["loud_pct"]))) if len(loud) else -100.0
        floor = max(ref - float(cfg["drop_db"]), float(cfg["min_floor_db"]))
        quiet = dsp.close_gaps(loud < floor, int(round(float(cfg["bridge_s"]) * ctx.frame_rate)))
        silent_beats = np.zeros(bv.n_beats, bool)
        for a, b in dsp.runs(quiet):
            t0, t1 = a / ctx.frame_rate, b / ctx.frame_rate
            if b >= ctx.n_frames:
                t1 = max(t1, ctx.duration_s)
            heard_beats = (grid.tick_at(t1) - grid.tick_at(t0)) / TPB
            if heard_beats < float(cfg["min_beats"]):
                continue
            s, e = span_ticks(grid, t0, t1)
            s, e = max(0, s), min(bv.n_ticks, e)
            if e - s < TPB // 2:
                continue
            depth = floor - float(np.median(loud[a:b]))
            conf = clip01(0.55 + 0.45 * depth / 12.0) * clip01(0.7 + 0.3 * (heard_beats - float(cfg["min_beats"])))
            out.append(span_item(grid, s, e, kind="silence", confidence=r4(conf), backend="dsp"))
            silent_beats[s // TPB:int(np.ceil(e / TPB))] = True

        # ---- percussion dropouts ----
        src, comp, backend = ctx.source("drums")
        perc = np.asarray(src.beat_view(grid).flux(comp, "full"), np.float64)[:bv.n_beats]
        harm = np.asarray(bv.power("harm", "full"), np.float64)
        p_ref = float(np.percentile(perc, float(cfg["perc_ref_pct"]))) if len(perc) else 0.0
        h_ref = float(np.median(harm[harm > 0])) if np.any(harm > 0) else 0.0
        if p_ref > float(cfg["perc_floor"]) and h_ref > 0:
            ratio = float(cfg["dropout_ratio"])
            low = (perc < ratio * p_ref) & (harm >= float(cfg["harmony_ratio"]) * h_ref) & ~silent_beats[:len(perc)]
            look = max(1, int(cfg["lookback_beats"]))
            for a, b in dsp.runs(low):
                if b - a < float(cfg["dropout_min_beats"]):
                    continue
                before = perc[max(0, a - look):a]
                if len(before) == 0 or float(before.mean()) < float(cfg["before_ratio"]) * p_ref:
                    continue
                depth = 1.0 - float(perc[a:b].mean()) / max(ratio * p_ref, 1e-12)
                conf = clip01(0.5 + 0.5 * depth) * clip01(0.6 + 0.4 * float(before.mean()) / p_ref)
                out.append(span_item(grid, a * TPB, b * TPB, kind="dropout", confidence=r4(conf), backend=backend))
        out.sort(key=lambda s: (s["start_tick"], s["kind"]))
        return {"silences": out}
