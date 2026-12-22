"""fills — drum fills and rolls: a run of rapid, even percussive strokes that leads into a bar line.

The strokes are onset peaks of the mid band of the percussive signal (the drum stem with the stems
backend), picked finely enough to resolve 32nds. For every bar line the detector walks backwards
along the 16th, 24th and 32nd grids and takes the longest run of lines that nearly all carry a stroke.
A run is a fill when it lasts at least `min_beats`, the stroke rate in it is clearly above the
rate in the beats before it, and the strokes do not simply carry on past the line, so a groove
that plays 16ths all the time does not produce a fill on every bar. `rate_snap` is the grid the run sits on, `target_tick` the bar line it runs into.

Confidence is how tightly the strokes sit on their lines, how clear the rise in rate is, and
whether the target is a section start.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from .base import BAR, TPB, TPM, Detector, clip01, r4, span_item
from .onsets import flux_peaks

RATES = (32, 24, 16)


class FillsDetector(Detector):
    id = "fills"
    version = "1"
    needs = ("sections",)
    fields = ("fills",)
    uses_stems = True

    def run(self, ctx, grid, cfg, songmap) -> dict:
        src, comp, backend = ctx.source("drums")
        bv = ctx.beat_view(grid)
        t, height, _, _ = flux_peaks(src, comp, str(cfg["band"]), cfg)
        if len(t) < 4:
            return {"fills": []}
        order = np.argsort(t, kind="stable")
        t, height = t[order], height[order]
        strength = dsp.robust_unit(height, 95.0)
        tick_f = grid.ticks_at(t)
        section_starts = {int(s["start_tick"]) for s in songmap.get("sections") or []}
        min_ticks = float(cfg["min_beats"]) * TPB
        max_ticks = float(cfg["max_beats"]) * TPB
        out = []
        ref_beats = float(cfg["reference_beats"])
        for line in range(BAR, bv.n_ticks + 1, BAR):
            best = None
            for rate in RATES:
                step = TPM // rate
                n_max = int(max_ticks // step)
                n_ref = int(ref_beats * TPB // step)
                lines = line - step * np.arange(1, n_max + n_ref + 1)
                lines = lines[lines >= 0]
                if len(lines) == 0:
                    continue
                lt = grid.times(lines)
                step_s = np.maximum(grid.times(lines + step) - lt, 1e-3)
                tol = np.minimum(float(cfg["tolerance_s"]), float(cfg["tolerance_steps"]) * step_s)
                j = np.clip(np.searchsorted(t, lt), 1, len(t) - 1)
                near = np.where(np.abs(t[j - 1] - lt) <= np.abs(t[j] - lt), j - 1, j)
                err = np.abs(t[near] - lt)
                hit = err <= tol
                # the run: the longest stretch back from the line, in whole half-beats, that is
                # nearly all strokes, starts on a stroke and reaches the line
                unit = max(1, int(round(TPB / 2 / step)))
                if not (hit[0] or (len(hit) > 1 and hit[1])):
                    continue
                cum = np.cumsum(hit)
                n = 0
                for m in range(unit, min(len(hit), n_max) + 1, unit):
                    if cum[m - 1] - (cum[m - unit - 1] if m > unit else 0) == 0:
                        break                                             # an empty half-beat ends it
                    if cum[m - 1] / m >= float(cfg["min_coverage"]):
                        n = m
                while n > 0 and not hit[n - 1]:
                    n -= 1
                if n * step < min_ticks:
                    continue
                # a fill ends at its line: if the strokes just carry on, it is the groove
                after = line + step * np.arange(1, int(float(cfg["after_beats"]) * TPB // step) + 1)
                after = after[after <= bv.n_ticks]
                if len(after):
                    at = grid.times(after)
                    k = np.clip(np.searchsorted(t, at), 1, len(t) - 1)
                    e2 = np.minimum(np.abs(t[k - 1] - at), np.abs(t[k] - at))
                    if float(np.mean(e2 <= tol[0])) >= float(cfg["after_max_coverage"]):
                        continue
                # ... and it is busier than what came before it, on the same lines
                hits = int(cum[n - 1])
                cover = hits / n
                before = hit[n:n + n_ref]
                if len(before) * step >= TPB:
                    ratio = cover / max(float(before.mean()), float(cfg["reference_floor"]))
                    if ratio < float(cfg["rise_ratio"]):
                        continue
                    clear = clip01(0.7 + 0.3 * (ratio - float(cfg["rise_ratio"])) / float(cfg["rise_ratio"]))
                elif n * step <= float(cfg["pickup_max_beats"]) * TPB:
                    ratio, clear = float(cfg["rise_ratio"]), 0.6      # a pickup: nothing before it to compare with
                else:
                    continue                                          # strokes all the way from the start: a groove
                cand = {"rate": rate, "n": n, "hits": hits, "start": int(line - n * step), "cover": cover,
                        "ratio": ratio, "clear": clear,
                        "tight": float(1.0 - np.mean(err[:n][hit[:n]] / tol[:n][hit[:n]])),
                        "level": float(np.mean(strength[near[:n]][hit[:n]]))}
                if best is None or cand["hits"] > best["hits"]:
                    best = cand
            if best is None:
                continue
            beats = (line - best["start"]) / TPB
            conf = clip01(0.4 + 0.6 * best["tight"]) * best["clear"] * best["cover"]
            if section_starts and line not in section_starts:
                conf *= float(cfg["bar_line_factor"])
            strength_ = clip01(0.4 * min(1.0, beats / 4.0) + 0.3 * min(1.0, (best["ratio"] - 1.0) / 2.0) + 0.3 * best["level"])
            out.append(span_item(grid, best["start"], line, rate_snap=int(best["rate"]), target_tick=int(line),
                                 strength=r4(strength_), confidence=r4(conf), backend=backend))
        return {"fills": out}
