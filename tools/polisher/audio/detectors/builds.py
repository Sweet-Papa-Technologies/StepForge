"""builds — a stretch where loudness, onset rate and brightness ramp up over four or more bars,
and how it resolves: a `drop` (the level, above all the low end, jumps once it is over), a
`dropout` (it runs into a silence or the level falls away), or `none`.

For every bar line and every allowed length the three per-beat curves are correlated with time; a
build needs at least `min_ramping` of them rising steadily and a real rise in at least one. The
best non-overlapping candidates are kept. A short silence right at the end of a build (the classic
one-beat gap) is skipped before looking for the drop.

Confidence is the steadiness of the ramps, lowered when nothing resolves the build.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from .base import TPB, Detector, clip01, r4, span_item


def _corr(y: np.ndarray) -> float:
    x = np.arange(len(y), dtype=np.float64)
    ys = y.std()
    if len(y) < 3 or ys < 1e-9:
        return 0.0
    return float(((x - x.mean()) * (y - y.mean())).mean() / (x.std() * ys))


class BuildsDetector(Detector):
    id = "builds"
    version = "1"
    needs = ("silence",)
    fields = ("builds",)

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        n = bv.n_beats
        floor_db = float(cfg["floor_db"])
        loud = np.maximum(bv.loud_db, floor_db)
        low_db = np.maximum(10.0 * np.log10(np.maximum(bv.power("full", "low"), 1e-12)), floor_db - 20.0)
        sm = int(cfg["smooth_beats"]) | 1
        curves = {"loud": loud, "rate": np.asarray(bv.flux("full", "full"), np.float64),
                  "bright": np.asarray(bv.brightness, np.float64)}
        rate_ref = float(np.percentile(dsp.smooth(curves["rate"], sm), 90)) if n else 0.0
        need = {"loud": float(cfg["min_rise_db"]), "rate": float(cfg["min_rise_rate"]) * max(rate_ref, 1e-9),
                "bright": float(cfg["min_rise_octaves"])}
        quiet = np.zeros(n, bool)                      # beats inside a silence or a dropout
        for s in songmap.get("silences") or []:
            quiet[s["start_tick"] // TPB:int(np.ceil(s["end_tick"] / TPB))] = True

        audible = float(np.percentile(loud, 95)) - float(cfg["audible_db"]) if n else floor_db
        cands = []
        for end in range(4, n + 1, 4):
            for bars in sorted(int(b) for b in cfg["lengths_bars"]):
                length = 4 * bars
                start = end - length
                if start < 0 or quiet[start:end].any() or float(loud[start:end].min()) < audible:
                    continue                           # a fade-in from silence is not a build
                ramping, rs, gains = 0, [], []
                q = max(2, length // 4)
                for name, y in curves.items():
                    seg = dsp.smooth(y[start:end], sm)          # smoothed inside the window only
                    r = _corr(seg)
                    quarters = [float(seg[i * q:(i + 1) * q].mean()) for i in range(max(1, length // q))]
                    rise = quarters[-1] - quarters[0]
                    late = rise >= float(cfg["late_share"]) * (max(quarters) - quarters[0])
                    if r >= float(cfg["min_corr"]) and rise > 0 and late:
                        ramping += 1
                        rs.append(r)
                        gains.append(rise / need[name])
                if ramping < int(cfg["min_ramping"]) or max(gains) < 1.0:
                    continue
                # steadiness first (a flat stretch that ends in a ramp scores under the ramp alone),
                # then length: of two equally steady windows the longer one is the build
                score = float(np.mean(rs)) ** 2 * min(1.0, 0.5 + 0.25 * max(gains)) * (1.0 + 0.15 * np.log2(bars / 4.0))
                cands.append({"start": start, "end": end, "score": score, "corr": float(np.mean(rs)),
                              "gain": float(max(gains))})
        cands.sort(key=lambda c: (-c["score"], c["start"], c["end"]))
        kept = []
        for c in cands:
            if all(min(c["end"], k["end"]) - max(c["start"], k["start"]) <= 0 for k in kept):
                kept.append(c)
        kept.sort(key=lambda c: c["start"])

        out = []
        for c in kept:
            start, end = c["start"], c["end"]
            after = end
            gap = 0
            while after < n and quiet[after] and gap < int(cfg["max_gap_beats"]):
                after += 1
                gap += 1
            win = int(cfg["after_beats"])
            resolves = "none"
            if after + 2 <= n:
                a1 = min(n, after + win)
                jump = float(loud[after:a1].mean() - loud[start:end].mean())
                jump_low = float(low_db[after:a1].mean() - low_db[start:end].mean())
                if jump >= float(cfg["drop_db"]) or jump_low >= float(cfg["drop_low_db"]):
                    resolves = "drop"
                    clear = max(jump / float(cfg["drop_db"]), jump_low / float(cfg["drop_low_db"]))
            if resolves == "none":
                tail = loud[max(start, end - 4):end].mean()
                nxt = loud[end:min(n, end + win)]
                fell = len(nxt) > 0 and float(tail - nxt.mean()) >= float(cfg["dropout_db"])
                if gap > 0 or fell or end >= n:
                    resolves = "dropout"
                    clear = 1.5 if gap > 0 else 1.0
            if resolves == "none":
                if c["corr"] < float(cfg["unresolved_min_corr"]):
                    continue
                conf = float(cfg["unresolved_confidence"]) * c["corr"]
            else:
                conf = clip01(0.35 + 0.65 * c["corr"]) * clip01(0.6 + 0.2 * clear)
            strength = clip01(0.5 * min(1.0, c["gain"] / 3.0) + 0.3 * c["corr"] + 0.2 * min(1.0, (end - start) / 32.0))
            out.append(span_item(grid, start * TPB, end * TPB, resolves=resolves, strength=r4(strength),
                                 confidence=r4(clip01(conf)), backend="dsp"))
        return {"builds": out}
