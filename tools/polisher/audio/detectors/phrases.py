"""phrases — spans where the melodic layer is active, and which phrase answers which.

Activity is the harmonic mid-band level, a 16th at a time, measured against its own slow-moving
background (a low running percentile), so a melody over a held pad still stands out. Active runs
are closed over short gaps, dropped when they are mostly drums (little of the mix there is harmonic), kept when long enough and split on their deepest dip when too long
(a split phrase has less confidence: nothing audible separated it). With stems, the vocal stem and
the other stem each give their own phrases.

Call and response: a phrase answers the one before it when it follows closely, is about as long
and sounds different (another layer, or clearly different pitch content).
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

from .. import dsp
from .base import BAR, SIXTEENTH, TPB, Detector, clip01, r4, span_item


class PhrasesDetector(Detector):
    id = "phrases"
    version = "1"
    fields = ("phrases",)
    uses_stems = True

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        cells_per_beat = TPB // SIXTEENTH
        found = []
        for layer, src, comp, backend in ctx.melodic_sources():
            if layer == "bass":
                continue
            sbv = src.beat_view(grid)
            env = np.sqrt(np.maximum(sbv.sync(src.power(comp, "mid"), step_ticks=SIXTEENTH), 0.0))
            n = len(env)
            if n < 8 or not np.any(env > 0):
                continue
            slow = dsp.smooth(env, int(round(float(cfg["smooth_beats"]) * cells_per_beat)) | 1)
            width = int(round(2 * float(cfg["background_beats"]) * cells_per_beat)) | 1
            back = ndi.percentile_filter(slow, float(cfg["background_pct"]), size=width, mode="nearest")
            top = float(np.percentile(env, 90))
            active = (env >= float(cfg["rise_ratio"]) * back) & (env >= float(cfg["floor_rel"]) * top)
            active |= env >= float(cfg["always_rel"]) * top
            active &= env >= float(cfg["floor_rel"]) * top
            active = dsp.close_gaps(active, int(round(float(cfg["max_gap_beats"]) * cells_per_beat)))
            min_cells = int(round(float(cfg["min_beats"]) * cells_per_beat))
            max_cells = int(round(float(cfg["max_beats"]) * cells_per_beat))
            chroma = src.chroma(comp)
            # on the mix, the harmonic part must be a real share of what sounds there: a loud drum
            # hit leaks a little into it, and that is not a melody
            whole = sbv.sync(src.power("full", "mid"), step_ticks=SIXTEENTH) if comp == "harm" else None
            for a, b in dsp.runs(active):
                if b - a < min_cells:
                    continue
                if whole is not None and float(np.sum(env[a:b] ** 2)) < float(cfg["min_harmonic_share"]) * float(np.sum(whole[a:b])):
                    continue
                pieces = [(a, b, False)]
                done = []
                while pieces:
                    x, y, was_split = pieces.pop(0)
                    if y - x <= max_cells or y - x < 2 * min_cells:
                        done.append((x, y, was_split))
                        continue
                    inner = np.arange(x + min_cells, y - min_cells + 1)
                    cost = slow[np.minimum(inner, n - 1)] * np.where((inner * SIXTEENTH) % BAR == 0, 1.0, float(cfg["off_bar_penalty"]))
                    centre = 0.5 * (x + y)
                    k = min(range(len(inner)), key=lambda i: (round(float(cost[i]), 9), abs(inner[i] - centre), inner[i]))
                    cut = int(inner[k])
                    pieces = [(x, cut, True), (cut, y, True)] + pieces
                for x, y, was_split in sorted(done):
                    contrast = float(env[x:y].mean()) / max(float(back[x:y].mean()), 1e-9)
                    conf = clip01(0.35 + 0.3 * np.log2(max(contrast, 1.0)))
                    if was_split:
                        conf = min(conf, float(cfg["split_confidence"]))
                    f0, f1 = sbv.frames([x * SIXTEENTH, y * SIXTEENTH], src.tonal_rate)
                    ch = chroma[:, max(0, f0):max(f0 + 1, f1)].mean(axis=1)
                    found.append({"s": x * SIXTEENTH, "e": min(y * SIXTEENTH, bv.n_ticks), "layer": layer,
                                  "conf": conf, "chroma": ch, "backend": backend})
        found.sort(key=lambda p: (p["s"], p["e"], p["layer"]))
        out = []
        answered = set()
        for i, p in enumerate(found):
            answers = None
            for j in range(i - 1, max(-1, i - 4), -1):
                q = found[j]
                gap = p["s"] - q["e"]
                if gap < -SIXTEENTH or gap > float(cfg["answer_gap_beats"]) * TPB or j in answered:
                    continue
                lp, lq = p["e"] - p["s"], q["e"] - q["s"]
                if max(lp, lq) > float(cfg["answer_len_ratio"]) * min(lp, lq):
                    continue
                if max(lp, lq) > float(cfg["answer_max_beats"]) * TPB:
                    continue
                na, nb = np.linalg.norm(p["chroma"]), np.linalg.norm(q["chroma"])
                alike = float(p["chroma"] @ q["chroma"] / (na * nb)) if na > 0 and nb > 0 else 1.0
                if p["layer"] != q["layer"] or alike <= float(cfg["answer_max_similarity"]):
                    answers = j
                    break
            if answers is not None:
                answered.add(i)                      # an answer is not itself a call
                answered.add(answers)
            out.append(span_item(grid, p["s"], p["e"], layer=p["layer"],
                                 answers=None if answers is None else f"P{answers}",
                                 confidence=r4(p["conf"]), backend=p["backend"]))
        return {"phrases": [dict(id=f"P{i}", **o) for i, o in enumerate(out)]}
