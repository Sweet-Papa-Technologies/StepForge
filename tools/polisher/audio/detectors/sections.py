"""sections — where the song changes, which parts are the same part, and how intense each is.

Method: one feature vector per bar (chroma of the harmonic signal, log band energies and onset
density per band as timbre), a bar-by-bar self-similarity matrix, and a checkerboard novelty curve
along its diagonal. Boundaries are the novelty peaks, moved onto a lattice of 4-bar lines counted
from tick 0 (the lattice may start 1-3 bars late when the song clearly phrases that way, e.g.
after a pickup). A section longer than `max_bars` is split on its best inner line. Sections are
then compared bar against bar and clustered into labels A, B, C ... in order of first appearance.

The sections tile the song from tick 0 to its last tick with no gap or overlap.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from .base import BAR, TPB, Detector, clip01, r4, span_item
from .energy import unit_range


def bar_features(ctx, grid, cfg: dict) -> tuple:
    """(similarity matrix between bars, bar line ticks)."""
    bv = ctx.beat_view(grid)
    n_bars = bv.n_bars
    lines = np.minimum(np.arange(n_bars + 1) * BAR, bv.n_ticks)
    f_fast = bv.frames(lines, ctx.frame_rate)
    f_tonal = bv.frames(lines, ctx.tonal_rate)

    chroma = dsp.segment_mean(ctx.chroma("harm"), f_tonal).T                 # (bars, 12)
    chroma = np.sqrt(np.maximum(chroma, 0.0))
    norm = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma = np.where(norm > 1e-9, chroma / np.maximum(norm, 1e-9), 0.0)
    chroma = chroma - chroma.mean(axis=0, keepdims=True)                     # take the key out

    power = dsp.segment_mean(ctx.band_powers("full"), f_fast).T               # (bars, bands)
    logp = np.log10(power + 1e-9)
    flux = np.stack([dsp.segment_mean(ctx.flux("full", b), f_fast) for b in ("low", "mid", "high")], axis=1)
    timbre = np.concatenate([logp, 6.0 * np.log10(flux + 1e-3)], axis=1)
    timbre = (timbre - timbre.mean(axis=0)) / np.maximum(timbre.std(axis=0), float(cfg["timbre_std_floor"]))

    wc, wt = float(cfg["chroma_weight"]), float(cfg["timbre_weight"])
    sim = (wc * dsp.cosine_matrix(chroma) + wt * dsp.cosine_matrix(timbre)) / max(wc + wt, 1e-9)
    return sim, lines


def novelty_curve(sim: np.ndarray, half: int) -> np.ndarray:
    """Checkerboard novelty at each bar line b (between bars b-1 and b); 0 at the two ends."""
    n = len(sim)
    out = np.zeros(n + 1)
    c = np.zeros((n + 1, n + 1))
    c[1:, 1:] = np.cumsum(np.cumsum(sim, axis=0), axis=1)

    def block(a0, a1, b0, b1):
        return (c[a1, b1] - c[a0, b1] - c[a1, b0] + c[a0, b0]) / max(1, (a1 - a0) * (b1 - b0))

    for b in range(2, n - 1):
        k = min(half, b, n - b)
        out[b] = block(b - k, b, b - k, b) + block(b, b + k, b, b + k) - 2.0 * block(b - k, b, b, b + k)
    return np.maximum(out, 0.0)


class SectionsDetector(Detector):
    id = "sections"
    version = "1"
    needs = ("energy",)
    fields = ("sections",)

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        n_bars = bv.n_bars
        sim, lines = bar_features(ctx, grid, cfg)
        nov = novelty_curve(sim, int(cfg["kernel_bars"]))
        step = max(1, int(cfg["lattice_bars"]))
        min_bars, max_bars = int(cfg["min_bars"]), int(cfg["max_bars"])

        # the score of a lattice line: its own novelty, or most of a neighbouring bar line's
        near = float(cfg["neighbour_weight"])
        score = nov.copy()
        score[1:] = np.maximum(score[1:], near * nov[:-1])
        score[:-1] = np.maximum(score[:-1], near * nov[1:])

        # ---- lattice phase ----
        positive = nov[nov > 0]
        thr = max(float(cfg["threshold"]),
                  float(cfg["rel_threshold"]) * (float(np.percentile(positive, 95)) if len(positive) else 0.0))
        phase = int(cfg["lattice_phase_bars"]) % step if int(cfg["lattice_phase_bars"]) >= 0 else -1
        if phase < 0:
            # a lattice that starts late must be carried by several boundaries, not by one
            # (each line counts for at most the threshold again, so the song's ending or one
            # big change cannot pick the lattice on its own)
            inner = nov.copy()
            inner[max(0, n_bars - step):] = 0.0
            totals = [float(np.clip(inner[p::step] - thr, 0.0, thr).sum()) for p in range(step)]
            counts = [int(np.sum(inner[p::step] >= thr)) for p in range(step)]
            phase = int(np.argmax(totals))
            if phase != 0 and (totals[phase] < float(cfg["phase_margin"]) * max(totals[0], 1e-9)
                               or counts[phase] < int(cfg["phase_min_lines"])):
                phase = 0
        cand = [b for b in range(phase if phase > 0 else step, n_bars, step) if n_bars - b >= min_bars]

        # ---- boundaries ----
        strong = float(cfg["strong_factor"]) * thr
        chosen: dict = {}
        for b in cand:
            s = float(score[b])
            if s < thr:
                continue
            around = [float(score[x]) for x in (b - step, b + step) if 0 < x < n_bars]
            if s >= strong or all(s >= v for v in around):
                chosen[b] = clip01(0.45 + 0.55 * (s - thr) / max(2.0 * thr, 1e-9))
        # enforce the shortest section, strongest boundary first (the first section may be a
        # short pickup when the lattice starts late)
        accepted: list = []
        for b in sorted(chosen, key=lambda x: (-chosen[x], x)):
            if any(abs(b - x) < min_bars for x in accepted):
                continue
            if b < min_bars and not (phase > 0 and b == phase):
                continue
            accepted.append(b)
        chosen = {b: chosen[b] for b in sorted(accepted)}
        bounds = [0] + sorted(chosen) + [n_bars]
        # split what is too long on its best inner lattice line
        changed = True
        while changed:
            changed = False
            for i in range(len(bounds) - 1):
                a, b = bounds[i], bounds[i + 1]
                if b - a <= max_bars:
                    continue
                inner = [x for x in cand if a + min_bars <= x <= b - min_bars and x not in chosen]
                if not inner:
                    continue
                best = max(inner, key=lambda x: (float(score[x]) + (1e-6 if (x - a) % (2 * step) == 0 else 0.0), -abs(2 * x - a - b), -x))
                chosen[best] = clip01(0.3 + 0.3 * float(score[best]) / max(thr, 1e-9)) if score[best] < thr else chosen.get(best, 0.6)
                bounds = sorted(set(bounds + [best]))
                changed = True
                break

        # ---- labels: compare sections bar against bar ----
        spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

        def likeness(x, y) -> float:
            n = min(x[1] - x[0], y[1] - y[0])
            if n <= 0:
                return 0.0
            return float(np.mean([sim[x[0] + k, y[0] + k] for k in range(n)]))

        label_of: list = []
        members: dict = {}
        for i, sp in enumerate(spans):
            best_label, best_sim = None, float(cfg["label_similarity"])
            for label in sorted(members):
                s = float(np.max([likeness(spans[j], sp) for j in members[label]]))
                if s >= best_sim:
                    best_label, best_sim = label, s
            if best_label is None:
                best_label = len(members)
                members[best_label] = []
            members[best_label].append(i)
            label_of.append(best_label)

        # ---- energy ----
        per_beat = (songmap.get("energy") or {}).get("per_beat") or []
        if len(per_beat) != bv.n_beats:
            per_beat = dsp.rank01(unit_range(bv.loud_db))
        per_beat = np.asarray(per_beat, np.float64)
        energy = []
        for a, b in spans:
            seg = per_beat[a * 4:min(b * 4, bv.n_beats)]
            energy.append(float(seg.mean()) if len(seg) else 0.0)
        ranks = dsp.rank01(np.array(energy)) if len(energy) > 1 else np.array([0.5])

        out = []
        for i, (a, b) in enumerate(spans):
            label = label_of[i]
            first = members[label][0]
            c_start = 1.0 if a == 0 else chosen.get(a, 0.5)
            c_end = 1.0 if b == n_bars else chosen.get(b, 0.5)
            name = chr(ord("A") + label) if label < 26 else f"Z{label}"
            out.append(span_item(grid, int(lines[a]), int(lines[b]), id=f"S{i}", label=name,
                                 repeats=None if first == i else f"S{first}",
                                 energy=r4(energy[i]), energy_rank=r4(ranks[i]),
                                 confidence=r4(0.5 * (c_start + c_end)), backend="dsp"))
        return {"sections": out}
