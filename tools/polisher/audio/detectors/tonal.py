"""tonal.py — helpers shared by the pitched detectors (sustain, pitch): runs of one steady pitch in
a salience map. Not a detector."""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

from .. import dsp


def song_reference(sal: np.ndarray, pct: float = 95.0) -> float:
    """The level of the song's strong partials: a high percentile of the per-frame maximum."""
    top = sal.max(axis=0) if sal.size else np.zeros(0)
    top = top[top > 0]
    return float(np.percentile(top, pct)) if len(top) else 0.0


def split_reattacks(amp: np.ndarray, ratio: float, look: int = 4) -> list:
    """Cut points inside a run where the level, having been up and come down, jumps back up by
    `ratio` over the lowest of the last `look` frames: the same pitch struck again, which is a new
    note and not one held tone. (The first rise of the run is not a re-attack.)"""
    amp = np.asarray(amp, np.float64)
    n = len(amp)
    if n <= 2 * look:
        return []
    cuts, last = [], -look
    run_max = np.maximum.accumulate(amp)
    for t in range(look, n):
        low = float(amp[t - look:t].min())
        before = float(run_max[t - look - 1]) if t - look - 1 >= 0 else 0.0
        if amp[t] >= ratio * low and before >= ratio * low and low > 0:
            if t - last >= look:
                cuts.append(t)
            last = t
    return cuts


def widen(level: np.ndarray, a: int, b: int, floor: float, reach: int) -> tuple:
    """Stretch a run's ends over the frames where `level` (the unsplit signal, whose edges the
    harmonic median filter has not eaten) is still above `floor`, at most `reach` frames."""
    n = len(level)
    lo = a
    while lo > 0 and a - lo < reach and level[lo - 1] >= floor:
        lo -= 1
    hi = b
    while hi < n and hi - b < reach and level[hi] >= floor:
        hi += 1
    return lo, hi


def tone_runs(sal: np.ndarray, dev: np.ndarray, rate: float, *, rel_frame: float, rel_song: float,
              max_gap_s: float, min_s: float, reattack_ratio: float, release_ratio: float,
              rows=None, song_ref: float | None = None, edge_sal: np.ndarray | None = None,
              edge_reach_s: float = 0.12, reattack_frames: int = 4) -> list:
    """Every stretch where one semitone row of `sal` stays salient and steady for at least `min_s`.
    `edge_sal` is the salience of the unsplit signal, used only to place the two ends.
    Returns dicts: row, a, b (frames, b exclusive), amp (mean), pitch_dev (mean offset in semitones),
    stability (share of frames on pitch), steadiness (1 - variation of the level)."""
    if sal.size == 0:
        return []
    frame_max = sal.max(axis=0)
    ref = song_reference(sal) if song_ref is None else song_ref
    if ref <= 0:
        return []
    thr = np.maximum(rel_frame * frame_max, rel_song * ref)
    gap = int(round(max_gap_s * rate))
    min_frames = max(2, int(round(min_s * rate)))
    out = []
    for row in (range(sal.shape[0]) if rows is None else rows):
        level = sal[row]
        act = (level >= thr) & (level > 0)
        if int(act.sum()) < min_frames // 2:
            continue
        for a, b in dsp.runs(dsp.close_gaps(act, gap)):
            if b - a < min_frames:
                continue
            cuts = [0] + split_reattacks(level[a:b], reattack_ratio, reattack_frames) + [b - a]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                x0, x1 = a + c0, a + c1
                seg = level[x0:x1].astype(np.float64)
                if len(seg) < min_frames:
                    continue
                med = float(np.median(seg[seg > 0])) if np.any(seg > 0) else 0.0
                keep = np.nonzero(seg >= release_ratio * med)[0]      # trim a faded head or tail
                if len(keep) == 0:
                    continue
                x1 = x0 + int(keep[-1]) + 1
                x0 = x0 + int(keep[0])
                if x1 - x0 < min_frames:
                    continue
                seg = level[x0:x1].astype(np.float64)
                on = act[x0:x1]
                e0, e1 = x0, x1
                if edge_sal is not None:
                    w0, w1 = widen(edge_sal[row], x0, x1, release_ratio * med, int(round(edge_reach_s * rate)))
                    e0 = w0 if c0 == 0 else x0                 # a cut inside a run is already in place
                    e1 = w1 if c1 == b - a else x1
                d = dev[row, x0:x1][on].astype(np.float64)
                centre = float(np.median(d)) if len(d) else 0.0
                stability = float(np.mean(np.abs(d - centre) <= 0.25)) * float(on.mean()) if len(d) else 0.0
                mean = float(seg.mean())
                steadiness = float(np.clip(1.0 - seg.std() / max(mean, 1e-12), 0.0, 1.0))
                out.append({"row": int(row), "a": int(e0), "b": int(e1), "amp": mean,
                            "pitch_dev": centre, "stability": stability, "steadiness": steadiness})
    out.sort(key=lambda r: (r["a"], r["row"]))
    return out


HARMONIC_STEPS = (12, 19, 24, 28, 31, 34, 36)          # semitones from a fundamental to partials 2..8


def overlap(x: dict, y: dict) -> float:
    """Share of the shorter run that the two runs share in time."""
    inter = min(x["b"], y["b"]) - max(x["a"], y["a"])
    return max(0.0, inter / max(1, min(x["b"] - x["a"], y["b"] - y["a"])))


def drop_partials(found: list, min_overlap: float, fund_ratio: float) -> list:
    """Remove runs that are an overtone of a lower run sounding at the same time."""
    keep = []
    for r in found:
        is_partial = False
        for f in found:
            if f is r or (r["row"] - f["row"]) not in HARMONIC_STEPS:
                continue
            if overlap(r, f) >= min_overlap and f["amp"] >= fund_ratio * r["amp"]:
                is_partial = True
                break
        if not is_partial:
            keep.append(r)
    return keep
