"""pitch — the melodic contour as notes: start, end, MIDI pitch, layer.

DSP method: a monophonic tracker on the salience map of the harmonic signal. In each frame the
candidate pitch is the semitone whose fundamental and overtones together are strongest (the
fundamental itself must be present, which keeps the tracker off sub-octaves); the frame is voiced
when that candidate is salient on the song's scale. Runs of one pitch become notes, cut where the
level jumps back up (the same pitch struck again). A second pass does the same in the bass range.

With stems the vocal, other and bass stems are each tracked on their own; with the notes backend
its transcription replaces all of this. Confidence is the voicing margin: how far the chosen pitch
stands above the best unrelated candidate, times how steadily it stayed on pitch.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

from .. import dsp
from .base import SIXTEENTH, Detector, clip01, nearest_line, r4, span_item
from .tonal import HARMONIC_STEPS, song_reference, split_reattacks, widen

PARTIAL_WEIGHTS = ((12, 0.6), (19, 0.4), (24, 0.3), (28, 0.2))


def track(sal: np.ndarray, dev: np.ndarray, lo_row: int, hi_row: int, cfg: dict, rate: float,
          edge_sal: np.ndarray | None = None) -> list:
    """Notes of the strongest single line between two rows of a salience map:
    [{"a", "b" (frames), "row", "pitch_dev", "level", "margin", "stability"}]."""
    n_rows, n_t = sal.shape
    lo_row, hi_row = max(0, lo_row), min(n_rows - 1, hi_row)
    if hi_row <= lo_row or n_t == 0:
        return []
    ref = song_reference(sal)
    if ref <= 0:
        return []
    part = sal[lo_row:hi_row + 1].astype(np.float64)
    hs = part.copy()
    for step, w in PARTIAL_WEIGHTS:
        a, b = lo_row + step, hi_row + 1 + step
        if a >= n_rows:
            break
        b = min(b, n_rows)
        hs[:b - a] += w * sal[a:b]
    frame_max = sal.max(axis=0).astype(np.float64)
    hs[part < float(cfg["fundamental_share"]) * frame_max[None, :]] = 0.0
    # a candidate that is much weaker than the row an octave (or a twelfth, two octaves) below is
    # that row's overtone, not a note of its own
    over = float(cfg["overtone_ratio"])
    for step in (12, 19, 24):
        a = lo_row - step
        below = np.zeros_like(part)
        if a >= 0:
            below = sal[a:a + part.shape[0]].astype(np.float64)
        else:
            below[-a:] = sal[0:part.shape[0] + a]
        hs[below >= over * part] = 0.0
    best = hs.argmax(axis=0)
    top = hs[best, np.arange(n_t)]
    # the best candidate that is not the same pitch class family (octave / fifth related)
    rows = np.arange(hs.shape[0])[:, None]
    related = np.zeros_like(hs, bool)
    for step in (0, 1, -1) + tuple(HARMONIC_STEPS) + tuple(-s for s in HARMONIC_STEPS):
        related |= rows == (best[None, :] + step)
    rival = np.where(related, 0.0, hs).max(axis=0)
    mar = np.where(top > 0, 1.0 - rival / np.maximum(top, 1e-12), 0.0)
    voiced = (top >= float(cfg["voicing_rel"]) * ref) & (mar >= float(cfg["min_margin"]))
    pitch = np.where(voiced, best, -1)
    width = int(cfg["median_frames"]) | 1
    if width > 1:
        pitch = ndi.median_filter(pitch, size=width, mode="nearest")
    min_frames = max(2, int(round(float(cfg["min_note_s"]) * rate)))
    gap = int(round(float(cfg["max_gap_s"]) * rate))
    out = []
    for row in np.unique(pitch[pitch >= 0]).tolist():
        mask = dsp.close_gaps(pitch == row, gap)
        for a, b in dsp.runs(mask):
            if b - a < min_frames:
                continue
            level = part[row, a:b]
            cuts = [0] + split_reattacks(level, float(cfg["reattack_ratio"])) + [b - a]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                if c1 - c0 < min_frames:
                    continue
                x0, x1 = a + c0, a + c1
                d = dev[lo_row + row, x0:x1].astype(np.float64)
                centre = float(np.median(d))
                e0, e1 = x0, x1
                if edge_sal is not None:
                    floor = float(cfg["edge_ratio"]) * float(np.median(level[c0:c1]))
                    e0, e1 = widen(edge_sal[lo_row + row], x0, x1, floor, int(round(float(cfg["edge_reach_s"]) * rate)))
                    e0 = x0 if c0 > 0 else e0              # a cut inside a run is already in place
                    e1 = x1 if c1 < b - a else e1
                out.append({"a": e0, "b": e1, "row": lo_row + row, "pitch_dev": centre,
                            "level": float(part[row, x0:x1].mean()) / ref,
                            "margin": float(mar[x0:x1].mean()),
                            "stability": float(np.mean(np.abs(d - centre) <= 0.25))})
    out.sort(key=lambda n: (n["a"], n["row"]))
    return out


class PitchDetector(Detector):
    id = "pitch"
    version = "1"
    fields = ("notes",)
    uses_stems = True
    uses_notes = True

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        best: dict = {}

        def put(s, e, pitch, layer, conf, backend):
            s, e = max(0, s), min(bv.n_ticks, e)
            if e <= s:
                e = s + SIXTEENTH
            if e > bv.n_ticks:
                return
            key = (s, layer)
            item = span_item(grid, s, e, pitch=round(float(pitch), 2), layer=layer,
                             confidence=r4(clip01(conf)), backend=backend)
            if key not in best or (e - s, conf) > (best[key]["end_tick"] - s, best[key]["confidence"]):
                best[key] = item

        notes = ctx.backend_notes
        if notes is not None:
            for n in notes:
                put(nearest_line(grid, n["start_s"]), nearest_line(grid, n["end_s"]), n["pitch"],
                    n.get("layer") or "lead", n.get("confidence", 0.7), ctx.notes_backend)
        else:
            for layer, src, comp, backend in ctx.melodic_sources():
                sal, dev, rate = src.salience(comp), src.pitch_dev(comp), src.tonal_rate
                passes = []
                if layer in ("harmonic", "lead", "vocal"):
                    passes.append(("lead" if layer == "harmonic" else layer, int(cfg["melody_lo_midi"]), int(cfg["melody_hi_midi"])))
                if layer == "bass" or (layer == "harmonic" and cfg["bass_notes"]):
                    passes.append(("bass", int(cfg["bass_lo_midi"]), int(cfg["bass_hi_midi"])))
                for name, lo, hi in passes:
                    for n in track(sal, dev, lo - src.midi_lo, hi - src.midi_lo, cfg, rate, src.salience("full")):
                        conf = (0.3 + 0.7 * n["margin"]) * (0.5 + 0.5 * n["stability"])
                        put(nearest_line(grid, n["a"] / rate), nearest_line(grid, n["b"] / rate),
                            src.midi_lo + n["row"] + n["pitch_dev"], name, conf, backend)
        order = sorted(best, key=lambda k: (k[0], k[1]))
        return {"notes": [best[k] for k in order]}
