"""sustain — held tones: one pitch that stays salient and steady in the harmonic signal for at
least `min_beats`.

Each pitched source (the harmonic part of the mix; or the vocal, other and bass stems) is reduced
to a salience map, one row per semitone. A run of one row that stays above a song-relative level,
is not struck again and does not fade is a held tone; runs that are overtones of a lower run are
dropped, and three or more different tones held together become one `pad`. The layer is a guess
from the register (`bass` under ~150 Hz), the length (`pad` when very long) and whether the tone
is the loudest thing in its range (`lead`, otherwise `harmonic`); `vocal` only comes from the
vocal stem. With the notes backend, its note lengths are used instead.

Confidence is pitch stability and level steadiness; strength is level and length on a song scale.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from .base import SIXTEENTH, TPB, Detector, clip01, nearest_line, r4, span_item
from .tonal import drop_partials, overlap, song_reference, tone_runs


class SustainDetector(Detector):
    id = "sustain"
    version = "1"
    fields = ("sustains",)
    uses_stems = True
    uses_notes = True

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        min_ticks = int(round(float(cfg["min_beats"]) * TPB))
        notes = ctx.backend_notes
        if notes is not None:
            return {"sustains": self._from_notes(notes, ctx, grid, bv, cfg, min_ticks)}

        beat_s = np.diff(bv.beat_times)
        shortest = float(beat_s[beat_s > 0].min()) if np.any(beat_s > 0) else 0.5
        items = []
        for layer, src, comp, backend in ctx.melodic_sources():
            sal, dev, rate = src.salience(comp), src.pitch_dev(comp), src.tonal_rate
            ref = song_reference(sal)
            found = tone_runs(sal, dev, rate, rel_frame=float(cfg["rel_frame"]), rel_song=float(cfg["rel_song"]),
                              max_gap_s=float(cfg["max_gap_s"]),
                              min_s=0.8 * float(cfg["min_beats"]) * shortest,
                              reattack_ratio=float(cfg["reattack_ratio"]),
                              reattack_frames=int(cfg["reattack_frames"]),
                              release_ratio=float(cfg["release_ratio"]), song_ref=ref,
                              edge_sal=src.salience("full"), edge_reach_s=float(cfg["edge_reach_s"]))
            found = drop_partials(found, float(cfg["partial_overlap"]), float(cfg["fundamental_ratio"]))
            bass_row = int(cfg["bass_max_midi"]) - src.midi_lo
            top = sal[max(0, bass_row):].max(axis=0) if sal.shape[0] > bass_row else sal.max(axis=0)
            cands = []
            for r in found:
                s = nearest_line(grid, r["a"] / rate)
                e = nearest_line(grid, r["b"] / rate)
                s, e = max(0, s), min(bv.n_ticks, e)
                if e - s < min_ticks:
                    continue
                seg = sal[r["row"], r["a"]:r["b"]]
                if len(seg) == 0:
                    continue
                r = dict(r, s=s, e=e, beats=(e - s) / TPB,
                         dominance=float(np.mean(seg >= float(cfg["lead_share"]) * np.maximum(top[r["a"]:r["b"]], 1e-12))),
                         midi=src.midi_lo + r["row"] + r["pitch_dev"], level=r["amp"] / max(ref, 1e-12))
                cands.append(r)
            # three or more different tones held together are one pad
            used = set()
            groups = []
            for i, r in enumerate(cands):
                if i in used:
                    continue
                group = [i]
                for j in range(i + 1, len(cands)):
                    if j in used or cands[j]["row"] == r["row"]:
                        continue
                    if overlap(r, cands[j]) >= float(cfg["chord_overlap"]):
                        group.append(j)
                if len(group) >= int(cfg["pad_min_voices"]):
                    used.update(group)
                    groups.append(group)
            for group in groups:
                rs = [cands[i] for i in group]
                s = int(round(float(np.median([r["s"] for r in rs])) / SIXTEENTH)) * SIXTEENTH
                e = int(round(float(np.median([r["e"] for r in rs])) / SIXTEENTH)) * SIXTEENTH
                if e - s < min_ticks:
                    continue
                items.append({"s": s, "e": e, "layer": "vocal" if layer == "vocal" else "pad", "pitch": None,
                              "level": float(np.sqrt(np.sum([r["level"] ** 2 for r in rs]))),
                              "conf": float(np.mean([self._conf(r) for r in rs])), "backend": backend})
            for i, r in enumerate(cands):
                if i in used:
                    continue
                if layer in ("vocal", "bass"):
                    lay = layer
                elif r["midi"] < float(cfg["bass_max_midi"]):
                    lay = "bass"
                elif r["beats"] >= float(cfg["pad_min_beats"]):
                    lay = "pad"
                elif r["dominance"] >= float(cfg["lead_dominance"]):
                    lay = "lead"
                else:
                    lay = "harmonic"
                items.append({"s": r["s"], "e": r["e"], "layer": lay, "pitch": r["midi"], "level": r["level"],
                              "conf": self._conf(r), "backend": backend})

        # one item per (start, end, layer): the loudest
        best: dict = {}
        for it in items:
            key = (it["s"], it["e"], it["layer"])
            if key not in best or it["level"] > best[key]["level"]:
                best[key] = it
        items = [best[k] for k in sorted(best)]
        level = dsp.robust_unit(np.array([it["level"] for it in items]), 95.0) if items else []
        out = []
        for it, lv in zip(items, level):
            beats = (it["e"] - it["s"]) / TPB
            strength = clip01(0.6 * float(lv) + 0.4 * min(1.0, beats / 8.0))
            out.append(span_item(grid, it["s"], it["e"], layer=it["layer"],
                                 pitch=None if it["pitch"] is None else round(float(it["pitch"]), 2),
                                 strength=r4(strength), confidence=r4(clip01(it["conf"])), backend=it["backend"]))
        return {"sustains": out}

    @staticmethod
    def _conf(r: dict) -> float:
        return (0.25 + 0.45 * r["stability"] + 0.30 * r["steadiness"]) * (0.7 + 0.3 * min(1.0, r["dominance"] * 2.0))

    def _from_notes(self, notes, ctx, grid, bv, cfg, min_ticks) -> list:
        out = []
        for n in notes:
            s = max(0, nearest_line(grid, n["start_s"]))
            e = min(bv.n_ticks, nearest_line(grid, n["end_s"]))
            if e - s < min_ticks:
                continue
            layer = n.get("layer") or "harmonic"
            if layer not in ("vocal", "lead", "bass", "pad", "harmonic"):
                layer = "harmonic"
            beats = (e - s) / TPB
            out.append(span_item(grid, s, e, layer=layer, pitch=round(float(n["pitch"]), 2),
                                 strength=r4(clip01(0.5 * float(n.get("strength", 0.6)) + 0.5 * min(1.0, beats / 8.0))),
                                 confidence=r4(clip01(n.get("confidence", 0.7))), backend=ctx.notes_backend))
        out.sort(key=lambda x: (x["start_tick"], x["end_tick"], x["layer"], x["pitch"]))
        return out
