"""feel — per section: straight or triplet grid, how much swing, how much syncopation.

Every onset has a heard position inside its beat (0..48 ticks, from the time it was heard, not
from where it was snapped). The lines only a straight grid has (the 16ths at 12 and 36) are
weighed against the lines only a triplet grid has (8, 16, 32, 40); positions near a line count
with a triangular weight. `swing` is where the off-beat eighth sits on the way from straight (24
ticks, 0.0) to full triplet swing (32 ticks, 1.0), or the same for the off-beat sixteenths when
the section has no eighth-level evidence. `syncopation` is the share of onset weight (strength,
low and mid bands) that is off the beat.

Confidence grows with the number of onsets in the section and with how one-sided the grid
evidence is.
"""
from __future__ import annotations

import numpy as np

from .base import TPB, Detector, clip01, merged_onsets, r4, span_item


def _near(phi: np.ndarray, line: float, half: float) -> np.ndarray:
    d = np.abs(((phi - line + TPB / 2.0) % TPB) - TPB / 2.0)
    return np.maximum(0.0, 1.0 - d / half)


class FeelDetector(Detector):
    id = "feel"
    version = "1"
    needs = ("sections", "onsets")
    fields = ("feel",)

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        on = merged_onsets(songmap)
        rhythm = merged_onsets(songmap, bands=tuple(cfg["syncopation_bands"]))
        sections = songmap.get("sections") or []
        spans = [(s["id"], s["start_tick"], s["end_tick"]) for s in sections] or [(None, 0, bv.n_ticks)]
        half = float(cfg["line_halfwidth_ticks"])
        out = []
        for sid, a, b in spans:
            sel = (on["tick"] >= a) & (on["tick"] < b)
            w = on["strength"][sel]
            phi = np.mod(grid.ticks_at(on["heard_s"][sel]), TPB) if int(sel.sum()) else np.zeros(0)
            total = float(w.sum())
            n = int(sel.sum())
            grid_kind, swing, decisive = "straight", 0.0, 0.0
            if n >= int(cfg["min_onsets"]) and total > 0:
                straight = float((w * (_near(phi, 12, half) + _near(phi, 36, half))).sum())
                triplet = float((w * (_near(phi, 8, half) + _near(phi, 16, half) + _near(phi, 32, half) + _near(phi, 40, half))).sum())
                if triplet >= float(cfg["triplet_ratio"]) * straight and triplet >= float(cfg["triplet_min_share"]) * total:
                    grid_kind = "triplet"
                decisive = abs(triplet - straight) / max(triplet + straight, 1e-9)
                # eighth-level swing: where the off-beat eighth sits between 24 and 32 ticks
                in8 = (phi >= 24 - half) & (phi <= 32 + half - 1)
                m8 = float(w[in8].sum())
                d16 = np.where(phi < 24, phi - 12.0, phi - 36.0)
                in16 = (d16 >= -half) & (d16 <= 4 + half) & ~in8
                m16 = float(w[in16].sum())
                if m8 >= float(cfg["swing_min_share"]) * total:
                    swing = clip01((float((w[in8] * phi[in8]).sum()) / m8 - 24.0) / 8.0)
                elif m16 >= float(cfg["swing_min_share"]) * total:
                    swing = clip01((float((w[in16] * d16[in16]).sum()) / m16) / 4.0)
                if swing < float(cfg["swing_floor"]):
                    swing = 0.0                        # timing scatter, not swing
            rsel = (rhythm["tick"] >= a) & (rhythm["tick"] < b)
            src = rhythm if int(rsel.sum()) >= int(cfg["min_onsets"]) else on
            ssel = rsel if src is rhythm else sel
            sw = src["strength"][ssel]
            sphi = np.mod(grid.ticks_at(src["heard_s"][ssel]), TPB) if int(ssel.sum()) else np.zeros(0)
            off = np.abs(((sphi + TPB / 2.0) % TPB) - TPB / 2.0) > float(cfg["on_beat_ticks"])
            sync = float(sw[off].sum()) / float(sw.sum()) if float(sw.sum()) > 0 else 0.0
            evidence = clip01(n / float(cfg["full_evidence_onsets"]))
            if n < int(cfg["min_onsets"]):
                conf, sync = 0.2 * evidence, 0.0
            elif grid_kind == "triplet":
                conf = clip01(0.3 + 0.7 * decisive) * (0.4 + 0.6 * evidence)
            else:
                conf = clip01(0.55 + 0.45 * decisive) * (0.4 + 0.6 * evidence)
            item = {"section": sid}
            item.update(span_item(grid, a, b, swing=r4(swing), syncopation=r4(sync)))
            item.update({"grid": grid_kind, "confidence": r4(conf), "backend": "dsp"})
            out.append(item)
        return {"feel": out}
