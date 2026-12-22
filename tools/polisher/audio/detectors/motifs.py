"""motifs — rhythmic figures of one or two bars that come back at least `min_occurrences` times.

Each bar of each band becomes a 16-slot pattern: which 16th lines carry a confident, on-grid
onset. Bars whose patterns differ in at most `max_mismatch` slots are the same pattern. A two-bar
figure is two different patterns in a row that recur as a pair; a one-bar figure is a pattern that
recurs on its own. Trivial patterns are not motifs: fewer than `min_onsets` onsets, onsets only on
the beats (four on the floor), or the same cell on every beat (a steady pulse).

Strength is how distinctive the figure is (off-beat content, two unlike halves) and how often it
returns, lowered when it is simply everywhere (that is the groove, not a figure). Confidence is the
confidence of the onsets that make it up, times how exactly its occurrences match.
"""
from __future__ import annotations

import numpy as np

from ..context import BANDS
from .base import BAR, SIXTEENTH, Detector, clip01, onset_table, r4

BEAT_SLOTS = (0, 4, 8, 12)
PREFERENCE = {"mid": 0, "full": 1, "low": 2, "high": 3}


def trivial(p: np.ndarray, min_onsets: int, slack: int) -> bool:
    """Not a figure: too few onsets, onsets on the beats only, or (within `slack` slots) the same
    cell on every beat, which is a steady pulse."""
    n = int(p.sum())
    if n < min_onsets:
        return True
    if n - int(p[list(BEAT_SLOTS)].sum()) <= slack and n <= 4 + slack:
        return True
    cells = p.reshape(4, 4)
    pulse = cells.sum(axis=0) >= 2                      # the cell most beats play
    return int(np.sum(cells != pulse[None, :])) <= slack


class MotifsDetector(Detector):
    id = "motifs"
    version = "1"
    needs = ("onsets",)
    fields = ("motifs",)

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        n_bars = bv.n_ticks // BAR
        if n_bars < int(cfg["min_occurrences"]):
            return {"motifs": []}
        min_occ = int(cfg["min_occurrences"])
        found = []
        for band in BANDS:
            tab = onset_table(songmap, bands=(band,))
            pat = np.zeros((n_bars, 16), bool)
            cf = np.zeros((n_bars, 16))
            for tick, s, c in zip(tab["tick"].tolist(), tab["strength"].tolist(), tab["confidence"].tolist()):
                if tick % SIXTEENTH or s < float(cfg["min_strength"]) or c < float(cfg["min_confidence"]):
                    continue
                bar, slot = divmod(tick, BAR)
                if bar < n_bars:
                    pat[bar, slot // SIXTEENTH] = True
                    cf[bar, slot // SIXTEENTH] = c
            # ---- cluster the bars' patterns ----
            protos: list = []
            cluster = np.zeros(n_bars, int)
            dist = np.zeros(n_bars, int)
            for b in range(n_bars):
                hit = None
                for k, proto in enumerate(protos):
                    d = int(np.sum(proto != pat[b]))
                    if d <= int(cfg["max_mismatch"]) and (hit is None or d < hit[1]):
                        hit = (k, d)
                if hit is None:
                    protos.append(pat[b].copy())
                    hit = (len(protos) - 1, 0)
                cluster[b], dist[b] = hit
            is_trivial = [trivial(p, int(cfg["min_onsets"]), int(cfg["pulse_slack"])) for p in protos]

            claimed = np.zeros(n_bars, bool)
            # ---- two-bar figures ----
            pairs: dict = {}
            for b in range(n_bars - 1):
                x, y = int(cluster[b]), int(cluster[b + 1])
                if x != y and not (is_trivial[x] and is_trivial[y]):
                    pairs.setdefault((x, y), []).append(b)
            for (x, y), starts in sorted(pairs.items(), key=lambda kv: (-len(kv[1]), kv[1][0])):
                occ, last = [], -2
                for b in starts:
                    if b - last >= 2 and not claimed[b] and not claimed[b + 1]:
                        occ.append(b)
                        last = b
                if len(occ) < min_occ:
                    continue
                for b in occ:
                    claimed[b] = claimed[b + 1] = True
                found.append(self._motif(band, 2, occ, [protos[x], protos[y]], pat, cf, dist, n_bars, cfg))
            # ---- one-bar figures ----
            for k, proto in enumerate(protos):
                if is_trivial[k]:
                    continue
                occ = [b for b in range(n_bars) if cluster[b] == k]
                if len(occ) < min_occ:
                    continue
                if np.mean(claimed[occ]) >= float(cfg["covered_share"]):
                    continue
                found.append(self._motif(band, 1, occ, [proto], pat, cf, dist, n_bars, cfg))

        # ---- the same figure heard in two bands is one motif ----
        found.sort(key=lambda m: (-m["strength"] * m["confidence"], PREFERENCE[m["layer"]], m["occ"][0]))
        kept = []
        for m in found:
            same = False
            for k in kept:
                if k["bars"] != m["bars"]:
                    continue
                a, b = set(m["occ"]), set(k["occ"])
                if len(a & b) / max(1, len(a | b)) >= float(cfg["same_overlap"]):
                    same = True
                    break
            if not same:
                kept.append(m)
        kept = kept[:int(cfg["max_motifs"])]
        kept.sort(key=lambda m: (m["occ"][0], -m["bars"], PREFERENCE[m["layer"]]))
        out = []
        for i, m in enumerate(kept):
            out.append({"id": f"M{i}", "bars": m["bars"], "occurrences": [int(b * BAR) for b in m["occ"]],
                        "start_s": [r4(grid.time(int(b * BAR))) for b in m["occ"]],
                        "signature": [[int(v) for v in row] for row in m["signature"]],
                        "layer": m["layer"], "strength": r4(m["strength"]), "confidence": r4(m["confidence"]),
                        "backend": "dsp"})
        return {"motifs": out}

    @staticmethod
    def _motif(band, bars, occ, protos, pat, cf, dist, n_bars, cfg) -> dict:
        sig = np.array(protos, bool)
        n_on = int(sig.sum())
        off = n_on - int(sig[:, list(BEAT_SLOTS)].sum())
        halves = 1.0 if (bars == 2 or not np.array_equal(sig[0, :8], sig[0, 8:])) else 0.0
        distinct = 0.7 * clip01((off / max(1, n_on)) / 0.6) + 0.3 * halves
        often = clip01((len(occ) - 2) / 6.0)
        cover = len(occ) * bars / max(1, n_bars)
        common = clip01((cover - 0.5) / 0.5)
        strength = clip01(0.5 * distinct + 0.5 * often) * (1.0 - 0.5 * common)
        confs, miss = [], []
        for b in occ:
            for j in range(bars):
                on = pat[b + j] & sig[j]
                if on.any():
                    confs.append(float(cf[b + j][on].mean()))
                miss.append(float(np.sum(pat[b + j] != sig[j])))
        exact = clip01(1.0 - float(np.mean(miss)) / 4.0) if miss else 0.0
        conf = clip01((float(np.mean(confs)) if confs else 0.0) * (0.5 + 0.5 * exact))
        return {"layer": band, "bars": bars, "occ": list(occ), "signature": sig, "strength": strength,
                "confidence": conf}
