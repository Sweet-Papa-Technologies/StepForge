"""accents — the hits that stand out, and the edges of phrases.

  hit           an onset that adds clearly more than the loud onsets around it (the unscaled
                onset strength against a high percentile of its neighbours) and is the biggest
                for a few beats either side
  crash         every crash the drums detector found
  phrase_start  the first strong onset of a phrase
  phrase_end    the last strong onset of a phrase

It reads the song map so far (onsets, drums, phrases); the only thing it measures itself is the
size of each onset, because the map's 0..1 strength stops at the song's loud hits. Confidence is the onset's own confidence scaled by how far it clears the rule, and for phrase
edges it is never higher than the phrase's confidence.

An accent is something the player lands on, so every kind needs a drum-like attack behind it
(`transient_min`): the percussive part of the signal must rise at the accent at least that share
as much as it does at the loud percussive onsets around it. A chord or bass change with no hit
under it has a large onset in the full mix and almost none in the percussive part, and is left
out. Every item carries the measured share as `transient`.
"""
from __future__ import annotations

import numpy as np

from .base import TPB, Detector, clip01, margin, merged_onsets, r4

ORDER = {"crash": 0, "hit": 1, "phrase_start": 2, "phrase_end": 3}


class AccentsDetector(Detector):
    id = "accents"
    version = "2"
    needs = ("onsets", "drums", "phrases")
    fields = ("accents",)

    def run(self, ctx, grid, cfg, songmap) -> dict:
        found: dict = {}
        on = merged_onsets(songmap, bands=tuple(cfg["bands"]))
        ticks, strength, conf = on["tick"], on["strength"], on["confidence"]
        n = len(ticks)
        support = self._support(ctx, cfg, on)
        need = float(cfg["transient_min"])

        def put(tick, kind, strength, conf, heard_s=None):
            share = support(int(tick), grid.time(int(tick)) if heard_s is None else heard_s)
            if share < need:
                return                                         # no hit under it: not something to land on
            key = (int(tick), ORDER[kind])
            item = {"tick": int(tick), "time_s": r4(grid.time(int(tick))), "kind": kind,
                    "strength": r4(clip01(strength)), "confidence": r4(clip01(conf)),
                    "transient": r4(min(share, 9.0)), "backend": "dsp"}
            if key not in found or item["strength"] > found[key]["strength"]:
                found[key] = item

        for d in songmap.get("drums") or []:
            if d["kind"] == "crash":
                put(d["tick"], "crash", d["strength"], d["confidence"],
                    float(d["time_s"]) - float(d.get("snap_error_s", 0.0) or 0.0))
        crash_ticks = {int(d["tick"]) for d in songmap.get("drums") or [] if d["kind"] == "crash"}
        local = np.zeros(n)
        if n:
            win = float(cfg["window_beats"]) * TPB
            lo = np.searchsorted(ticks, ticks - win, side="left")
            hi = np.searchsorted(ticks, ticks + win, side="right")
            for i in range(n):
                local[i] = float(np.median(strength[lo[i]:hi[i]])) if hi[i] - lo[i] >= int(cfg["min_neighbours"]) else 1.0
            # how much each onset added, unscaled, and the loud onsets around it
            env = ctx.flux("full", "full")
            f = np.round((on["heard_s"] + float(ctx.params["onset_latency_s"])) * ctx.frame_rate).astype(int)
            size = np.max(np.stack([env[np.clip(f + k, 0, len(env) - 1)] for k in range(-2, 3)]), axis=0)
            gap = float(cfg["min_gap_beats"]) * TPB
            g_lo = np.searchsorted(ticks, ticks - gap, side="left")
            g_hi = np.searchsorted(ticks, ticks + gap, side="right")
            for i in range(n):
                if strength[i] < float(cfg["min_strength"]) or conf[i] < float(cfg["min_onset_confidence"]):
                    continue
                if int(ticks[i]) in crash_ticks or hi[i] - lo[i] - 1 < int(cfg["min_neighbours"]):
                    continue
                near = size[g_lo[i]:g_hi[i]]
                if int(np.argmax(near)) + g_lo[i] != i:
                    continue                                   # not the (first) biggest of its neighbourhood
                others = np.delete(size[lo[i]:hi[i]], i - lo[i])
                ratio = float(size[i]) / max(float(np.percentile(others, float(cfg["reference_pct"]))), 1e-9)
                if ratio < float(cfg["hit_ratio"]):
                    continue
                m = margin(ratio, float(cfg["hit_ratio"]), 1.5 * float(cfg["hit_ratio"]))
                put(ticks[i], "hit", strength[i], conf[i] * (0.6 + 0.4 * m))

            for p in songmap.get("phrases") or []:
                if p["confidence"] < float(cfg["phrase_min_confidence"]):
                    continue
                a = int(np.searchsorted(ticks, p["start_tick"] - TPB // 4, side="left"))
                b = int(np.searchsorted(ticks, p["end_tick"], side="left"))
                idx = [i for i in range(a, b)
                       if strength[i] >= max(float(cfg["phrase_min_strength"]), min(local[i], 1.0) * float(cfg["phrase_ratio"]))]
                if not idx:
                    continue
                first, last = idx[0], idx[-1]
                put(ticks[first], "phrase_start", strength[first], min(conf[first], p["confidence"]))
                if ticks[last] - ticks[first] >= TPB:
                    put(ticks[last], "phrase_end", strength[last], min(conf[last], p["confidence"]))
        return {"accents": [found[k] for k in sorted(found)]}

    @staticmethod
    def _support(ctx, cfg: dict, on: dict):
        """A function (tick, heard time) -> how big the percussive attack there is, as a share of
        the loud percussive onsets around it (`transient_pct` of the onsets within `window_beats`
        either side). 1.0 is an ordinary loud drum hit of that stretch of the song."""
        env = ctx.flux("perc", "full")
        ticks = on["tick"]
        latency = float(ctx.params["onset_latency_s"])

        def size_at(heard_s) -> np.ndarray:
            f = np.round((np.atleast_1d(np.asarray(heard_s, np.float64)) + latency) * ctx.frame_rate).astype(int)
            return np.max(np.stack([env[np.clip(f + k, 0, len(env) - 1)] for k in range(-2, 3)]), axis=0)

        sizes = size_at(on["heard_s"]) if len(ticks) and len(env) else np.zeros(0)
        win = float(cfg["window_beats"]) * TPB
        pct = float(cfg["transient_pct"])
        few = int(cfg["min_neighbours"])
        at = {int(t): i for i, t in enumerate(ticks.tolist())}

        def support(tick: int, heard_s: float) -> float:
            if not len(env):
                return 0.0
            i = at.get(tick)
            own = float(sizes[i]) if i is not None else float(size_at(heard_s)[0])
            lo = int(np.searchsorted(ticks, tick - win, side="left"))
            hi = int(np.searchsorted(ticks, tick + win, side="right"))
            others = np.delete(sizes[lo:hi], i - lo) if i is not None else sizes[lo:hi]
            if len(others) < few:
                return 1.0                                     # too little around it to judge: kept
            return own / max(float(np.percentile(others, pct)), 1e-9)
        return support
