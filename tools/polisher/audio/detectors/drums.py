"""drums — kick, snare, hat and crash events, by band rules on the percussive signal (or on the
drum stem when the stems backend is on).

Every percussive attack is measured by how much power it adds in the low, mid and high bands,
relative to the song's own strong hits in that band (so the rules do not depend on the mix level):

  kick    a clear low-band hit
  snare   a mid-band burst that is broadband (noise-like across the mid band, reaching the highs)
  hat     a high-band hit that is gone within a few hundredths of a second
  crash   a strong high-band hit whose tail is still there a quarter of a second later
  unknown a percussive attack that fits none of these (toms, claps, stabs)

One attack can be two things at once (a crash on a kick), so there is one item per tick and kind.
Confidence is the margin by which the weakest rule passed, scaled by the snap to the grid and
raised a little when the mix-level `onsets` detector heard something on the same tick.
"""
from __future__ import annotations

import numpy as np

from .. import dsp
from .base import Detector, clip01, grid_factor, margin, r4, snap_of, snap_points
from .onsets import flux_peaks


class DrumsDetector(Detector):
    id = "drums"
    version = "1"
    needs = ("onsets",)
    fields = ("drums",)
    uses_stems = True

    def run(self, ctx, grid, cfg, songmap) -> dict:
        src, comp, backend = ctx.source("drums")
        bv = ctx.beat_view(grid)
        rate = src.frame_rate
        # ---- candidate attacks: flux peaks of the three bands, merged when they coincide ----
        cands = []
        for band in ("low", "mid", "high"):
            t, height, mar, frames = flux_peaks(src, comp, band, cfg)
            cands += [(float(t[i]), int(frames[i]), float(height[i]), float(mar[i])) for i in range(len(t))]
        cands.sort()
        events = []                                     # [time, frame, height, margin] of the strongest member
        for c in cands:
            if events and c[0] - events[-1][4] <= float(cfg["merge_s"]):
                if c[2] > events[-1][2]:
                    events[-1][:4] = c
                continue
            events.append(list(c) + [c[0]])               # [4] = time of the group's first peak
        if not events:
            return {"drums": []}
        frames = np.array([e[1] for e in events], int)
        times = np.array([e[0] for e in events])
        peak_margin = np.array([e[3] for e in events])

        # ---- what each attack added, per analysis band ----
        bp = src.band_powers(comp)
        n_t = bp.shape[1]
        pre_raw = frames[:, None] + np.arange(-5, -1)[None, :]
        pre_ok = (pre_raw >= 0).astype(np.float32)                   # before the audio starts: silence
        pre_idx = np.clip(pre_raw, 0, n_t - 1)
        post_idx = np.clip(frames[:, None] + np.arange(-1, 4)[None, :], 0, n_t - 1)
        pre = (bp[:, pre_idx] * pre_ok[None, :, :]).mean(axis=2)
        post = bp[:, post_idx].max(axis=2)
        rise = np.maximum(post - pre, 0.0).astype(np.float64)        # (bands, events)
        masks = {b: src.band_mask(b) for b in ("low", "mid", "high")}
        d = {b: rise[masks[b]].sum(axis=0) for b in masks}
        floor = float(cfg["power_floor"])
        rel = {}
        for b in masks:
            strong = d[b][d[b] > floor]
            ref = float(np.percentile(strong, float(cfg["ref_pct"]))) if len(strong) else 0.0
            rel[b] = np.clip(d[b] / ref, 0.0, 4.0) if ref > floor else np.zeros(len(frames))
        dens = rise[masks["mid"]] / src.band_widths[masks["mid"]][:, None]
        flat = np.exp(np.log(dens + 1e-12).mean(axis=0)) / np.maximum(dens.mean(axis=0), 1e-12)
        high_share = d["high"] / np.maximum(d["mid"] + d["high"], 1e-12)
        # the tail: the least high-band power between two points after the attack, over the peak
        # (measured on the whole signal: the split hands a long noise tail to the harmonic side)
        hp = src.power("full", "high")
        a = int(round(float(cfg["tail_start_s"]) * rate))
        b_ = int(round(float(cfg["tail_end_s"]) * rate))
        tail_idx = np.clip(frames[:, None] + np.arange(a, max(a + 1, b_))[None, :], 0, n_t - 1)
        hp_pre = (hp[pre_idx] * pre_ok).mean(axis=1)
        hp_peak = np.maximum(hp[post_idx].max(axis=1) - hp_pre, 1e-12)
        tail = np.clip((hp[tail_idx].min(axis=1) - hp_pre) / hp_peak, 0.0, 1.0)

        snap = snap_points(grid, times, cfg["snap_tolerance_s"], cfg["snap_tolerance_16ths"], cfg["triplet_bias"])
        gfac = grid_factor(snap, cfg["offgrid_confidence"])
        heard = {int(o["tick"]) for o in songmap.get("onsets") or []}
        have_onsets = bool(heard)

        best: dict = {}
        order = {"kick": 0, "snare": 1, "hat": 2, "crash": 3, "unknown": 4}
        for i in range(len(frames)):
            tick = int(snap["tick"][i])
            if tick < 0 or tick > bv.n_ticks:
                continue
            lo, mid, hi = float(rel["low"][i]), float(rel["mid"][i]), float(rel["high"][i])
            kinds = []
            is_kick = lo >= cfg["kick_min"]
            if is_kick:
                kinds.append(("kick", lo, margin(lo, cfg["kick_min"], 1.0)))
            is_snare = (mid >= cfg["snare_min"] and flat[i] >= cfg["snare_flatness"]
                        and high_share[i] >= cfg["snare_high_share"]
                        and (not is_kick or mid >= cfg["snare_over_kick"] * lo))
            if is_snare:
                m = min(margin(mid, cfg["snare_min"], 1.0), margin(float(flat[i]), cfg["snare_flatness"], 0.6))
                kinds.append(("snare", mid, m))
            if hi >= cfg["crash_min"] and tail[i] >= cfg["crash_tail_ratio"]:
                m = min(margin(hi, cfg["crash_min"], 1.5), margin(float(tail[i]), cfg["crash_tail_ratio"], 0.5))
                kinds.append(("crash", hi, m))
            elif hi >= cfg["hat_min"] and not is_snare:
                m = min(margin(hi, cfg["hat_min"], 1.0),
                        margin(float(cfg["crash_tail_ratio"]) - float(tail[i]), 0.0, float(cfg["crash_tail_ratio"])))
                kinds.append(("hat", hi, m))
            if not kinds and max(lo, mid, hi) >= cfg["unknown_min"]:
                kinds.append(("unknown", max(lo, mid, hi), 0.0))
            for kind, strength, m in kinds:
                conf = (0.35 + 0.65 * m) * (0.5 + 0.5 * peak_margin[i]) * float(gfac[i])
                if have_onsets and tick not in heard:
                    conf *= float(cfg["unheard_factor"])
                if kind == "unknown":
                    conf = min(conf, 0.4)
                key = (tick, order[kind])
                item = {"tick": tick, "time_s": r4(snap["time_s"][i]), "kind": kind,
                        "strength": r4(clip01(strength)), "snap_error_s": r4(snap["error_s"][i]),
                        "snap": snap_of(tick), "confidence": r4(clip01(conf)), "backend": backend}
                if cfg["debug"]:
                    item["debug"] = {"low": r4(lo), "mid": r4(mid), "high": r4(hi), "flat": r4(flat[i]),
                                     "high_share": r4(high_share[i]), "tail": r4(tail[i])}
                if key not in best or item["strength"] > best[key]["strength"]:
                    best[key] = item
        return {"drums": [best[k] for k in sorted(best)]}
