"""base.py — the one interface every detector has, and the helpers they share.

A detector is a class with an `id`, a `version` (bumped whenever its output changes, which also
invalidates its cache entries), the detectors it `needs` (it reads their fields from the song map
so far and must cope when they are empty), the song-map `fields` it writes, and

    run(ctx, grid, cfg, songmap) -> {field: items}

`ctx` is the `AudioContext`, `grid` the simfile's `Grid`, `cfg` this detector's resolved thresholds
(a dict; `detectors.yaml` merged with the run's overrides). Nothing else is passed in and nothing
is written anywhere else, so adding a detector is one class and one registry line (NFR-4).
"""
from __future__ import annotations

import numpy as np

from ...model import TPB, TPM, Grid, snap_of

SIXTEENTH = TPB // 4            # 12 ticks
TWENTYFOURTH = TPB // 6         # 8 ticks: the triplet grid (a 12th is two of them)
BAR = TPM                       # 192 ticks: four beats


class Detector:
    id: str = ""
    version: str = "1"
    needs: tuple = ()
    fields: tuple = ()
    uses_stems: bool = False    # listens to a stem when the stems backend is on
    uses_notes: bool = False    # reads the notes backend's transcription when it is on

    def backend(self, ctx) -> str:
        """The backend its items come from in this run: "dsp", or the model backend(s) it used."""
        names = []
        if self.uses_stems and ctx.stems_backend != "off":
            names.append(ctx.stems_backend)
        if self.uses_notes and ctx.notes_backend != "off":
            names.append(ctx.notes_backend)
        return "+".join(names) if names else "dsp"

    def run(self, ctx, grid: Grid, cfg: dict, songmap: dict) -> dict:
        raise NotImplementedError


# ------------------------------------------------------------------------------------------------
# numbers
# ------------------------------------------------------------------------------------------------
def r4(x) -> float:
    return round(float(x), 4)


def clip01(x) -> float:
    return float(min(1.0, max(0.0, float(x))))


def margin(value: float, threshold: float, full: float) -> float:
    """0 when `value` is at `threshold`, 1 when it reaches `full` (either direction)."""
    if full == threshold:
        return 1.0 if value >= threshold else 0.0
    return clip01((value - threshold) / (full - threshold))


# ------------------------------------------------------------------------------------------------
# snapping
# ------------------------------------------------------------------------------------------------
def snap_points(grid: Grid, times, tol_s: float, tol_16ths: float, triplet_bias: float) -> dict:
    """Snap heard times to the chart grid. Each goes to the nearest 16th line, or to a triplet
    line (24ths; a 12th is every other one) when that is clearly closer (`triplet_bias`).
    Returns arrays: tick, time_s (of the line), error_s (line minus heard), on_grid (within the
    tolerance), triplet, tol_s."""
    times = np.atleast_1d(np.asarray(times, np.float64))
    ft = grid.ticks_at(times)
    t16 = np.round(ft / SIXTEENTH) * SIXTEENTH
    t24 = np.round(ft / TWENTYFOURTH) * TWENTYFOURTH
    tm16, tm24 = grid.times(t16), grid.times(t24)
    e16, e24 = tm16 - times, tm24 - times
    sixteenth_s = np.maximum(grid.times(t16 + SIXTEENTH) - tm16, 1e-3)
    tol = np.minimum(float(tol_s), float(tol_16ths) * sixteenth_s)
    trip = ((t24 % SIXTEENTH) != 0) & (np.abs(e24) <= tol) & (np.abs(e24) < float(triplet_bias) * np.abs(e16))
    tick = np.where(trip, t24, t16).astype(np.int64)
    err = np.where(trip, e24, e16)
    return {"tick": tick, "time_s": np.where(trip, tm24, tm16), "error_s": err,
            "on_grid": np.abs(err) <= tol, "triplet": trip, "tol_s": tol}


def grid_factor(snap: dict, offgrid_confidence: float) -> np.ndarray:
    """What snapping does to confidence: full on the line, 0.6 at the edge of the tolerance, and a
    low ceiling for an onset that is on no line at all (it is reported, not silently moved)."""
    rel = np.abs(snap["error_s"]) / np.maximum(snap["tol_s"], 1e-6)
    return np.where(snap["on_grid"], 1.0 - 0.4 * np.minimum(rel, 1.0) ** 2, float(offgrid_confidence))


def nearest_line(grid: Grid, time_s: float, step: int = SIXTEENTH) -> int:
    return int(round(grid.tick_at(time_s) / step)) * step


def span_ticks(grid: Grid, start_s: float, end_s: float, step: int = SIXTEENTH, inward: float = 0.4) -> tuple:
    """Ticks of a heard span. Each end goes to the nearest `step` line when it is within `inward`
    of a step of it, and otherwise to the next line inside the span, so a span never claims a line
    the sound does not reach."""
    fs, fe = grid.tick_at(start_s) / step, grid.tick_at(end_s) / step
    s = round(fs) if abs(fs - round(fs)) <= inward else np.ceil(fs)
    e = round(fe) if abs(fe - round(fe)) <= inward else np.floor(fe)
    return int(s) * step, int(e) * step


def span_item(grid: Grid, start_tick: int, end_tick: int, **more) -> dict:
    item = {"start_tick": int(start_tick), "end_tick": int(end_tick),
            "start_s": r4(grid.time(start_tick)), "end_s": r4(grid.time(end_tick))}
    item.update(more)
    return item


# ------------------------------------------------------------------------------------------------
# reading the song map so far
# ------------------------------------------------------------------------------------------------
def onset_table(songmap: dict, bands=None) -> dict:
    """The song map's onsets as arrays (tick, strength, confidence, heard time), ascending by tick.
    `bands` keeps only those bands; an onset heard in several bands appears once per band."""
    rows = [o for o in songmap.get("onsets") or [] if bands is None or o["band"] in bands]
    return {"tick": np.array([o["tick"] for o in rows], np.int64),
            "strength": np.array([o["strength"] for o in rows], np.float64),
            "confidence": np.array([o["confidence"] for o in rows], np.float64),
            "heard_s": np.array([o["time_s"] - o["snap_error_s"] for o in rows], np.float64),
            "band": [o["band"] for o in rows]}


def merged_onsets(songmap: dict, bands=None) -> dict:
    """One row per tick: the strongest onset of any (kept) band there."""
    tab = onset_table(songmap, bands)
    best: dict = {}
    for i, tick in enumerate(tab["tick"].tolist()):
        j = best.get(tick)
        if j is None or tab["strength"][i] > tab["strength"][j]:
            best[tick] = i
    idx = np.array([best[t] for t in sorted(best)], int)
    return {"tick": tab["tick"][idx], "strength": tab["strength"][idx],
            "confidence": tab["confidence"][idx], "heard_s": tab["heard_s"][idx]}


__all__ = ["Detector", "SIXTEENTH", "TWENTYFOURTH", "BAR", "TPB", "TPM", "r4", "clip01", "margin",
           "snap_points", "grid_factor", "nearest_line", "span_ticks", "span_item", "onset_table",
           "merged_onsets", "snap_of"]
