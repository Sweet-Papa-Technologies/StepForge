"""chartmap.py — the chart read against the song (design: Chart analysis / Other chart measurements).

`SongIndex` is the song map prepared for fast lookups: sections, onsets by time, silences, energy.
`ChartMap` holds what the chart does in those terms: notes per section and bar, the rhythm
signature of every bar on a 16th grid, which onset each note lines up with, the followed layer per
section, pattern n-grams, feet shares and an estimated meter. The same code scores the base chart,
checks every edit and measures the result.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right

import numpy as np

from .model import LONG_TYPES, MINE, STEP_TYPES, TPB, TPM, Chart, snap_of

BANDS = ("low", "mid", "high", "full")
SIXTEENTH = TPB // 4


def _conf(item: dict) -> float:
    return float(item.get("confidence", 0.0) or 0.0)


class SongIndex:
    """The song map, indexed. Built once per song and shared by every difficulty."""

    def __init__(self, songmap: dict, grid, n_ticks: int, tol: dict | None = None):
        self.map = songmap or {}
        self.grid = grid
        tol = tol or {}
        self.align_tol_s = float(tol.get("tol_s", 0.035))
        self.onset_floor = float(tol.get("min_strength", 0.15))
        self.onset_conf = float(tol.get("min_confidence", 0.3))
        self.n_ticks = int(max(n_ticks, TPM))
        # ---- sections: the detector's, or 8-bar blocks when it gave none -------------------
        secs = [dict(s) for s in self.map.get("sections") or []]
        self.sections_from_detector = bool(secs)
        if not secs:
            step = 8 * TPM
            secs = [{"id": f"B{i}", "start_tick": t, "end_tick": min(t + step, self.n_ticks), "label": "",
                     "repeats": None, "energy": 0.5, "energy_rank": 0.5, "confidence": 0.0, "backend": "none"}
                    for i, t in enumerate(range(0, self.n_ticks, step))]
        secs.sort(key=lambda s: s["start_tick"])
        secs[-1]["end_tick"] = max(secs[-1]["end_tick"], self.n_ticks)
        self.sections = secs
        self._sec_starts = [s["start_tick"] for s in secs]
        self.sec_id = {s["id"]: i for i, s in enumerate(secs)}
        # ---- onsets by band, strongest reading per tick ------------------------------------
        self.onsets = [o for o in self.map.get("onsets") or []
                       if float(o.get("strength", 0.0)) >= self.onset_floor and _conf(o) >= self.onset_conf]
        self.onsets.sort(key=lambda o: (o["time_s"], o["band"]))
        self._onset_t = [o["time_s"] for o in self.onsets]
        self.band_t = {b: [o["time_s"] for o in self.onsets if o["band"] == b] for b in BANDS}
        self.has_onsets = bool(self.onsets)
        best: dict = {}
        for o in self.onsets:
            if o["tick"] not in best or o["strength"] > best[o["tick"]]["strength"]:
                best[o["tick"]] = o
        self.onset_at = best                                   # tick -> strongest onset there
        self.onset_ticks = sorted(best)
        self.drum_at: dict = {}                                # tick -> strongest drum hit there
        for d in self.map.get("drums") or []:
            self.drum_at[d["tick"]] = max(self.drum_at.get(d["tick"], 0.0), float(d.get("strength", 0.0) or 0.0))
        # ---- starts of pitched notes (a sung or played lead): a sound with a soft attack ----
        pitched_conf = float(tol.get("pitched_min_confidence", 0.5))
        self._pitched_t = sorted(float(n["start_s"]) for n in self.map.get("notes") or []
                                 if "start_s" in n and _conf(n) >= pitched_conf)
        # ---- silences and energy ------------------------------------------------------------
        self.silences = sorted(self.map.get("silences") or [], key=lambda s: s["start_tick"])
        en = self.map.get("energy") or {}
        self.energy = list(en.get("per_beat") or [])

    # ---- lookups --------------------------------------------------------------------------- #
    def section_index(self, tick: int) -> int:
        return max(0, min(len(self.sections) - 1, bisect_right(self._sec_starts, tick) - 1))

    def section(self, tick: int) -> dict:
        return self.sections[self.section_index(tick)]

    def energy_at(self, tick: int) -> float:
        if not self.energy:
            return 0.5
        return float(self.energy[max(0, min(len(self.energy) - 1, tick // TPB))])

    def nearest_onset(self, time_s: float, band: str | None = None):
        """(onset time - time_s) of the nearest onset in `band` (any band when None), or None."""
        ts = self._onset_t if band is None else self.band_t.get(band, [])
        if not ts:
            return None
        i = bisect_left(ts, time_s)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(ts):
                d = ts[j] - time_s
                if best is None or abs(d) < abs(best):
                    best = d
        return best

    def aligned_bands(self, time_s: float) -> tuple:
        """The bands that have an onset within tolerance of `time_s`."""
        out = []
        for b in BANDS:
            d = self.nearest_onset(time_s, b)
            if d is not None and abs(d) <= self.align_tol_s:
                out.append(b)
        return tuple(out)

    def on_pitched(self, time_s: float) -> bool:
        """Does a pitched note (the lead line: a voice, a synth) start within tolerance of `time_s`?
        Such a note often has no attack the onset detector keeps, so a step on it reads as a step
        on no sound when it is the very thing the chart follows."""
        ts = self._pitched_t
        i = bisect_left(ts, time_s)
        return any(0 <= j < len(ts) and abs(ts[j] - time_s) <= self.align_tol_s for j in (i - 1, i))

    def is_aligned(self, time_s: float) -> bool:
        d = self.nearest_onset(time_s)
        return d is not None and abs(d) <= self.align_tol_s

    def onset_strength(self, tick: int) -> float:
        o = self.onset_at.get(tick)
        return float(o["strength"]) if o else 0.0

    def onsets_between(self, start_tick: int, end_tick: int) -> list:
        """Ticks in [start_tick, end_tick) that carry an onset."""
        a = bisect_left(self.onset_ticks, start_tick)
        b = bisect_left(self.onset_ticks, end_tick)
        return self.onset_ticks[a:b]

    def in_silence(self, tick: int, kinds=("silence",)):
        for s in self.silences:
            if s["start_tick"] <= tick < s["end_tick"] and s["kind"] in kinds:
                return s
            if s["start_tick"] > tick:
                break
        return None


def bar_signature(ticks, bar_start: int) -> int:
    """16-bit rhythm signature of one bar: bit k set when a step falls on 16th slot k (a note
    between two slots counts on the earlier one)."""
    sig = 0
    for t in ticks:
        sig |= 1 << min(15, (t - bar_start) // SIXTEENTH)
    return sig


def signature_similarity(a: list, b: list) -> float:
    """Rhythm likeness of two sections' bar signatures, 0..1: shared 16th slots over all used slots,
    bar by bar, over the bars both have. Two empty bars are alike."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    total = 0.0
    for x, y in zip(a[:n], b[:n]):
        union = bin(x | y).count("1")
        total += 1.0 if union == 0 else bin(x & y).count("1") / union
    return total / n


def ngram_entropy(tokens: list, n: int = 3) -> float:
    """Normalised entropy (0..1) of the n-grams of `tokens`: 0 when one n-gram repeats, 1 when
    every n-gram differs."""
    if len(tokens) < n + 1:
        return 0.0
    counts: dict = {}
    for i in range(len(tokens) - n + 1):
        g = tuple(tokens[i:i + n])
        counts[g] = counts.get(g, 0) + 1
    total = sum(counts.values())
    if total <= 1:
        return 0.0
    h = -sum(c / total * math.log(c / total) for c in counts.values())
    return h / math.log(total)


def estimate_meter(chart: Chart) -> float:
    """A continuous difficulty estimate from objective features: the sustained note rate (the same
    4-second peak the engine's own meter heuristic uses) plus jump, hold and fine-note shares. It
    is only ever compared with the base chart's own estimate."""
    rows = chart.rows()
    if not rows:
        return 0.0
    times = [r.time_s for r in rows]
    peak, j = 0.0, 0
    for i in range(len(times)):
        while j < len(times) and times[j] - times[i] < 4.0:
            j += 1
        peak = max(peak, (j - i) / 4.0)
    n = len(rows)
    jumps = sum(1 for r in rows if len(r.cols) >= 2) / n
    longs = sum(1 for r in rows if r.starts_long) / n
    fine = sum(1 for r in rows if snap_of(r.tick) > 16) / n
    dur = max(1.0, times[-1] - times[0])
    mean = n / dur
    return 1.0 + 1.25 * peak + 0.6 * mean + 2.5 * jumps + 1.0 * longs + 3.0 * fine


def intro_runs(rows: list, rule: dict | None = None, clean: bool = False, before_tick: int | None = None) -> list:
    """The chart's opening, cut into runs of rows with empty chart between them, each marked as an
    island (a false start) or not.

    The chart begins at its first sustained phrase (`phrase_rows` rows within `phrase_measures`
    measures), or at `before_tick` when that is later (the engine passes where the base chart
    began, so an edit cannot move the start to make room for itself). Before that, a run of at
    most `max_rows` rows with empty chart after it is an island.

    Two readings of the same rule:
      the guard (what no edit may create or grow): the empty stretch, counted from the end of any
        hold that starts in the run, is `guard_gap_s` seconds or `guard_gap_measures` measures;
      the clean-up (`clean`: what the rests pass takes out of a base chart): the run starts
        within `opening_s` seconds of the song, the next step is `clean_gap_s` seconds after its
        last one, and no hold starting in it rings on for `bridge_share` of that gap.

    Returns [{"rows": [row index], "ticks": [tick], "start_tick", "end_tick" (the next row's
    tick), "gap_s", "island": bool}], in chart order."""
    rule = rule or {}
    max_rows = int(rule.get("max_rows", 3))
    need = int(rule.get("phrase_rows", 4))
    span = int(float(rule.get("phrase_measures", 2)) * TPM)
    n = len(rows)
    first = next((i for i in range(n - need + 1) if rows[i + need - 1].tick - rows[i].tick <= span), None)
    if first is None:
        return []
    if before_tick is not None:
        first = max(first, next((i for i, r in enumerate(rows) if r.tick >= before_tick), n))
    if clean:
        gap_s, gap_ticks = float(rule.get("clean_gap_s", 4.0)), None
    else:
        gap_s, gap_ticks = float(rule.get("guard_gap_s", 3.5)), int(float(rule.get("guard_gap_measures", 2)) * TPM)
    opening = float(rule.get("opening_s", 20.0))
    bridge = float(rule.get("bridge_share", 0.5))

    def rings(r) -> int:
        """The tick where the row stops sounding: its own, or the end of a hold that starts on it."""
        return max([r.tick] + [x.end_tick for x in r.notes if x.type in LONG_TYPES])

    def empty(a, b) -> tuple:
        """(seconds, ticks) of empty chart between row `a` and the next row `b`."""
        end = a.tick if clean else min(rings(a), b.tick)
        share = (end - a.tick) / max(1, b.tick - a.tick)
        return (b.time_s - a.time_s) * (1.0 - share), b.tick - end

    def far(a, b) -> bool:
        s, t = empty(a, b)
        return s >= gap_s or (gap_ticks is not None and t >= gap_ticks)

    out = []
    i = 0
    while i < first:
        j = i
        while j + 1 < n and not far(rows[j], rows[j + 1]):
            j += 1
        if j >= first or j + 1 >= n:
            break                                              # this run is the start of the chart itself
        group, nxt = rows[i:j + 1], rows[j + 1]
        island = len(group) <= max_rows
        if island and clean:
            held = max(rings(r) for r in group)
            island = group[0].time_s <= opening and held - group[-1].tick < bridge * (nxt.tick - group[-1].tick)
        out.append({"rows": list(range(i, j + 1)), "ticks": [r.tick for r in group],
                    "start_tick": group[0].tick, "end_tick": nxt.tick,
                    "gap_s": round(float(nxt.time_s - group[-1].time_s), 3), "island": island})
        i = j + 1
    return out


def intro_islands(rows: list, rule: dict | None = None, clean: bool = False, before_tick: int | None = None) -> list:
    """The false starts among `intro_runs`: a few steps, then a long stretch of nothing, before
    the chart really begins."""
    return [g for g in intro_runs(rows, rule, clean, before_tick) if g["island"]]


def chart_start(rows: list, rule: dict | None = None) -> int | None:
    """The tick of the chart's first sustained phrase, or None when it has none."""
    rule = rule or {}
    need = int(rule.get("phrase_rows", 4))
    span = int(float(rule.get("phrase_measures", 2)) * TPM)
    return next((rows[i].tick for i in range(len(rows) - need + 1) if rows[i + need - 1].tick - rows[i].tick <= span), None)


# ------------------------------------------------------------------------------------------------
# pad problems read straight off the rows (v0.3): quick repeats on one panel, stray note values
# ------------------------------------------------------------------------------------------------
def fast_jack_runs(rows: list, min_s: float) -> list:
    """Runs of single steps on one panel, each sooner than `min_s` after the one before, with no
    mine on that panel between two of them (a mine marks a foot switch). Returns a list of runs,
    each a list of row indexes, two rows or more: the pad's "one panel twice" and jackhammers."""
    out, i, n = [], 0, len(rows)
    while i < n:
        j = i
        if len(rows[i].cols) == 1:
            c = rows[i].cols[0]
            while j + 1 < n and rows[j + 1].cols == rows[i].cols and rows[j + 1].time_s - rows[j].time_s < min_s \
                    and c not in rows[j + 1].mines:
                j += 1
        if j > i:
            out.append(list(range(i, j + 1)))
        i = j + 1
    return out


def _swung(song: SongIndex, tick: int, rule: dict) -> bool:
    """Does the song swing at `tick`, surely enough to leave a lone swung step alone?"""
    for f in song.map.get("feel") or []:
        if f["start_tick"] <= tick < f["end_tick"]:
            return (f.get("grid") == "triplet" and float(f.get("swing", 0.0)) >= float(rule.get("swing_min", 0.5))
                    and _conf(f) >= float(rule.get("swing_confidence", 0.6)))
    return False


def stray_snaps(rows: list, song: SongIndex, rule: dict | None) -> list:
    """Steps whose note value has nothing around it to make sense of it. Two kinds:

      off_grid   a 12th or a 24th that is not part of a triplet figure (`min_figure` steps or more,
                 one triplet apart). Where the song swings (`_swung`), a swung pair (the step and a
                 step on the beat right after it, or the one before) is left alone too, unless the
                 same measure also holds 16ths.
      flam       a 16th closer than `flam_s` to a step on a quarter or an 8th, the two of them alone
                 (`sparse_gap_s` of nothing on both sides): a flam the player cannot see coming.
                 Left alone when the pair comes round again a beat, two beats or a measure away
                 (a gallop), or when the drums play the flam: a drum hit of `flam_keep_strength`
                 on both steps. One loud hit on the 16th is not a flam (v0.3: the play-test chart
                 had a snare at 0.72 on the 16th and a hat at 0.26 on the beat before it).
                 `flam_drums: "sixteenth"` is the wider reading: any sound or drum hit of that
                 strength on the 16th alone keeps the pair.

    Returns [{"row", "tick", "kind"}, ...] in row order."""
    if not rule or not rows:
        return []
    snaps = tuple(int(x) for x in rule.get("snaps", (12, 24)))
    need = int(rule.get("min_figure", 3))
    flam_s = float(rule.get("flam_s", 0.0))
    sparse = float(rule.get("sparse_gap_s", 0.35))
    keep = float(rule.get("flam_keep_strength", 2.0))
    both = str(rule.get("flam_drums", "both")) != "sixteenth"
    ticks = [r.tick for r in rows]
    have = set(ticks)
    n = len(rows)
    sixteenths: set = set()                                   # measures that hold a 16th
    for t in ticks:
        if snap_of(t) == 16:
            sixteenths.add(t // TPM)
    out = []
    for i, r in enumerate(rows):
        s = snap_of(r.tick)
        if s in snaps:
            figure = False
            for step in (TPB // 3, TPB // 6):                  # a run of 12ths, or of 24ths (which passes over 12ths)
                lo = hi = i
                while lo > 0 and ticks[lo] - ticks[lo - 1] == step:
                    lo -= 1
                while hi + 1 < n and ticks[hi + 1] - ticks[hi] == step:
                    hi += 1
                figure = figure or hi - lo + 1 >= need
            if figure:
                continue
            if s == 12 and r.tick // TPM not in sixteenths and _swung(song, r.tick, rule):
                nxt, prv = r.tick + TPB // 3, r.tick - 2 * (TPB // 3)
                if r.tick % TPB == 2 * (TPB // 3) and ((nxt in have) or (prv in have)):
                    continue
            out.append({"row": i, "tick": r.tick, "kind": "off_grid"})
        elif s == 16 and flam_s > 0 and len(r.cols) == 1:
            for j in (i - 1, i + 1):
                if not 0 <= j < n or snap_of(ticks[j]) > 8 or abs(rows[j].time_s - r.time_s) >= flam_s:
                    continue
                a, b = min(i, j), max(i, j)
                before = rows[a].time_s - rows[a - 1].time_s if a else float("inf")
                after = rows[b + 1].time_s - rows[b].time_s if b + 1 < n else float("inf")
                if before < sparse or after < sparse:
                    continue
                if any((ticks[a] + d) in have and (ticks[b] + d) in have for d in (-TPM, -2 * TPB, -TPB, TPB, 2 * TPB, TPM)):
                    continue                                   # a gallop: the figure comes round again
                on_16th = song.drum_at.get(r.tick, 0.0)
                if (min(on_16th, song.drum_at.get(ticks[j], 0.0)) if both else max(on_16th, song.onset_strength(r.tick))) >= keep:
                    continue                                   # the drums play the flam: a hit on both steps
                out.append({"row": i, "tick": r.tick, "kind": "flam"})
                break
    return out


class ChartMap:
    """What one chart does, measured against the song. Rebuilt after an edit (it is cheap)."""

    def __init__(self, chart: Chart, song: SongIndex, analysis=None):
        self.chart = chart
        self.song = song
        self.analysis = analysis
        rows = chart.rows()
        self.rows = rows
        self.row_ticks = [r.tick for r in rows]
        n_sec = len(song.sections)
        self.sec_rows = [[] for _ in range(n_sec)]             # row indexes per section
        for i, r in enumerate(rows):
            self.sec_rows[song.section_index(r.tick)].append(i)
        self.n_steps = sum(len(r.cols) for r in rows)
        self.n_rows = len(rows)
        self._aligned: dict = {}                               # row index -> lines up with an onset
        self._sigs: dict = {}
        self._bands: dict = {}
        self._islands: dict = {}

    def has_row(self, tick: int) -> bool:
        i = bisect_left(self.row_ticks, tick)
        return i < len(self.row_ticks) and self.row_ticks[i] == tick

    def intro_runs(self, rule: dict | None = None, clean: bool = False, before_tick: int | None = None) -> list:
        key = (clean, before_tick, tuple(sorted((rule or {}).items())))
        if key not in self._islands:
            self._islands[key] = intro_runs(self.rows, rule, clean, before_tick)
        return self._islands[key]

    def intro_islands(self, rule: dict | None = None, clean: bool = False, before_tick: int | None = None) -> list:
        return [g for g in self.intro_runs(rule, clean, before_tick) if g["island"]]

    # ---- density --------------------------------------------------------------------------- #
    def section_beats(self, i: int) -> float:
        s = self.song.sections[i]
        return max(1.0, (s["end_tick"] - s["start_tick"]) / TPB)

    def section_density(self, i: int) -> float:
        """Rows per beat in section `i`."""
        return len(self.sec_rows[i]) / self.section_beats(i)

    def densities(self) -> list:
        return [self.section_density(i) for i in range(len(self.song.sections))]

    def density_energy_match(self) -> float:
        """Rank correlation of per-section density with the sections' energy rank, mapped to 0..1.
        0.5 when there is nothing to correlate."""
        dens = self.densities()
        energy = [float(s.get("energy", s.get("energy_rank", 0.5)) or 0.0) for s in self.song.sections]
        if len(dens) < 3 or len(set(energy)) < 2 or len(set(dens)) < 2:
            return 0.5
        rd = np.argsort(np.argsort(np.asarray(dens), kind="stable"), kind="stable").astype(float)
        re = np.argsort(np.argsort(np.asarray(energy), kind="stable"), kind="stable").astype(float)
        c = np.corrcoef(rd, re)[0, 1]
        return 0.5 if not np.isfinite(c) else float((c + 1.0) / 2.0)

    # ---- rhythm ---------------------------------------------------------------------------- #
    def section_signature(self, i: int) -> list:
        """One 16-bit signature per bar of section `i`."""
        if i not in self._sigs:
            s = self.song.sections[i]
            start = s["start_tick"] - s["start_tick"] % TPM
            n_bars = max(1, math.ceil((s["end_tick"] - start) / TPM))
            bars = [[] for _ in range(n_bars)]
            for ri in self.sec_rows[i]:
                t = self.rows[ri].tick
                bars[min(n_bars - 1, (t - start) // TPM)].append(t)
            self._sigs[i] = [bar_signature(ts, start + b * TPM) for b, ts in enumerate(bars)]
        return self._sigs[i]

    def repeat_pairs(self) -> list:
        """(earlier section index, later section index) for every section that repeats another."""
        out = []
        for i, s in enumerate(self.song.sections):
            ref = s.get("repeats")
            if ref is not None and ref in self.song.sec_id and self.song.sec_id[ref] != i:
                out.append((self.song.sec_id[ref], i))
        return out

    def consistency(self) -> float:
        pairs = self.repeat_pairs()
        if not pairs:
            return 0.5
        return sum(signature_similarity(self.section_signature(a), self.section_signature(b))
                   for a, b in pairs) / len(pairs)

    # ---- variety --------------------------------------------------------------------------- #
    def section_tokens(self, i: int) -> list:
        """Per row of the section: what the step is relative to the one before (same panel, a
        neighbour, the far side; jump shapes; hold starts), with its note value. This is the
        vocabulary blandness is counted in."""
        out = []
        prev = None
        for ri in self.sec_rows[i]:
            r = self.rows[ri]
            if len(r.cols) >= 2:
                tok = ("J",) + r.cols
            else:
                c = r.cols[0]
                if prev is None or len(prev) != 1:
                    tok = ("S", c)
                else:
                    tok = ("M", (c - prev[0]) % 4)
            if r.starts_long:
                tok = tok + ("H",)
            out.append(tok + (min(snap_of(r.tick), 16),))
            prev = r.cols
        return out

    def variety(self, n: int = 3) -> float:
        vals = [ngram_entropy(self.section_tokens(i), n) for i in range(len(self.song.sections))
                if len(self.sec_rows[i]) >= 8]
        return sum(vals) / len(vals) if vals else 0.0

    # ---- music ----------------------------------------------------------------------------- #
    def row_aligned(self, ri: int) -> bool:
        """Does row `ri` line up with an onset? True for every row when no onsets were heard."""
        v = self._aligned.get(ri)
        if v is None:
            v = self._aligned[ri] = (not self.song.has_onsets) or self.song.is_aligned(self.rows[ri].time_s)
        return v

    def aligned_count(self, start_tick: int, end_tick: int) -> int:
        """Rows in [start_tick, end_tick) that line up with an onset."""
        lo, hi = bisect_left(self.row_ticks, start_tick), bisect_left(self.row_ticks, end_tick)
        return sum(1 for ri in range(lo, hi) if self.row_aligned(ri))

    def onset_alignment(self) -> float:
        n = len(self.rows)
        return sum(1 for ri in range(n) if self.row_aligned(ri)) / n if n else 1.0

    def row_bands(self, ri: int) -> tuple:
        if ri not in self._bands:
            self._bands[ri] = self.song.aligned_bands(self.rows[ri].time_s)
        return self._bands[ri]

    def followed_layer(self, i: int):
        """(band, share) of the band most rows of section `i` line up with; (None, 0) without
        onsets or notes."""
        idx = self.sec_rows[i]
        if not idx or not self.song.has_onsets:
            return None, 0.0
        counts = {b: 0 for b in BANDS[:3]}
        for ri in idx:
            for b in self.row_bands(ri):
                if b in counts:
                    counts[b] += 1
        band = max(counts, key=lambda b: (counts[b], -BANDS.index(b)))
        return (band, counts[band] / len(idx)) if counts[band] else (None, 0.0)

    def rest_alignment(self) -> float:
        """Share of the song's silence (in ticks) that is free of notes: 1 when every silence is
        clear. A silence holding notes counts as covered from its first note to its last."""
        total = covered = 0
        for s in self.song.silences:
            if s.get("kind") != "silence":
                continue
            a, b = s["start_tick"], s["end_tick"]
            total += b - a
            lo, hi = bisect_left(self.row_ticks, a), bisect_left(self.row_ticks, b)
            if hi > lo:
                covered += max(SIXTEENTH, self.row_ticks[hi - 1] - self.row_ticks[lo] + SIXTEENTH)
        return 1.0 if total == 0 else max(0.0, 1.0 - covered / total)

    # ---- body ------------------------------------------------------------------------------ #
    def feet_share(self) -> dict:
        """Share of steps per foot, and of holds per foot."""
        steps = {"L": 0, "R": 0}
        holds = {"L": 0, "R": 0}
        for n in self.chart.notes:
            if n.type in STEP_TYPES and n.foot in steps:
                steps[n.foot] += 1
                if n.type in LONG_TYPES:
                    holds[n.foot] += 1
        ts, th = sum(steps.values()), sum(holds.values())
        return {"left_steps": steps["L"] / ts if ts else 0.5, "left_holds": holds["L"] / th if th else 0.5,
                "holds": th}

    def facing_changes(self) -> list:
        """Ticks where the body's lean changes side (left of square to right of it, or back)."""
        if self.analysis is None or not self.analysis.facing:
            return []
        out = []
        side = 0
        for r, deg in zip(self.rows, self.analysis.facing):
            now = 1 if deg > 30.0 else -1 if deg < -30.0 else 0
            if now != 0 and side != 0 and now != side:
                out.append(r.tick)
            if now != 0:
                side = now
        return out

    def counts(self) -> dict:
        notes = self.chart.notes
        return {"notes": sum(1 for n in notes if n.type in STEP_TYPES), "rows": self.n_rows,
                "jumps": sum(1 for r in self.rows if len(r.cols) == 2),
                "hands": sum(1 for r in self.rows if len(r.cols) >= 3),
                "holds": sum(1 for n in notes if n.type == "hold"),
                "rolls": sum(1 for n in notes if n.type == "roll"),
                "mines": sum(1 for n in notes if n.type == MINE)}
