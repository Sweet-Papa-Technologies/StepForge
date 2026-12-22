"""patterns.py — one detector per Step Bible ID (design: Chart analysis / Pattern detectors; FR-22).

Each detector reads the foot-assigned chart and returns the instances of one Bible pattern, with
their start, end and member notes. Every counting threshold comes from the entry's `detect` block
in data/step_bible.yaml (FR-24): a detector that needs a number the data does not give stops with
an error naming the entry and the key.

Where a pattern is read from:
  flow patterns     the foot model's priced events and footing (crossover, spin, doublestep,
                    footswitch, sideswitch, kickswitch, candle, bracket). They depend on the
                    footing model: the same arrows are a crossover under `alternating` and one
                    foot taking two panels under `facing_forward`. None exist under `hands`.
  shape patterns    rows, feet and thresholds (triple, staircase, drill, jack, gallop, stream,
                    burst, crossover_sweep, the jump family, holds, rolls, mines ...)
  body flow         the facing track (sway, reversal, mirrored_flow)
  structure, anti   measurements; those that compare the chart with the song need the song map
                    and return nothing without it

`attack` cannot be seen in note data and is always empty. `gimmick` reports what the timing data
shows (stops, delays, more than one BPM).

    ctx = context_for(chart, bible, "alternating")
    detect("crossover", ctx)            # [Instance, ...] ordered by tick
    detect_all(ctx)                     # {bible id: [Instance, ...]}

`Instance.info` always says what the pattern is made of. Keys shared by most detectors:
  snap     a note value (16 = 16ths): for a one-row instance the grid line its tick sits on, for a
           longer one its fastest interval. This is what `limits.max_snap` is compared with.
  panels   the panels in order ("LDUR", or "L+R U+D" when jumps are involved)
  feet     the feet that take them ("LRLR"), from the footing in force
  marked   for flow patterns: a mine signalled it
"""
from __future__ import annotations

import functools
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

from .footmodel import LEFT, PL, PR, RIGHT
from .model import COLUMNS, PANEL_XY, TPB, TPM, snap_of

_X = tuple(p[0] for p in PANEL_XY)
_SHAPE_ORDER = {"L": 0, "U": 1, "D": 2, "R": 3}                    # spells L+R, U+D, L+D, L+U, D+R, U+R
_OPPOSITE_AXIS = (frozenset((0, 3)), frozenset((1, 2)))              # L+R and U+D: not corner jumps


@dataclass
class Instance:
    """One occurrence of a Bible pattern."""
    id: str                                   # Bible ID
    start_tick: int
    end_tick: int
    rows: list = field(default_factory=list)  # indexes into chart.rows()
    notes: list = field(default_factory=list)  # note ids
    info: dict = field(default_factory=dict)


class PatternError(KeyError):
    """A detector could not run: the Bible data lacks a threshold, or no detector fits the entry."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


# ------------------------------------------------------------------------------------------------
# context
# ------------------------------------------------------------------------------------------------
class PatternContext:
    """A chart, its footing under one profile, the Bible and (optionally) the song map, with the
    views of them the detectors share. Build a new one after the chart changes."""

    def __init__(self, chart, analysis, bible, songmap=None, profile: str = "sm_casual"):
        self.chart = chart
        self.analysis = analysis
        self.bible = bible
        self.songmap = songmap
        self.profile = profile
        self.slot = chart.slot
        self.rows = chart.rows()
        self.n = len(self.rows)
        self.ticks = [r.tick for r in self.rows]
        self.sizes = [len(r.cols) for r in self.rows]
        self.colsets = [frozenset(r.cols) for r in self.rows]
        self.model = getattr(analysis, "model", "alternating")
        self.pad = self.model != "hands"
        path = getattr(analysis, "path", None)
        feet = list(path.feet) if path is not None else []
        if len(feet) != self.n:
            raise ValueError(f"the footing covers {len(feet)} rows and the chart has {self.n}: "
                             "analyse the chart again before looking for patterns")
        self.feet = [dict(f) for f in feet]
        self.states = list(path.states) if path is not None else []
        self.facing = []
        if self.pad:
            for deg in getattr(analysis, "facing", None) or ():
                self.facing.append(float(deg) if deg is not None else (self.facing[-1] if self.facing else 0.0))
        self._memo: dict = {}
        self._results: dict = {}

    # ---- small helpers --------------------------------------------------------------------- #
    def spec(self, bible_id: str) -> dict:
        """The entry's `detect` block: the detector's kind and every threshold it counts with."""
        block = self.bible.detect(bible_id)
        if not isinstance(block, dict):
            raise PatternError(f"Step Bible entry {bible_id!r} has no detect block to count with")
        return block

    def lazy(self, key, build):
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def rows_in(self, start_tick: int, end_tick: int) -> range:
        """Row indexes with start_tick <= tick < end_tick."""
        return range(bisect_left(self.ticks, start_tick), bisect_left(self.ticks, end_tick))

    def panels(self, rows) -> str:
        parts = [shape_name(self.rows[i].cols) for i in rows]
        return "".join(parts) if all(self.sizes[i] == 1 for i in rows) else " ".join(parts)

    def feet_str(self, rows) -> str:
        parts = ["".join(str(self.feet[i].get(c, "?")) for c in self.rows[i].cols) for i in rows]
        return "".join(parts) if all(self.sizes[i] == 1 for i in rows) else " ".join(parts)

    def speed(self, rows) -> float:
        """The pattern's speed as a note value: the grid line of a single row, else the fastest
        interval between its rows."""
        gaps = [self.ticks[b] - self.ticks[a] for a, b in zip(rows, rows[1:]) if b != a]
        if not gaps:
            return snap_of(self.ticks[rows[0]]) if rows else 0
        return note_value(min(abs(g) for g in gaps))

    # ---- footing views --------------------------------------------------------------------- #
    @property
    def events_at(self) -> dict:
        """Row index -> the foot model's events on that row."""
        def build():
            out: dict = {}
            for e in getattr(self.analysis, "events", None) or ():
                out.setdefault(e.row, []).append(e)
            return out
        return self.lazy("events_at", build)

    def events_of(self, kinds) -> list:
        kinds = frozenset(kinds)
        return [e for e in getattr(self.analysis, "events", None) or () if e.kind in kinds]

    def kinds_in(self, first: int, last: int) -> set:
        at = self.events_at
        return {e.kind for i in range(first, last + 1) for e in at.get(i, ())}

    @property
    def last_step(self) -> dict:
        """Foot -> per row, the last earlier row that foot stepped on (None when there is none)."""
        def build():
            out = {"L": [], "R": []}
            seen = {"L": None, "R": None}
            for i in range(self.n):
                for foot in out:
                    out[foot].append(seen[foot])
                for foot in self.feet[i].values():
                    if foot in seen:
                        seen[foot] = i
            return out
        return self.lazy("last_step", build)

    @property
    def crossed_spans(self) -> list:
        """(first row, last row) of every stretch the feet spend crossed."""
        def build():
            if not self.pad:
                return []
            spans, start = [], None
            for i, st in enumerate(self.states):
                l, r, last = st[0], st[1], st[2]
                crossed = _X[l] > _X[r] or (l == r and ((last == LEFT and l == PR) or (last == RIGHT and r == PL)))
                if crossed and start is None:
                    start = i
                elif not crossed and start is not None:
                    spans.append((start, i - 1))
                    start = None
            if start is not None:
                spans.append((start, self.n - 1))
            return spans
        return self.lazy("crossed_spans", build)

    def turn(self, first: int, last: int) -> float:
        """The furthest the hips get from square to the screen over rows first..last, in degrees,
        following the turn through back-to-screen instead of jumping across it."""
        angle = self.facing[first - 1] if first > 0 else 0.0
        prev, peak = angle, abs(angle)
        for i in range(first, last + 1):
            step = (self.facing[i] - prev + 180.0) % 360.0 - 180.0
            if abs(step) == 180.0:                           # a half turn either way: keep turning
                step = 180.0 if angle >= 0 else -180.0
            angle += step
            prev = self.facing[i]
            peak = max(peak, abs(angle))
        return peak

    @property
    def runs(self) -> list:
        """(first row, last row, interval) of every maximal run of evenly spaced rows. A row that
        ends one run starts the next."""
        def build():
            out, i = [], 0
            while i < self.n - 1:
                gap = self.ticks[i + 1] - self.ticks[i]
                j = i + 1
                while j + 1 < self.n and self.ticks[j + 1] - self.ticks[j] == gap:
                    j += 1
                out.append((i, j, gap))
                i = j
            return out
        return self.lazy("runs", build)

    def gaps(self, min_ticks: int) -> list:
        """(row before, row after, start tick, end tick) of every stretch of at least `min_ticks`
        between the end of one note and the start of the next."""
        out, reach = [], None
        for i, row in enumerate(self.rows):
            if reach is not None and row.tick - reach >= min_ticks:
                out.append((i - 1, i, reach, row.tick))
            end = max(n.end_tick for n in row.notes)
            reach = end if reach is None else max(reach, end)
        return out

    # ---- song-map views -------------------------------------------------------------------- #
    def song(self, field_name: str) -> list:
        return list((self.songmap or {}).get(field_name) or [])

    @property
    def onsets(self) -> list:
        """(time, band, tick) of the onsets strong and sure enough to count, by time."""
        def build():
            tol = self.bible.tolerance("onset_align")
            floor_s, floor_c = tol.get("min_strength"), tol.get("min_confidence")
            out = []
            for o in self.song("onsets"):
                if floor_s is not None and o.get("strength", 1.0) < floor_s:
                    continue
                if floor_c is not None and o.get("confidence", 1.0) < floor_c:
                    continue
                tick = o.get("tick")
                time_s = o.get("time_s")
                if time_s is None:
                    time_s = self.chart.time(tick)
                if tick is None:
                    tick = int(round(self.chart.grid.tick_at(time_s)))
                out.append((float(time_s), str(o.get("band", "full")), int(tick)))
            out.sort()
            return out
        return self.lazy("onsets", build)

    @property
    def support(self) -> list:
        """Per row: the bands of the onsets that line up with it (empty when none does)."""
        def build():
            tol_s = need(self.bible.tolerance("onset_align"), "tol_s", "tolerances.onset_align")
            times = [o[0] for o in self.onsets]
            out = []
            for row in self.rows:
                lo = bisect_left(times, row.time_s - tol_s)
                hi = bisect_right(times, row.time_s + tol_s)
                out.append(frozenset(o[1] for o in self.onsets[lo:hi]))
            return out
        return self.lazy("support", build)

    def sections(self) -> list:
        """The song's sections as (id, start tick, end tick, item); the whole chart as one section
        when the song map has none."""
        items = self.song("sections")
        if items:
            return [(s.get("id"), int(s["start_tick"]), int(s["end_tick"]), s) for s in items]
        if not self.n:
            return []
        return [(None, 0, self.chart.last_tick + 1, {})]


def context_for(chart, bible, footing_model: str = "alternating", songmap=None, profile: str | None = None,
                footing_overrides: dict | None = None) -> PatternContext:
    """A context built from scratch: the footing block for `footing_model` (alternating,
    facing_forward or hands), the model, and the chart read with it. `footing_overrides` is laid
    over the block ({"brackets": True}, {"costs": {...}}). The profile defaults to `keyboard`
    for hands and `sm_casual` otherwise."""
    from . import config, footmodel
    model = footmodel.make_model(config.footing_block(footing_model, footing_overrides))
    analysis = footmodel.analyze(chart, model, config.defaults()["ambiguity"])
    if profile is None:
        profile = "keyboard" if footing_model == "hands" else "sm_casual"
    return PatternContext(chart, analysis, bible, songmap, profile)


# ------------------------------------------------------------------------------------------------
# registry
# ------------------------------------------------------------------------------------------------
DETECTORS: dict = {}          # Bible ID -> callable(ctx) -> list[Instance]
KINDS: dict = {}              # detect.kind -> the function behind it, for entries added in data only


def detector(*ids, kind: str | None = None):
    """Register a detector for these Bible IDs. With `kind`, the same function also serves any
    entry whose `detect.kind` names it, so a new entry of an existing kind needs no code."""
    def wrap(fn):
        for bible_id in ids:
            DETECTORS[bible_id] = functools.partial(fn, id=bible_id)
        if kind:
            KINDS[kind] = fn
        return fn
    return wrap


def detect(bible_id: str, ctx: PatternContext) -> list:
    """The instances of one Bible pattern in the context's chart, ordered by tick."""
    if bible_id in ctx._results:
        return ctx._results[bible_id]
    fn = DETECTORS.get(bible_id)
    if fn is None:
        kind = ctx.spec(bible_id).get("kind")
        if kind not in KINDS:
            raise PatternError(f"no pattern detector for Bible ID {bible_id!r} (detect.kind {kind!r})")
        fn = functools.partial(KINDS[kind], id=bible_id)
    found = fn(ctx)
    found.sort(key=lambda x: (x.start_tick, x.end_tick, x.rows[0] if x.rows else -1, x.notes[0] if x.notes else -1))
    ctx._results[bible_id] = found
    return found


def detect_all(ctx: PatternContext, ids=None) -> dict:
    """{Bible ID: instances} for `ids` (every Bible ID when not given), in the order asked."""
    return {bible_id: detect(bible_id, ctx) for bible_id in (ctx.bible.ids if ids is None else ids)}


# ------------------------------------------------------------------------------------------------
# shared pieces
# ------------------------------------------------------------------------------------------------
def need(spec: dict, key: str, where: str):
    """A threshold from the Bible data. `where` is a Bible ID (the key is read from its `detect`
    block) or a dotted place such as 'tolerances.accent'. The data not giving it is an error that
    names the place."""
    if key not in spec or spec[key] is None:
        place = f"{where}.{key}" if "." in where else f"entry {where!r}: detect.{key}"
        raise PatternError(f"Step Bible {place} is not set")
    return spec[key]


def note_value(interval_ticks: int):
    """An interval as a note value: 12 ticks is 16 (a 16th), 16 ticks is 12, 8 ticks is 24."""
    value = TPM / interval_ticks
    return int(value) if float(value).is_integer() else round(value, 2)


def shape_name(cols) -> str:
    """'L' for one panel, 'L+R', 'U+D', 'L+D' ... for several."""
    return "+".join(sorted((COLUMNS[c] for c in cols), key=_SHAPE_ORDER.__getitem__))


def token_set(token: str) -> frozenset:
    return frozenset(COLUMNS.index(ch) for ch in token.split("+"))


def parse_variant(text: str) -> tuple:
    """A template string as panel sets: 'LDUR' -> ({L}, {D}, {U}, {R}); 'L+R U+D' -> ({L,R}, {U,D})."""
    tokens = text.split() if (" " in text or "+" in text) else list(text)
    return tuple(token_set(t) for t in tokens)


def _max_interval(spec: dict, bible_id: str) -> float:
    """`min_snap: 8` reads "8ths or finer": rows at most 24 ticks apart."""
    return TPM / need(spec, "min_snap", bible_id)


def _inst(ctx, bible_id: str, rows, *, start=None, end=None, notes=None, **info) -> Instance:
    rows = list(rows)
    if notes is None:
        notes = [n.id for i in rows for n in ctx.rows[i].notes]
    if rows and "snap" not in info:
        info["snap"] = ctx.speed(rows)
    return Instance(bible_id, int(ctx.ticks[rows[0]] if start is None else start),
                    int(ctx.ticks[rows[-1]] if end is None else end), rows, list(notes), info)


def _same_foot_repeat(ctx, a: int, b: int) -> bool:
    """Rows a and b share a panel taken by the same foot (or finger)."""
    fa, fb = ctx.feet[a], ctx.feet[b]
    return any(fb.get(col) == foot for col, foot in fa.items())


def _windows(ctx, ticks_per_window: int) -> list:
    """Row-index ranges of consecutive windows from tick 0 to the chart's end."""
    if not ctx.n or ticks_per_window <= 0:
        return []
    count = ctx.chart.n_ticks // ticks_per_window + (1 if ctx.chart.n_ticks % ticks_per_window else 0)
    count = max(count, ctx.ticks[-1] // ticks_per_window + 1)
    return [ctx.rows_in(w * ticks_per_window, (w + 1) * ticks_per_window) for w in range(count)]


def _jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _near(sorted_ticks: list, tick: int, tol: int) -> bool:
    i = bisect_left(sorted_ticks, tick - tol)
    return i < len(sorted_ticks) and sorted_ticks[i] <= tick + tol


# ------------------------------------------------------------------------------------------------
# building blocks
# ------------------------------------------------------------------------------------------------
@detector("step", kind="single")
def _single(ctx, id):
    """One arrow on its own."""
    types = set(need(ctx.spec(id), "types", id))
    out = []
    for i, row in enumerate(ctx.rows):
        if ctx.sizes[i] == 1 and row.notes[0].type in types:
            out.append(_inst(ctx, id, [i], panels=ctx.panels([i]), feet=ctx.feet_str([i])))
    return out


@detector("staircase", "half_staircase", "jump_cross", "jump_diagonal", kind="sequence")
def _sequence(ctx, id):
    """Consecutive, evenly spaced rows that spell one of the entry's variants."""
    spec = ctx.spec(id)
    slowest = _max_interval(spec, id)
    by_length: dict = {}
    for text in need(spec, "variants", id):
        variant = parse_variant(text)
        by_length.setdefault(len(variant), set()).add(variant)
    out = []
    for length, variants in sorted(by_length.items()):
        free = 0                                            # two matches may share one end row, no more
        for i in range(ctx.n - length + 1):
            if i < free:
                continue
            if length > 1:
                gap = ctx.ticks[i + 1] - ctx.ticks[i]
                if gap > slowest or any(ctx.ticks[j + 1] - ctx.ticks[j] != gap for j in range(i + 1, i + length - 1)):
                    continue
            if tuple(ctx.colsets[i:i + length]) in variants:
                free = i + length - 1
                rows = list(range(i, i + length))
                feet = ctx.feet_str(rows)
                out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), feet=feet,
                                 alternating=all(a != b for a, b in zip(feet, feet[1:])),
                                 crossover="crossover" in ctx.kinds_in(i, i + length - 1)))
    return out


@detector("triple", "drill", kind="alternating_pair")
def _alternating_pair(ctx, id):
    """Maximal runs of single steps going back and forth between two panels at one interval."""
    spec = ctx.spec(id)
    low, high = need(spec, "min_notes", id), spec.get("max_notes")
    slowest = _max_interval(spec, id)
    out, i = [], 0
    while i < ctx.n - 1:
        if not (ctx.sizes[i] == 1 and ctx.sizes[i + 1] == 1 and ctx.colsets[i] != ctx.colsets[i + 1]):
            i += 1
            continue
        gap = ctx.ticks[i + 1] - ctx.ticks[i]
        j = i + 1
        while (j + 1 < ctx.n and ctx.sizes[j + 1] == 1 and ctx.colsets[j + 1] == ctx.colsets[j - 1]
               and ctx.ticks[j + 1] - ctx.ticks[j] == gap):
            j += 1
        length = j - i + 1
        if length >= low and (high is None or length <= high) and gap <= slowest:
            rows = list(range(i, j + 1))
            out.append(_inst(ctx, id, rows, panels=ctx.panels(rows[:2]), feet=ctx.feet_str(rows), length=length))
        i = j if j > i + 1 else i + 1
    return out


@detector("jack", kind="repeat")
def _repeat(ctx, id):
    """The same panel taken by the same foot (or finger) on consecutive rows."""
    spec = ctx.spec(id)
    low = need(spec, "min_notes", id)
    slowest = _max_interval(spec, id)
    widest = need(spec, "max_chord", id)
    out = []
    for col in range(len(COLUMNS)):
        i = 0
        while i < ctx.n:
            if col not in ctx.feet[i] or ctx.sizes[i] > widest:
                i += 1
                continue
            j = i
            while (j + 1 < ctx.n and ctx.sizes[j + 1] <= widest and ctx.feet[j + 1].get(col) == ctx.feet[i][col]
                   and ctx.ticks[j + 1] - ctx.ticks[j] <= slowest):
                j += 1
            if j - i + 1 >= low:
                rows = list(range(i, j + 1))
                notes = [n.id for r in rows for n in ctx.rows[r].notes if n.column == col]
                out.append(_inst(ctx, id, rows, notes=notes, panels=COLUMNS[col], feet=str(ctx.feet[i][col]),
                                 length=len(rows)))
            i = j + 1
    return out


@detector("gallop", kind="pair")
def _pair(ctx, id):
    """Two different panels close together, with clear air before and after."""
    spec = ctx.spec(id)
    intervals = {TPM / s for s in need(spec, "snaps", id)}
    air = need(spec, "min_gap_ratio", id)
    out = []
    for i in range(ctx.n - 1):
        gap = ctx.ticks[i + 1] - ctx.ticks[i]
        if gap not in intervals or ctx.sizes[i] != 1 or ctx.sizes[i + 1] != 1 or ctx.colsets[i] == ctx.colsets[i + 1]:
            continue
        if i > 0 and ctx.ticks[i] - ctx.ticks[i - 1] < air * gap:
            continue
        if i + 2 < ctx.n and ctx.ticks[i + 2] - ctx.ticks[i + 1] < air * gap:
            continue
        out.append(_inst(ctx, id, [i, i + 1], panels=ctx.panels([i, i + 1]), feet=ctx.feet_str([i, i + 1])))
    return out


@detector("stream", "burst", "jumpstream", "handstream", kind="run")
def _run(ctx, id):
    """Evenly spaced rows at one of the entry's note values, long (stream) or short (burst), with
    the chords the entry asks for (jumpstream, handstream)."""
    spec = ctx.spec(id)
    intervals = {TPM / s for s in need(spec, "snaps", id)}
    widest = need(spec, "max_chord", id)
    chord = spec.get("chord_size")
    out = []
    for first, last, gap in ctx.runs:
        if gap not in intervals:
            continue
        snap = note_value(gap)
        pieces, piece = [], []
        for i in range(first, last + 1):
            if ctx.sizes[i] > widest:
                pieces.append(piece)
                piece = []
                continue
            if piece and spec.get("break_on_repeat") and _same_foot_repeat(ctx, piece[-1], i):
                pieces.append(piece)
                piece = []
            piece.append(i)
        pieces.append(piece)
        for rows in pieces:
            if len(rows) < 2:
                continue
            if "min_measures" in spec and len(rows) < spec["min_measures"] * snap:
                continue
            if "min_notes" in spec and len(rows) < spec["min_notes"]:
                continue
            if "max_beats" in spec and (len(rows) - 1) * gap > spec["max_beats"] * TPB:
                continue
            chords = 0
            if chord is not None:
                chords = sum(1 for i in rows if ctx.sizes[i] == chord)
                if max(ctx.sizes[i] for i in rows) != chord or chords < need(spec, "min_chords", id):
                    continue
            kinds = ctx.kinds_in(rows[0], rows[-1])
            out.append(_inst(ctx, id, rows, snap=snap, length=len(rows), measures=round(len(rows) / snap, 2),
                             chords=chords, clean=not (kinds & {"doublestep", "facing_away"}),
                             candles=sum(1 for i in rows for e in ctx.events_at.get(i, ()) if e.kind == "candle")))
    return out


# ------------------------------------------------------------------------------------------------
# flow and foot control (from the footing; pad only)
# ------------------------------------------------------------------------------------------------
def _event_kinds(spec: dict, bible_id: str) -> list:
    kinds = list(need(spec, "events", bible_id))
    if spec.get("include_tolerated"):
        kinds += list(spec.get("tolerated_events") or ())
    return kinds


def _event_rows(ctx, event, span: str) -> list:
    """The rows an event is made of: the foot's own previous step to this one (`same_foot`), the
    other foot's step on the panel to this one (`other_foot`), or the row alone (`row`)."""
    if span == "row" or event.foot not in ("L", "R"):
        return [event.row]
    foot = event.foot if span == "same_foot" else ("R" if event.foot == "L" else "L")
    before = ctx.last_step[foot][event.row]
    return [event.row] if before is None else list(range(before, event.row + 1))


@detector("candle", "doublestep", "footswitch", "sideswitch", "bracket", kind="events")
def _events(ctx, id):
    """One instance per priced event of the entry's kinds."""
    if not ctx.pad:
        return []
    spec = ctx.spec(id)
    marked = set(spec.get("marked_events") or ())
    tolerated = set(spec.get("tolerated_events") or ())
    span = need(spec, "span", id)
    out = []
    for e in ctx.events_of(_event_kinds(spec, id)):
        rows = _event_rows(ctx, e, span)
        out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), feet=ctx.feet_str(rows), foot=e.foot,
                         event=e.kind, marked=e.kind in marked, tolerated=e.kind in tolerated))
    return out


@detector("kickswitch", kind="kickswitch")
def _kickswitch(ctx, id):
    """A doublestep onto the panel the other foot is standing on."""
    if not ctx.pad:
        return []
    spec = ctx.spec(id)
    marked = set(spec.get("marked_events") or ())
    out = []
    for e in ctx.events_of(_event_kinds(spec, id)):
        if e.row == 0 or ctx.sizes[e.row] != 1 or e.foot not in ("L", "R"):
            continue
        before = ctx.states[e.row - 1]
        other = before[1] if e.foot == "L" else before[0]
        if ctx.rows[e.row].cols[0] != other:
            continue
        rows = _event_rows(ctx, e, "same_foot")
        out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), feet=ctx.feet_str(rows), foot=e.foot,
                         event=e.kind, marked=e.kind in marked))
    return out


@detector("crossover", kind="crossed_span")
def _crossed_span(ctx, id):
    """One instance per stretch the feet spend crossed. `resolved` is false when the way out is a
    doublestep, a turn away from the screen or a crossed jump."""
    spec = ctx.spec(id)
    wanted = set(need(spec, "events", id))
    bad = set(need(spec, "unresolved_events", id))
    out = []
    for first, last in ctx.crossed_spans:
        entering = [e for i in range(first, last + 1) for e in ctx.events_at.get(i, ()) if e.kind in wanted]
        if not entering:
            continue
        way_out = last + 1 if last + 1 < ctx.n else None
        faults = sorted(ctx.kinds_in(first, last if way_out is None else way_out) & bad)
        foot = entering[0].foot
        before = ctx.states[first - 1] if first > 0 else (PL, PR)
        came_from = before[0] if foot == "L" else before[1]
        rows = list(range(first, last + 1))
        out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), feet=ctx.feet_str(rows), foot=foot,
                         resolved=not faults, unresolved_by=faults, exit_row=way_out,
                         full=came_from == (PL if foot == "L" else PR),
                         turn_deg=round(ctx.turn(first, last)),
                         snap=note_value(ctx.ticks[first] - ctx.ticks[first - 1]) if first > 0 else snap_of(ctx.ticks[first])))
    return out


@detector("spin", kind="spin")
def _spin(ctx, id):
    """A crossed stretch in which the body turns through at least `min_turn_deg`."""
    spec = ctx.spec(id)
    least = need(spec, "min_turn_deg", id)
    flags = set(spec.get("events") or ())
    out = []
    for first, last in ctx.crossed_spans:
        turn = ctx.turn(first, last)
        seen = sorted(ctx.kinds_in(first, last) & flags)
        if turn < least and not seen:
            continue
        rows = list(range(first, last + 1))
        out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), feet=ctx.feet_str(rows),
                         turn_deg=round(turn), events=seen, faces_away="facing_away" in seen,
                         exit_row=last + 1 if last + 1 < ctx.n else None))
    return out


@detector("crossover_sweep", kind="sweep")
def _sweep(ctx, id):
    """One foot stays on Up or Down while the other swings from side to side across it."""
    if not ctx.pad:
        return []
    spec = ctx.spec(id)
    anchors = {COLUMNS.index(p) for p in need(spec, "anchors", id)}
    sides = [COLUMNS.index(p) for p in need(spec, "sides", id)]
    low = need(spec, "min_notes", id)
    out, i = [], 0
    while i < ctx.n - 2:
        if ctx.sizes[i] != 1 or ctx.sizes[i + 1] != 1:
            i += 1
            continue
        a, b = ctx.rows[i].cols[0], ctx.rows[i + 1].cols[0]
        if a in sides and b in anchors:
            swing_first = True
        elif a in anchors and b in sides:
            swing_first = False
        else:
            i += 1
            continue
        anchor = b if swing_first else a
        anchor_foot = ctx.feet[i + 1 if swing_first else i].get(anchor)
        swing_foot = ctx.feet[i if swing_first else i + 1].get(a if swing_first else b)
        j, side = i, None
        while j < ctx.n and ctx.sizes[j] == 1:
            col = ctx.rows[j].cols[0]
            on_swing = (j - i) % 2 == (0 if swing_first else 1)
            if on_swing:
                if col not in sides or col == side or ctx.feet[j].get(col) != swing_foot:
                    break
                side = col
            elif col != anchor or ctx.feet[j].get(col) != anchor_foot:
                break
            j += 1
        length = j - i
        if length >= low and anchor_foot != swing_foot:
            rows = list(range(i, j))
            out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), feet=ctx.feet_str(rows), anchor=COLUMNS[anchor],
                             anchor_foot=anchor_foot, length=length))
            i = j - 1
        else:
            i += 1
    return out


def _facing_segments(ctx, min_deg: float) -> list:
    """Stretches the hips spend turned to one side: [side, first row, last row, rows turned]."""
    segments = []
    for i, deg in enumerate(ctx.facing):
        side = 1 if deg >= min_deg else -1 if deg <= -min_deg else 0
        if side == 0:
            continue
        if segments and segments[-1][0] == side:
            segments[-1][2] = i
            segments[-1][3] += 1
        else:
            segments.append([side, i, i, 1])
    return segments


@detector("sway", "reversal", kind="facing_change")
def _facing_change(ctx, id):
    """The facing changes side. A sway passes through square-on; a reversal (`abrupt`) flips
    within one step by at least `min_turn_deg`."""
    if not ctx.facing:
        return []
    spec = ctx.spec(id)
    abrupt = bool(need(spec, "abrupt", id))
    least_rows = need(spec, "min_rows", id)
    segments = _facing_segments(ctx, need(spec, "min_deg", id))
    phrase_starts = sorted(int(p["start_tick"]) for p in ctx.song("phrases"))
    phrase_tol = ctx.bible.tolerance("phrase").get("tol_ticks", 0)
    out = []
    for a, b in zip(segments, segments[1:]):
        if a[3] < least_rows or b[3] < least_rows:
            continue
        leave, arrive = a[2], b[1]
        adjacent = arrive == leave + 1
        turn = abs((ctx.facing[arrive] - ctx.facing[leave] + 180.0) % 360.0 - 180.0)
        if abrupt:
            if not adjacent or turn < need(spec, "min_turn_deg", id):
                continue
            if abs(ctx.facing[leave]) + abs(ctx.facing[arrive]) > 180.0:
                continue                                    # the turn went on through back-to-screen: a spin
        else:
            if adjacent or ctx.ticks[arrive] - ctx.ticks[leave] > need(spec, "max_gap_beats", id) * TPB:
                continue
        rows = list(range(leave, arrive + 1))
        out.append(_inst(ctx, id, rows, from_side="left" if a[0] > 0 else "right",
                         to_side="left" if b[0] > 0 else "right", turn_deg=round(turn),
                         change_tick=ctx.ticks[arrive],
                         on_phrase=_near(phrase_starts, ctx.ticks[arrive], phrase_tol) if phrase_starts else None))
    return out


@detector("mirrored_flow", kind="mirrored_facing")
def _mirrored_facing(ctx, id):
    """A phrase and its answer with the same rhythm and the opposite facing. The pairs come from
    the song map's call-and-response phrases, else from adjacent windows of the chart."""
    if not ctx.facing:
        return []
    spec = ctx.spec(id)
    least_rows, match = need(spec, "min_rows", id), need(spec, "min_match", id)
    tol, least_deg = need(spec, "tol_deg", id), need(spec, "min_deg", id)
    pairs = []
    phrases = {p.get("id"): p for p in ctx.song("phrases")}
    for p in phrases.values():
        call = phrases.get(p.get("answers"))
        if call is not None:
            length = min(int(call["end_tick"]) - int(call["start_tick"]), int(p["end_tick"]) - int(p["start_tick"]))
            pairs.append((int(call["start_tick"]), int(p["start_tick"]), length))
    if not pairs:
        end = ctx.ticks[-1] + 1 if ctx.n else 0
        for beats in need(spec, "window_beats", id):
            size = int(beats * TPB)
            pairs += [(start, start + size, size) for start in range(0, end, size) if start + size < end]
    out, used = [], []
    for call_start, answer_start, length in sorted(pairs, key=lambda p: (-p[2], p[0])):
        if any(s < answer_start + length and call_start < e for s, e in used):
            continue
        call = {ctx.ticks[i] - call_start: i for i in ctx.rows_in(call_start, call_start + length)}
        answer = {ctx.ticks[i] - answer_start: i for i in ctx.rows_in(answer_start, answer_start + length)}
        both = sorted(set(call) & set(answer))
        if len(both) < least_rows or len(both) < match * len(set(call) | set(answer)):
            continue
        if max(abs(ctx.facing[call[t]]) for t in both) < least_deg:
            continue
        mirrored = sum(1 for t in both if abs(ctx.facing[call[t]] + ctx.facing[answer[t]]) <= tol)
        turned = sum(1 for t in both if abs(ctx.facing[call[t]]) >= least_deg
                     and abs(ctx.facing[call[t]] + ctx.facing[answer[t]]) <= tol)
        if mirrored < match * len(both) or not turned:
            continue
        rows = sorted(set(call.values()) | set(answer.values()))
        used.append((call_start, answer_start + length))
        out.append(_inst(ctx, id, rows, start=call_start, end=answer_start + length, call_tick=call_start,
                         answer_tick=answer_start, match=round(mirrored / len(both), 3)))
    return out


# ------------------------------------------------------------------------------------------------
# jumps and chords
# ------------------------------------------------------------------------------------------------
@detector("jump", "jump_neutral", "hand", "quad", kind="chord")
def _chord(ctx, id):
    """A row with `size` panels at once, optionally of the listed shapes."""
    spec = ctx.spec(id)
    size = need(spec, "size", id)
    shapes = {token_set(s) for s in spec["shapes"]} if spec.get("shapes") else None
    out = []
    for i, row in enumerate(ctx.rows):
        cols = ctx.colsets[i] | row.held if spec.get("count_held") else ctx.colsets[i]
        if len(cols) != size or (shapes is not None and cols not in shapes):
            continue
        out.append(_inst(ctx, id, [i], panels=shape_name(cols), feet=ctx.feet_str([i]),
                         corner=size == 2 and cols not in _OPPOSITE_AXIS))
    return out


@detector("pendulum", kind="pendulum")
def _pendulum(ctx, id):
    """Neutral jump, one side, neutral jump, the other side: the weight swings through neutral."""
    spec = ctx.spec(id)
    neutral = {token_set(s) for s in need(spec, "neutral", id)}
    left = {token_set(s) for s in need(spec, "left", id)}
    right = {token_set(s) for s in need(spec, "right", id)}
    low = need(spec, "min_rows", id)
    slowest = _max_interval(spec, id)

    def side(i):
        return "L" if ctx.colsets[i] in left else "R" if ctx.colsets[i] in right else None

    out, i = [], 0
    while i < ctx.n:
        if ctx.colsets[i] not in neutral:
            i += 1
            continue
        j, last_side = i, None
        while j + 1 < ctx.n and ctx.ticks[j + 1] - ctx.ticks[j] <= slowest:
            if (j - i) % 2 == 0:                            # row j is neutral: the next must be a side
                s = side(j + 1)
                if s is None or s == last_side:
                    break
                last_side = s
            elif ctx.colsets[j + 1] not in neutral:
                break
            j += 1
        length = j - i + 1
        if length >= low:
            rows = list(range(i, j + 1))
            out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), feet=ctx.feet_str(rows), length=length))
            i = j
        else:
            i += 1
    return out


@detector("chordjack", kind="chord_repeat")
def _chord_repeat(ctx, id):
    """Consecutive chords that each repeat a panel of the one before."""
    spec = ctx.spec(id)
    size, shared = need(spec, "min_chord", id), need(spec, "min_shared", id)
    low = need(spec, "min_rows", id)
    slowest = _max_interval(spec, id)
    out, i = [], 0
    while i < ctx.n:
        if ctx.sizes[i] < size:
            i += 1
            continue
        j = i
        while (j + 1 < ctx.n and ctx.sizes[j + 1] >= size and len(ctx.colsets[j] & ctx.colsets[j + 1]) >= shared
               and ctx.ticks[j + 1] - ctx.ticks[j] <= slowest):
            j += 1
        if j - i + 1 >= low:
            rows = list(range(i, j + 1))
            out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), length=len(rows)))
        i = j + 1
    return out


# ------------------------------------------------------------------------------------------------
# holds, rolls, mines and the other note types
# ------------------------------------------------------------------------------------------------
@detector("hold", "hold_fake", "rail", "roll", "mine", "lift", "fake", kind="note_type")
def _note_type(ctx, id):
    """Notes of one type, within the entry's length range (`min_*` inclusive, `max_*` exclusive)."""
    spec = ctx.spec(id)
    wanted = need(spec, "type", id)
    low, high = spec.get("min_length_beats"), spec.get("max_length_beats")
    signals = set(spec.get("signal_events") or ())
    row_at = ctx.lazy("row_at", lambda: {t: i for i, t in enumerate(ctx.ticks)})
    out = []
    for note in ctx.chart.notes:
        if note.type != wanted:
            continue
        beats = note.length_ticks / TPB
        if (low is not None and beats < low) or (high is not None and beats >= high):
            continue
        i = row_at.get(note.tick) if note.is_step else None
        info = {"panels": COLUMNS[note.column], "snap": snap_of(note.tick), "length_beats": round(beats, 3)}
        if i is not None:
            info["feet"] = str(ctx.feet[i].get(note.column, "?"))
        if note.length_ticks:
            info["taps_under"] = bisect_left(ctx.ticks, note.end_tick) - bisect_right(ctx.ticks, note.tick)
        if signals:
            nxt = bisect_left(ctx.ticks, note.tick)
            info["signal"] = (nxt < ctx.n and note.column in ctx.rows[nxt].mines
                              and any(e.kind in signals for e in ctx.events_at.get(nxt, ())))
        out.append(Instance(id, note.tick, note.end_tick, [] if i is None else [i], [note.id], info))
    return out


@detector("rail_tricky", kind="rail_event")
def _rail_event(ctx, id):
    """A rail during which the free foot is forced across, or the held foot is asked to move."""
    if not ctx.pad:
        return []
    spec = ctx.spec(id)
    kinds = set(need(spec, "events", id))
    out = []
    for rail in detect(need(spec, "of", id), ctx):
        inside = range(bisect_right(ctx.ticks, rail.start_tick), bisect_left(ctx.ticks, rail.end_tick))
        forced = [e for i in inside for e in ctx.events_at.get(i, ()) if e.kind in kinds]
        if forced:
            rows = sorted(set(rail.rows) | {e.row for e in forced})
            out.append(Instance(id, rail.start_tick, rail.end_tick, rows, list(rail.notes),
                                {"panels": rail.info.get("panels"), "snap": rail.info.get("snap"),
                                 "events": sorted({e.kind for e in forced}), "forced_rows": sorted({e.row for e in forced})}))
    return out


@detector("attack", kind="none")
def _none(ctx, id):
    """Not visible in note data (forced modifiers live outside the chart's notes): always empty."""
    return []


# ------------------------------------------------------------------------------------------------
# rhythm and timing
# ------------------------------------------------------------------------------------------------
@detector("gimmick", kind="timing")
def _timing(ctx, id):
    """What the timing data shows: stops, delays, warps, and every change of BPM past the first."""
    spec = ctx.spec(id)
    timing = ctx.chart.timing or {}
    out = []
    for key in need(spec, "keys", id):
        for item in timing.get(key) or ():
            tick = int(round(float(item[0]) * TPB))
            out.append(Instance(id, tick, tick, [], [], {"kind": key.rstrip("s"), "value": float(item[1]),
                                                         "snap": snap_of(tick)}))
    bpms = [(float(b[0]), float(b[1])) for b in timing.get("bpms") or ()]
    if len({bpm for _, bpm in bpms}) > need(spec, "max_bpms", id):
        for (_, before), (beat, bpm) in zip(bpms, bpms[1:]):
            if bpm != before:
                tick = int(round(beat * TPB))
                out.append(Instance(id, tick, tick, [], [], {"kind": "bpm", "value": bpm, "from": before,
                                                             "snap": snap_of(tick)}))
    return out


@detector("swing", kind="snap_rows")
def _snap_rows(ctx, id):
    """Groups of rows on the entry's note values (12ths and 24ths: triplets and swing)."""
    spec = ctx.spec(id)
    snaps = set(need(spec, "snaps", id))
    reach = need(spec, "max_gap_beats", id) * TPB
    out, group = [], []
    for i in range(ctx.n):
        if snap_of(ctx.ticks[i]) not in snaps:
            continue
        if group and ctx.ticks[i] - ctx.ticks[group[-1]] > reach:
            out.append(_inst(ctx, id, group, snap=max(snap_of(ctx.ticks[r]) for r in group), length=len(group)))
            group = []
        group.append(i)
    if group:
        out.append(_inst(ctx, id, group, snap=max(snap_of(ctx.ticks[r]) for r in group), length=len(group)))
    return out


def _offbeat_rows(ctx, snaps) -> list:
    """Rows on an off-beat grid line whose next stronger line (one note value later) is empty."""
    taken = set(ctx.ticks)
    return [i for i in range(ctx.n)
            if snap_of(ctx.ticks[i]) in snaps and ctx.ticks[i] + TPM // snap_of(ctx.ticks[i]) not in taken]


@detector("syncopation", kind="offbeat")
def _offbeat(ctx, id):
    """Off-beat steps that are not resolved on the next stronger beat. With onsets in the song
    map, only those a sound lines up with (`need_onset`); from the chart alone, all of them."""
    spec = ctx.spec(id)
    rows = _offbeat_rows(ctx, set(need(spec, "snaps", id)))
    heard = bool(ctx.onsets)
    out = []
    for i in rows:
        on_sound = bool(ctx.support[i]) if heard else None
        if heard and spec.get("need_onset") and not on_sound:
            continue
        out.append(_inst(ctx, id, [i], panels=ctx.panels([i]), onset=on_sound))
    return out


@detector("simplify", kind="simplified")
def _simplified(ctx, id):
    """Windows where the music plays a finer, busier rhythm than the chart, and the chart's notes
    still sit on its sounds. Needs onsets."""
    if not ctx.onsets:
        return []
    spec = ctx.spec(id)
    size = int(need(spec, "window_beats", id) * TPB)
    onset_ticks = sorted({o[2] for o in ctx.onsets})
    out = []
    for w, rows in enumerate(_windows(ctx, size)):
        if len(rows) < need(spec, "min_notes", id):
            continue
        heard = onset_ticks[bisect_left(onset_ticks, w * size):bisect_left(onset_ticks, (w + 1) * size)]
        if len(heard) < need(spec, "min_onset_ratio", id) * len(rows):
            continue
        aligned = sum(1 for i in rows if ctx.support[i]) / len(rows)
        chart_snap = max(snap_of(ctx.ticks[i]) for i in rows)
        song_snap = max(snap_of(t) for t in heard)
        if aligned < need(spec, "min_aligned", id) or song_snap <= chart_snap:
            continue
        out.append(_inst(ctx, id, list(rows), start=w * size, end=(w + 1) * size, snap=chart_snap,
                         song_snap=song_snap, onsets=len(heard), aligned=round(aligned, 3)))
    return out


# ------------------------------------------------------------------------------------------------
# structure and form
# ------------------------------------------------------------------------------------------------
@detector("rest", kind="gap")
def _gap(ctx, id):
    """Stretches of at least `min_beats` from the end of one note to the start of the next. With
    silences in the song map, `musical` says whether the rest sits on one."""
    spec = ctx.spec(id)
    silences = [(int(s["start_tick"]), int(s["end_tick"])) for s in ctx.song("silences")]
    out = []
    for before, after, start, end in ctx.gaps(int(need(spec, "min_beats", id) * TPB)):
        share = sum(max(0, min(end, e) - max(start, s)) for s, e in silences) / (end - start) if silences else None
        out.append(Instance(id, start, end, [before, after], [],
                            {"beats": round((end - start) / TPB, 3), "snap": snap_of(start),
                             "silence_share": None if share is None else round(share, 3),
                             "musical": None if share is None else share >= need(spec, "min_silence_overlap", id)}))
    return out


@detector("waves", kind="density_waves")
def _density_waves(ctx, id):
    """A block of measures denser than both its neighbours (a peak) or sparser than both (a
    breather)."""
    spec = ctx.spec(id)
    per_measure = ctx.chart.ticks_per_measure
    size = int(need(spec, "block_measures", id)) * per_measure
    change = need(spec, "min_change", id)
    blocks = _windows(ctx, size)
    total = max(ctx.chart.n_ticks, ctx.ticks[-1] + 1) if ctx.n else 0
    density = []
    for w, rows in enumerate(blocks):
        measures = max(1, (min(total, (w + 1) * size) - w * size + per_measure - 1) // per_measure)
        density.append(len(rows) / measures)
    out = []
    for w in range(1, len(blocks) - 1):
        a, b, c = density[w - 1], density[w], density[w + 1]
        rise = (b - a) / max(a, b) if max(a, b) else 0.0
        fall = (b - c) / max(b, c) if max(b, c) else 0.0
        if rise >= change and fall >= change:
            shape = "peak"
        elif rise <= -change and fall <= -change:
            shape = "breather"
        else:
            continue
        out.append(Instance(id, (w - 1) * size, (w + 2) * size, list(blocks[w]),
                            [n.id for i in blocks[w] for n in ctx.rows[i].notes],
                            {"shape": shape, "rows_per_measure": [round(a, 2), round(b, 2), round(c, 2)]}))
    return out


def _section_pair(ctx, earlier, later, grid: int):
    """(rhythm similarity, note identity, rows of the earlier, rows of the later) for a section
    and the one it repeats, compared over the length they share."""
    length = min(earlier[2] - earlier[1], later[2] - later[1])
    rows_a = ctx.rows_in(earlier[1], earlier[1] + length)
    rows_b = ctx.rows_in(later[1], later[1] + length)
    rhythm_a = {(ctx.ticks[i] - earlier[1]) // grid for i in rows_a}
    rhythm_b = {(ctx.ticks[i] - later[1]) // grid for i in rows_b}
    notes_a = {(ctx.ticks[i] - earlier[1], c) for i in rows_a for c in ctx.rows[i].cols}
    notes_b = {(ctx.ticks[i] - later[1], c) for i in rows_b for c in ctx.rows[i].cols}
    return _jaccard(rhythm_a, rhythm_b), _jaccard(notes_a, notes_b), rows_a, rows_b


@detector("consistency", "variation", kind="section_pairs")
def _section_pairs(ctx, id):
    """Repeated sections (from the song map) charted with the same rhythm (`matching`), or not
    as a plain copy (`varied`)."""
    spec = ctx.spec(id)
    sections = ctx.song("sections")
    by_id = {s.get("id"): s for s in sections}
    mode = need(spec, "mode", id)
    least = need(ctx.bible.tolerance(need(spec, "tolerance", id)), "min_similarity", "tolerances." + spec["tolerance"])
    grid = TPM // need(spec, "grid_snap", id)
    out = []
    for s in sections:
        ref = by_id.get(s.get("repeats"))
        if ref is None:
            continue
        rhythm, identity, rows_a, rows_b = _section_pair(
            ctx, (ref.get("id"), int(ref["start_tick"]), int(ref["end_tick"])),
            (s.get("id"), int(s["start_tick"]), int(s["end_tick"])), grid)
        if min(len(rows_a), len(rows_b)) < need(spec, "min_rows", id):
            continue
        if mode == "matching" and rhythm < least:
            continue
        if mode == "varied" and identity >= need(spec, "max_identity", id):
            continue
        out.append(_inst(ctx, id, list(rows_b), start=int(s["start_tick"]), end=int(s["end_tick"]),
                         section=s.get("id"), repeats=ref.get("id"), rhythm_similarity=round(rhythm, 3),
                         identity=round(identity, 3)))
    return out


def _band_counts(ctx, rows) -> dict:
    counts: dict = {}
    for i in rows:
        for band in ctx.support[i]:
            counts[band] = counts.get(band, 0) + 1
    return counts


@detector("layer", kind="layer")
def _layer(ctx, id):
    """Per section, the band most of the notes line up with. Needs onsets."""
    if not ctx.onsets:
        return []
    spec = ctx.spec(id)
    out = []
    for sec_id, start, end, _ in ctx.sections():
        rows = ctx.rows_in(start, end)
        if len(rows) < need(spec, "min_rows", id):
            continue
        counts = _band_counts(ctx, rows)
        if not counts:
            continue
        band = min(counts, key=lambda b: (-counts[b], b))
        share = counts[band] / len(rows)
        if share >= need(spec, "min_share", id):
            out.append(_inst(ctx, id, list(rows), start=start, end=end, section=sec_id, band=band,
                             share=round(share, 3), shares={b: round(c / len(rows), 3) for b, c in sorted(counts.items())}))
    return out


@detector("accent", kind="accent_hits")
def _accent_hits(ctx, id):
    """Jumps and chords that sit on the song's accents (crashes, standout hits, phrase starts and
    ends). Needs accents or drums in the song map."""
    spec = ctx.spec(id)
    kinds = set(need(spec, "kinds", id))
    tol = need(ctx.bible.tolerance(need(spec, "tolerance", id)), "tol_ticks", "tolerances." + spec["tolerance"])
    marks = {}
    for a in ctx.song("accents"):
        if a.get("kind") in kinds:
            marks.setdefault(int(a["tick"]), a.get("kind"))
    for d in ctx.song("drums"):
        if d.get("kind") == "crash" and "crash" in kinds:
            marks.setdefault(int(d["tick"]), "crash")
    ticks = sorted(marks)
    out = []
    for i in range(ctx.n):
        if ctx.sizes[i] < need(spec, "min_chord", id) or not ticks:
            continue
        j = bisect_left(ticks, ctx.ticks[i] - tol)
        if j < len(ticks) and ticks[j] <= ctx.ticks[i] + tol:
            out.append(_inst(ctx, id, [i], panels=ctx.panels([i]), accent=marks[ticks[j]]))
    return out


@detector("pitch", kind="contour")
def _contour(ctx, id):
    """Runs of single steps whose panels move left or right with the melody's rise and fall
    (panels count L, D, U, R from left to right). Needs notes in the song map."""
    spec = ctx.spec(id)
    row_at = ctx.lazy("row_at", lambda: {t: i for i, t in enumerate(ctx.ticks)})
    heard = []
    for note in sorted(ctx.song("notes"), key=lambda m: (int(m["start_tick"]), float(m.get("pitch") or 0.0))):
        i = row_at.get(int(note["start_tick"]))
        if i is not None and ctx.sizes[i] == 1 and note.get("pitch") is not None and (not heard or heard[-1][0] != i):
            heard.append((i, float(note["pitch"])))
    out, chain = [], []

    def close():
        if len(chain) >= need(spec, "min_notes", id):
            rows = [i for i, _ in chain]
            out.append(_inst(ctx, id, rows, panels=ctx.panels(rows),
                             direction="up" if chain[-1][1] > chain[0][1] else "down"))

    for step in heard:
        if chain:
            pitch_move = (step[1] > chain[-1][1]) - (step[1] < chain[-1][1])
            col_a, col_b = ctx.rows[chain[-1][0]].cols[0], ctx.rows[step[0]].cols[0]
            panel_move = (col_b > col_a) - (col_b < col_a)
            first_move = (chain[-1][1] > chain[0][1]) - (chain[-1][1] < chain[0][1]) if len(chain) > 1 else pitch_move
            if not (pitch_move and pitch_move == panel_move and pitch_move == first_move
                    and step[0] == chain[-1][0] + 1):
                close()
                chain = [chain[-1]] if (pitch_move and pitch_move == panel_move and step[0] == chain[-1][0] + 1) else []
        chain.append(step)
    close()
    return out


# ------------------------------------------------------------------------------------------------
# anti-patterns
# ------------------------------------------------------------------------------------------------
@detector("anti_doublestep", kind="flow_faults")
def _flow_faults(ctx, id):
    """Unintended doublesteps (or, under facing-forward footing, a foot forced off its side) and
    crossovers that do not resolve."""
    if not ctx.pad:
        return []
    spec = ctx.spec(id)
    out, covered = [], set()
    for crossing in detect(need(spec, "of", id), ctx):
        if crossing.info.get("resolved", True):
            continue
        rows = list(crossing.rows)
        if crossing.info.get("exit_row") is not None:
            rows.append(crossing.info["exit_row"])
        covered.update(rows)
        out.append(_inst(ctx, id, rows, reason="unresolved_crossover", events=crossing.info.get("unresolved_by"),
                         panels=ctx.panels(rows), feet=ctx.feet_str(rows)))
    for e in ctx.events_of(need(spec, "events", id)):
        if e.row in covered:
            continue
        rows = _event_rows(ctx, e, "same_foot")
        out.append(_inst(ctx, id, rows, reason=e.kind, events=[e.kind], foot=e.foot,
                         panels=ctx.panels(rows), feet=ctx.feet_str(rows)))
    return out


@detector("anti_ambiguity", kind="ambiguity")
def _ambiguity(ctx, id):
    """Footing the player has to guess, and tech no mine or hold signals."""
    if not ctx.pad:
        return []
    spec = ctx.spec(id)
    by_hold = set(spec.get("signalled_by_hold") or ())
    reasons: dict = {}
    for i in getattr(ctx.analysis, "ambiguous", None) or ():
        reasons.setdefault(i, []).append("ambiguous_footing")
    for e in ctx.events_of(need(spec, "events", id)):
        if e.kind in by_hold and ctx.rows[e.row].held:
            continue
        reasons.setdefault(e.row, []).append("unmarked_" + e.kind)
    return [_inst(ctx, id, [i], reasons=reasons[i], panels=ctx.panels([i]), feet=ctx.feet_str([i]))
            for i in sorted(reasons)]


@detector("anti_overstep", kind="unsupported_rows")
def _unsupported_rows(ctx, id):
    """Rows no onset lines up with. Needs onsets."""
    if not ctx.onsets:
        return []
    return [_inst(ctx, id, [i], panels=ctx.panels([i])) for i in range(ctx.n) if not ctx.support[i]]


@detector("anti_fake_difficulty", kind="offbeat_unsupported")
def _offbeat_unsupported(ctx, id):
    """Off-beat rows no onset lines up with. Needs onsets."""
    if not ctx.onsets:
        return []
    finest = need(ctx.spec(id), "min_snap", id)
    return [_inst(ctx, id, [i], panels=ctx.panels([i])) for i in range(ctx.n)
            if snap_of(ctx.ticks[i]) >= finest and not ctx.support[i]]


@detector("anti_no_rest", kind="no_gap")
def _no_gap(ctx, id):
    """The chart is long enough to need a breather and never leaves one: one instance spanning it."""
    spec = ctx.spec(id)
    if ctx.n < 2 or ctx.ticks[-1] - ctx.ticks[0] < need(spec, "min_chart_beats", id) * TPB:
        return []
    rest = need(spec, "of", id)
    if detect(rest, ctx):
        return []
    longest = max(row.tick - reach for row, reach in zip(ctx.rows[1:], _reaches(ctx)))
    return [Instance(id, ctx.ticks[0], ctx.chart.last_tick, [0, ctx.n - 1], [],
                     {"beats": round((ctx.ticks[-1] - ctx.ticks[0]) / TPB, 2), "longest_gap_beats": round(longest / TPB, 3),
                      "needs_beats": need(ctx.spec(rest), "min_beats", rest)})]


def _reaches(ctx) -> list:
    """Per row but the last: the tick the chart's notes reach up to after that row."""
    out, reach = [], 0
    for row in ctx.rows[:-1]:
        reach = max(reach, max(n.end_tick for n in row.notes))
        out.append(reach)
    return out


@detector("anti_layer_hop", kind="layer_hop")
def _layer_hop(ctx, id):
    """Sections where the band the notes follow keeps changing from bar to bar. Needs onsets."""
    if not ctx.onsets:
        return []
    spec = ctx.spec(id)
    bar = ctx.chart.ticks_per_measure
    out = []
    for sec_id, start, end, _ in ctx.sections():
        followed = []
        for bar_start in range(start, end, bar):
            rows = ctx.rows_in(bar_start, min(end, bar_start + bar))
            counts = _band_counts(ctx, rows)
            if len(rows) < need(spec, "bar_min_rows", id) or not counts:
                continue
            top = max(counts.values())
            leaders = sorted(b for b, c in counts.items() if c == top)
            followed.append(followed[-1] if followed and followed[-1] in leaders else leaders[0])
        if len(followed) < need(spec, "min_bars", id):
            continue
        switches = sum(1 for a, b in zip(followed, followed[1:]) if a != b)
        share = switches / (len(followed) - 1)
        if share > need(spec, "max_switch_share", id):
            rows = list(ctx.rows_in(start, end))
            out.append(_inst(ctx, id, rows, start=start, end=end, section=sec_id, bands=followed,
                             switch_share=round(share, 3)))
    return out


@detector("anti_excess", kind="over_budget")
def _over_budget(ctx, id):
    """Patterns counted past their Bible budget for the context's profile: per 100 notes and per
    song over the whole chart, per section when the song map has sections."""
    spec = ctx.spec(id)
    n_notes = sum(ctx.sizes)
    sections = [s for s in ctx.sections() if s[0] is not None]
    out = []
    for pattern in need(spec, "ids", id):
        found = detect(pattern, ctx)
        budget = ctx.bible.budget(pattern, ctx.profile)
        whole = []
        if budget.get("per_100_notes") is not None and n_notes >= need(spec, "min_notes", id):
            whole.append(("per_100_notes", budget["per_100_notes"] * n_notes / 100.0))
        if budget.get("per_song") is not None:
            whole.append(("per_song", budget["per_song"]))
        for scope, allowed in whole:
            if len(found) > allowed and ctx.n:
                out.append(Instance(id, ctx.ticks[0], ctx.chart.last_tick, sorted({r for f in found for r in f.rows}),
                                    [n for f in found for n in f.notes],
                                    {"pattern": pattern, "scope": scope, "count": len(found), "allowed": round(allowed, 2)}))
        if budget.get("per_section") is not None:
            for sec_id, start, end, _ in sections:
                inside = [f for f in found if start <= f.start_tick < end]
                if len(inside) > budget["per_section"]:
                    out.append(Instance(id, start, end, sorted({r for f in inside for r in f.rows}),
                                        [n for f in inside for n in f.notes],
                                        {"pattern": pattern, "scope": "per_section", "section": sec_id,
                                         "count": len(inside), "allowed": budget["per_section"]}))
    return out


@detector("anti_gimmick", kind="unjustified_gimmick")
def _unjustified_gimmick(ctx, id):
    """Stops and tempo changes with nothing in the music near them: no silence, no section
    boundary, no accent. Needs the song map."""
    if ctx.songmap is None:
        return []
    spec = ctx.spec(id)
    tol = int(need(spec, "tol_beats", id) * TPB)
    silences = [(int(s["start_tick"]), int(s["end_tick"])) for s in ctx.song("silences")]
    marks = sorted([int(s["start_tick"]) for s in ctx.song("sections")]
                   + [int(a["tick"]) for a in ctx.song("accents")]
                   + [int(b[k]) for b in ctx.song("builds") for k in ("start_tick", "end_tick")])
    out = []
    for g in detect(need(spec, "of", id), ctx):
        tick = g.start_tick
        if any(s - tol <= tick <= e + tol for s, e in silences) or _near(marks, tick, tol):
            continue
        out.append(Instance(id, g.start_tick, g.end_tick, [], [], dict(g.info)))
    return out


@detector("anti_spike", kind="density_spike")
def _density_spike(ctx, id):
    """A short window far denser than every window around it. With energy in the song map, a
    window the music rises for as well is not a spike."""
    spec = ctx.spec(id)
    size = int(need(spec, "window_beats", id) * TPB)
    reach = int(need(spec, "neighbour_windows", id))
    windows = _windows(ctx, size)
    counts = [len(w) for w in windows]
    energy = ((ctx.songmap or {}).get("energy") or {}).get("per_beat") or []
    beats = size // TPB

    def level(w):
        values = energy[w * beats:(w + 1) * beats]
        return sum(values) / len(values) if values else None

    out = []
    for w, count in enumerate(counts):
        around = [v for v in range(max(0, w - reach), min(len(counts), w + reach + 1)) if v != w]
        if count < need(spec, "min_notes", id) or not around:
            continue
        busiest = max(counts[v] for v in around)
        if busiest < 1 or count < need(spec, "min_ratio", id) * busiest:
            continue
        here = level(w)
        there = [level(v) for v in around if level(v) is not None]
        rise = None if here is None or not there else here - sum(there) / len(there)
        if rise is not None and rise >= need(spec, "min_energy_rise", id):
            continue
        out.append(_inst(ctx, id, list(windows[w]), start=w * size, end=(w + 1) * size, rows_in_window=count,
                         busiest_neighbour=busiest, energy_rise=None if rise is None else round(rise, 3)))
    return out


@detector("anti_long_jack", kind="over_limit")
def _over_limit(ctx, id):
    """Instances of another pattern longer than its limit for the profile and slot."""
    spec = ctx.spec(id)
    pattern, key = need(spec, "of", id), need(spec, "limit", id)
    cap = ctx.bible.limit(pattern, key, ctx.profile, ctx.slot)
    if cap is None:
        return []
    return [Instance(id, f.start_tick, f.end_tick, list(f.rows), list(f.notes), dict(f.info, limit=cap))
            for f in detect(pattern, ctx) if len(f.rows) > cap]


@detector("anti_same_thrice", kind="motif_identity")
def _motif_identity(ctx, id):
    """A motif heard at least `min_occurrences` times and charted the same way every time. Needs
    motifs in the song map."""
    spec = ctx.spec(id)
    out = []
    for motif in ctx.song("motifs"):
        starts = sorted({int(t) for t in motif.get("occurrences") or ()})
        length = int(motif.get("bars") or 1) * ctx.chart.ticks_per_measure
        if len(starts) < need(spec, "min_occurrences", id):
            continue
        charted = [{(ctx.ticks[i] - s, c) for i in ctx.rows_in(s, s + length) for c in ctx.rows[i].cols} for s in starts]
        if min(len(c) for c in charted) < need(spec, "min_rows", id):
            continue
        if all(_jaccard(charted[0], other) >= need(spec, "min_identity", id) for other in charted[1:]):
            rows = sorted({i for s in starts for i in ctx.rows_in(s, s + length)})
            out.append(_inst(ctx, id, rows, start=starts[0], end=starts[-1] + length, motif=motif.get("id"),
                             occurrences=len(starts)))
    return out


@detector("anti_candle_stream", kind="candles_in_run")
def _candles_in_run(ctx, id):
    """A fast run with at least `min_candles` candles in it."""
    if not ctx.pad:
        return []
    spec = ctx.spec(id)
    intervals = {TPM / s for s in need(spec, "snaps", id)}
    out = []
    for first, last, gap in ctx.runs:
        if gap not in intervals or last - first + 1 < need(spec, "min_notes", id):
            continue
        candles = [i for i in range(first + 1, last + 1) if any(e.kind == "candle" for e in ctx.events_at.get(i, ()))]
        if len(candles) >= need(spec, "min_candles", id):
            out.append(_inst(ctx, id, list(range(first, last + 1)), snap=note_value(gap), candles=len(candles),
                             candle_rows=candles))
    return out


@detector("anti_jump_neighbours", kind="jump_neighbours")
def _jump_neighbours(ctx, id):
    """A single step within `max_gap_beats` right before or right after a jump."""
    reach = need(ctx.spec(id), "max_gap_beats", id) * TPB
    out = []
    for i in range(ctx.n):
        if ctx.sizes[i] < 2:
            continue
        before = i > 0 and ctx.sizes[i - 1] == 1 and ctx.ticks[i] - ctx.ticks[i - 1] <= reach
        after = i + 1 < ctx.n and ctx.sizes[i + 1] == 1 and ctx.ticks[i + 1] - ctx.ticks[i] <= reach
        if before or after:
            rows = ([i - 1] if before else []) + [i] + ([i + 1] if after else [])
            out.append(_inst(ctx, id, rows, panels=ctx.panels(rows), before=bool(before), after=bool(after)))
    return out


@detector("anti_dump", kind="dump")
def _dump(ctx, id):
    """Windows packed with notes most of which no onset lines up with. Needs onsets."""
    if not ctx.onsets:
        return []
    spec = ctx.spec(id)
    beats = need(spec, "window_beats", id)
    size = int(beats * TPB)
    out = []
    for w, rows in enumerate(_windows(ctx, size)):
        if len(rows) < need(spec, "min_notes_per_beat", id) * beats:
            continue
        backed = sum(1 for i in rows if ctx.support[i]) / len(rows)
        if backed < need(spec, "max_support", id):
            out.append(_inst(ctx, id, list(rows), start=w * size, end=(w + 1) * size,
                             rows_per_beat=round(len(rows) / beats, 2), support=round(backed, 3)))
    return out
