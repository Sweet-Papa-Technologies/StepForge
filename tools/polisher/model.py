"""model.py — the chart model (design: Data contracts / Chart model).

One difficulty of one song on the simfile's own tick grid: 48 ticks to the beat, 192 to a 4/4
measure, which holds every row StepMania can write. A chart is a list of notes; everything else
(rows, holds in force, mines since the last step) is derived and cached until the next edit.

Edits are the five operations of the design (`add`, `remove`, `move`, `retype`, `set_column`).
`Chart.apply` returns the operations that undo what it did, so the loop can try an edit and take it
back without copying the chart.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np

TPB = 48                       # ticks per beat
TPM = 192                      # ticks per 4-beat measure
COLUMNS = "LDUR"
N_COLS = 4
PANEL_XY = ((-1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (1.0, 0.0))     # L D U R

TAP, HOLD, ROLL, MINE, LIFT, FAKE = "tap", "hold", "roll", "mine", "lift", "fake"
NOTE_TYPES = (TAP, HOLD, ROLL, MINE, LIFT, FAKE)
STEP_TYPES = frozenset((TAP, HOLD, ROLL, LIFT))                  # a foot has to press these
LONG_TYPES = frozenset((HOLD, ROLL))
SLOTS = ("beginner", "easy", "medium", "hard", "challenge")
SNAPS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 192)                    # rows per measure, coarse to fine


def snap_of(tick: int) -> int:
    """The coarsest note value `tick` sits on: 4 for a quarter note, 16 for a 16th, ..."""
    pos = tick % TPM
    for s in SNAPS:
        if pos % (TPM // s) == 0:
            return s
    return 192


def slot_rank(slot: str) -> int:
    """0 for Beginner .. 4 for Challenge. An Edit chart is ruled like a Challenge chart."""
    return SLOTS.index(slot) if slot in SLOTS else len(SLOTS) - 1


@dataclass
class Note:
    id: int
    tick: int
    column: int
    type: str = TAP
    length_ticks: int = 0
    origin: str = "base"
    cue_id: str | None = None
    foot: str | None = None

    @property
    def end_tick(self) -> int:
        return self.tick + self.length_ticks

    @property
    def is_step(self) -> bool:
        return self.type in STEP_TYPES

    def key(self) -> tuple:
        """What the simfile stores about the note: where, which panel, what, how long."""
        return (self.tick, self.column, self.type, self.length_ticks)


@dataclass
class Row:
    """Every step at one tick, with what the feet have to know about the moment."""
    index: int
    tick: int
    time_s: float
    dt_s: float                              # seconds since the previous row (inf for the first)
    cols: tuple                              # panels to press, ascending
    notes: tuple                             # the step notes, in column order
    held: frozenset                          # panels under a hold that started earlier and is not over
    mines: frozenset                         # panels a mine hit after the previous row, up to this tick
    starts_long: frozenset                   # panels where this row starts a hold or a roll

    @property
    def is_jump(self) -> bool:
        return len(self.cols) >= 2


class Grid:
    """Ticks to seconds and back, from the simfile's own timing data (never re-estimated)."""

    def __init__(self, timing_map):
        self.map = timing_map

    def time(self, tick) -> float:
        return float(self.map.time_at(np.asarray(tick, np.float64) / TPB))

    def times(self, ticks) -> np.ndarray:
        return np.asarray(self.map.time_at(np.asarray(ticks, np.float64) / TPB), np.float64)

    def tick_at(self, time_s) -> float:
        """The (fractional) tick at `time_s`."""
        return float(np.asarray(self.map.beat_at(np.asarray(time_s, np.float64))) * TPB)

    def ticks_at(self, times_s) -> np.ndarray:
        return np.asarray(self.map.beat_at(np.asarray(times_s, np.float64)), np.float64) * TPB

    def snap(self, time_s: float, step_ticks: int = TPB // 4) -> tuple:
        """(tick, error in seconds) of the grid line nearest `time_s`; `step_ticks` 12 is a 16th."""
        tick = int(round(self.tick_at(time_s) / step_ticks)) * step_ticks
        return tick, self.time(tick) - float(time_s)

    def bpm_at(self, tick: int) -> float:
        return float(np.asarray(self.map.bpm_at(np.asarray(tick, np.float64) / TPB)))

    def beat_seconds(self, tick: int) -> float:
        return 60.0 / max(1e-6, self.bpm_at(tick))


@dataclass
class Chart:
    meta: dict = field(default_factory=dict)       # title, difficulty, meter, style, description
    timing: dict = field(default_factory=dict)     # offset, bpms, stops ... copied through untouched
    grid: Grid | None = None
    notes: list = field(default_factory=list)      # sorted by (tick, column)
    n_measures: int = 0                            # measures the simfile holds (kept on write)
    ticks_per_measure: int = TPM
    _next_id: int = 0
    _rows: list | None = field(default=None, repr=False, compare=False)
    _ticks: list | None = field(default=None, repr=False, compare=False)

    # ---- construction ---------------------------------------------------------------------- #
    @classmethod
    def from_rows(cls, rows, grid: Grid | None = None, slot: str = "hard", meter: int = 8,
                  title: str = "test") -> "Chart":
        """Test notation. `rows` is [(tick, spec), ...]; spec is a panel letter or several
        ('L', 'LR'), or a list of (letter, type, length_ticks). 'M' prefixes a mine: 'ML'."""
        chart = cls(meta={"title": title, "difficulty": slot, "meter": meter, "style": "dance-single"},
                    grid=grid or default_grid())
        for tick, spec in rows:
            if isinstance(spec, str):
                mine = spec.startswith("M")
                for ch in spec[1:] if mine else spec:
                    chart.add(tick, COLUMNS.index(ch), MINE if mine else TAP)
            else:
                for item in spec:
                    letter, typ, length = (list(item) + [TAP, 0])[:3] if not isinstance(item, str) else (item, TAP, 0)
                    chart.add(tick, COLUMNS.index(letter), typ, length)
        for n in chart.notes:
            n.origin = "base"
        return chart

    def copy(self) -> "Chart":
        out = Chart(meta=dict(self.meta), timing=self.timing, grid=self.grid,
                    notes=[Note(n.id, n.tick, n.column, n.type, n.length_ticks, n.origin, n.cue_id, n.foot)
                           for n in self.notes],
                    n_measures=self.n_measures, ticks_per_measure=self.ticks_per_measure)
        out._next_id = self._next_id
        return out

    # ---- lookups --------------------------------------------------------------------------- #
    def _dirty(self) -> None:
        self._rows = None
        self._ticks = None

    @property
    def slot(self) -> str:
        return str(self.meta.get("difficulty", "hard")).lower()

    @property
    def step_notes(self) -> list:
        return [n for n in self.notes if n.type in STEP_TYPES]

    def by_id(self, note_id: int) -> Note:
        for n in self.notes:
            if n.id == note_id:
                return n
        raise KeyError(note_id)

    def note_at(self, tick: int, column: int) -> Note | None:
        for n in self.notes_in(tick, tick + 1):
            if n.column == column:
                return n
        return None

    def notes_in(self, start_tick: int, end_tick: int) -> list:
        """Notes with start_tick <= tick < end_tick."""
        if self._ticks is None:
            self._ticks = [n.tick for n in self.notes]
        return self.notes[bisect_left(self._ticks, start_tick):bisect_left(self._ticks, end_tick)]

    def long_over(self, tick: int, column: int | None = None) -> list:
        """Holds and rolls that started before `tick` and end after it."""
        return [n for n in self.notes if n.type in LONG_TYPES and n.tick < tick < n.end_tick
                and (column is None or n.column == column)]

    def occupied(self, tick: int, column: int) -> bool:
        """True when a note sits on (tick, column) or a hold covers it (its last tick included)."""
        for n in self.notes:
            if n.column != column:
                continue
            if n.tick == tick or (n.type in LONG_TYPES and n.tick < tick <= n.end_tick):
                return True
        return False

    @property
    def last_tick(self) -> int:
        return max((n.end_tick for n in self.notes), default=0)

    @property
    def n_ticks(self) -> int:
        need = (self.last_tick // TPM + 1) * TPM if self.notes else 0
        return max(need, self.n_measures * TPM)

    def time(self, tick: int) -> float:
        return self.grid.time(tick)

    # ---- rows ------------------------------------------------------------------------------ #
    def rows(self) -> list:
        if self._rows is not None:
            return self._rows
        by_tick: dict = {}
        mines = []
        longs = []
        for n in self.notes:
            if n.type in STEP_TYPES:
                by_tick.setdefault(n.tick, []).append(n)
                if n.type in LONG_TYPES:
                    longs.append(n)
            elif n.type == MINE:
                mines.append(n)
        ticks = sorted(by_tick)
        times = self.grid.times(ticks) if ticks else np.zeros(0)
        mine_ticks = [m.tick for m in mines]
        rows = []
        prev_tick, prev_time = None, None
        for i, tick in enumerate(ticks):
            notes = tuple(sorted(by_tick[tick], key=lambda n: n.column))
            lo = 0 if prev_tick is None else bisect_right(mine_ticks, prev_tick)
            hi = bisect_right(mine_ticks, tick)
            rows.append(Row(
                index=i, tick=tick, time_s=float(times[i]),
                dt_s=float("inf") if prev_time is None else float(times[i] - prev_time),
                cols=tuple(n.column for n in notes), notes=notes,
                held=frozenset(n.column for n in longs if n.tick < tick < n.end_tick),
                mines=frozenset(m.column for m in mines[lo:hi]),
                starts_long=frozenset(n.column for n in notes if n.type in LONG_TYPES)))
            prev_tick, prev_time = tick, float(times[i])
        self._rows = rows
        return rows

    def row_index_at(self, tick: int) -> int:
        """Index of the first row at or after `tick` (len(rows) when there is none)."""
        return bisect_left([r.tick for r in self.rows()], tick)

    # ---- edits ----------------------------------------------------------------------------- #
    def _insert(self, note: Note) -> None:
        keys = [(n.tick, n.column) for n in self.notes]
        self.notes.insert(bisect_left(keys, (note.tick, note.column)), note)
        self._dirty()

    def add(self, tick: int, column: int, type: str = TAP, length_ticks: int = 0,
            origin: str = "base", cue_id: str | None = None, note_id: int | None = None) -> Note:
        if note_id is None:
            note_id = self._next_id
        self._next_id = max(self._next_id, note_id + 1)
        note = Note(note_id, int(tick), int(column), type, int(length_ticks), origin, cue_id)
        self._insert(note)
        return note

    def remove(self, note_id: int) -> Note:
        note = self.by_id(note_id)
        self.notes.remove(note)
        self._dirty()
        return note

    def apply(self, ops, origin: str = "edit", cue_id: str | None = None) -> list:
        """Apply edit operations in order. Returns the operations that undo them (apply those with
        `restore=True` semantics: they carry the old origin and cue)."""
        undo = []
        for op in ops:
            kind = op["op"]
            if kind == "add":
                note = self.add(op["tick"], op["column"], op.get("type", TAP), op.get("length_ticks", 0),
                                op.get("origin", origin), op.get("cue_id", cue_id), op.get("note_id"))
                op.setdefault("note_id", note.id)
                undo.append({"op": "remove", "note_id": note.id})
            elif kind == "remove":
                note = self.remove(op["note_id"])
                undo.append({"op": "add", "note_id": note.id, "tick": note.tick, "column": note.column,
                             "type": note.type, "length_ticks": note.length_ticks,
                             "origin": note.origin, "cue_id": note.cue_id})
            else:
                note = self.by_id(op["note_id"])
                before = {"op": "_restore", "note_id": note.id, "tick": note.tick, "column": note.column,
                          "type": note.type, "length_ticks": note.length_ticks,
                          "origin": note.origin, "cue_id": note.cue_id}
                if kind == "_restore":
                    note.tick, note.column, note.type = op["tick"], op["column"], op["type"]
                    note.length_ticks, note.origin, note.cue_id = op["length_ticks"], op["origin"], op["cue_id"]
                elif kind == "move":
                    note.tick = int(op["tick"])
                    if "column" in op:
                        note.column = int(op["column"])
                elif kind == "retype":
                    note.type = op["type"]
                    note.length_ticks = int(op.get("length_ticks", 0))
                elif kind == "set_column":
                    note.column = int(op["column"])
                else:
                    raise ValueError(f"unknown edit operation {kind!r}")
                if kind != "_restore":
                    note.origin = op.get("origin", origin)
                    note.cue_id = op.get("cue_id", cue_id)
                self.notes.sort(key=lambda n: (n.tick, n.column))
                self._dirty()
                undo.append(before)
        undo.reverse()
        return undo

    # ---- checks and dumps ------------------------------------------------------------------ #
    def collisions(self) -> list:
        """Notes that cannot coexist: two on one (tick, column), or a note under a hold on its
        own panel. Returns [(note_id, reason), ...]."""
        out = []
        last_long_end = [-1] * N_COLS
        seen: set = set()
        for n in self.notes:
            if (n.tick, n.column) in seen:
                out.append((n.id, "two notes on one row and panel"))
            seen.add((n.tick, n.column))
            if n.tick <= last_long_end[n.column]:
                out.append((n.id, "note on a panel a hold occupies"))
            if n.type in LONG_TYPES:
                last_long_end[n.column] = max(last_long_end[n.column], n.end_tick)
        return out

    def keys(self) -> list:
        return [n.key() for n in self.notes]

    def to_dict(self) -> dict:
        notes = []
        times = self.grid.times([n.tick for n in self.notes]) if self.notes else []
        for n, t in zip(self.notes, times):
            notes.append({"id": n.id, "tick": n.tick, "time_s": round(float(t), 4), "column": n.column,
                          "type": n.type, "snap": snap_of(n.tick), "length_ticks": n.length_ticks,
                          "foot": n.foot, "origin": n.origin, "cue_id": n.cue_id})
        return {"meta": dict(self.meta), "timing": self.timing,
                "ticks_per_measure": self.ticks_per_measure, "notes": notes}


def default_grid(bpm: float = 120.0, offset_s: float = 0.0) -> Grid:
    from beatforge.adapters.stepmania.timing import TimingMap
    return Grid(TimingMap.constant(bpm, offset_s))
