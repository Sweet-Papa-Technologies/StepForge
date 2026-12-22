"""selector.py — the arrow selector (design: Arrow selection and flow guard; FR-34, FR-39).

Passes decide when a note falls and what type it is. The selector decides which panel, with the
foot model as its cost function, so the base chart's flow stays intact around every edit.

A pass hands over a `Proposal`: notes to remove, type changes, mines, and `Slot`s — time slots the
selector must give panels to. Pins constrain a slot: `col`/`cols` and `avoid` are hard, `x_target`
(direction) and `facing` are soft and enter as cost terms. Template and same-as pins are expanded
by the pass into column pins, one proposal per legal variant; the selector prices each.

The search takes the foot state from the untouched notes before the window (every state the
footing could be in there, with its cost) and runs on through a tail of untouched rows after it, so
the panels it picks hand back a state the following notes can continue from. If that leaves a hard
fault it re-selects the panels of a few notes either side of the window (the margin), and if a
fault still remains the candidate is rejected with reason `flow` by the gate. It does the same when
the edit leaves a quick jack behind (taking the middle note out of X-Y-X leaves X-X): a neighbour
gets another panel when that clears it, and the hazard gate refuses the edit when it does not.

On a pad the search is also steered away from the jacks that gate refuses (`jack_steer`): on the
rows an edit touches and the first row after them, repeating the panel just hit that quickly
costs extra (as a jack, or with the other foot as an unmarked switch, so the steer does not turn
one into the other), and a clean way to play the edit is found when there is one. The steer is not
movement cost and comes back out of the cost the gates see.

Removals go through the same search (FR-39): taking a note out changes which foot steps next.
"""
from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

from .footmodel import PANEL_XY, REPEAT_KINDS, DRow, Option, facing_deg
from .model import LONG_TYPES, MINE, STEP_TYPES, TAP

_PAIRS = ((0, 3), (0, 1), (0, 2), (1, 3), (2, 3), (1, 2))            # LR LD LU DR UR DU
# passes that may leave a jack between `jack_min_s` and `jack_uncued_s` (gates.py, no_fatigue_jack)
_JACK_ASKED = ("P08_repeats", "P00_flow_repair", "P18_difficulty", "P19_final_flow")
_X = tuple(p[0] for p in PANEL_XY)


@dataclass
class Slot:
    """A time slot the selector fills. `note_ids` names existing notes the slot re-panels (and
    moves, when `tick` differs from theirs); an empty tuple means new notes."""
    tick: int
    n: int = 1
    type: str = TAP
    length_ticks: int = 0
    col: int | None = None                    # hard pin: this panel (n == 1)
    cols: tuple | None = None                 # hard pin: these panels (n >= 2)
    avoid: frozenset = frozenset()            # hard pin: not these panels
    allow: tuple | None = None                # jumps: the shapes that may be used, as sorted pairs
    x_target: float | None = None             # soft pin: where across the pad (-1 left .. 1 right)
    facing: float | None = None               # soft pin: hips in degrees after this slot
    keep: int | None = None                   # soft pin: the panel the note has now (changing it costs)
    note_ids: tuple = ()


@dataclass
class Proposal:
    pass_id: str
    cue_id: str | None
    bible_id: str
    removes: list = field(default_factory=list)      # note ids
    slots: list = field(default_factory=list)
    retypes: list = field(default_factory=list)      # (note_id, type, length_ticks)
    mines: list = field(default_factory=list)        # (tick, column)
    note: str = ""
    margin: bool = True                              # may the selector re-select around the window
    margin_notes: int | None = None                  # how many notes either side (None: the loop's setting)
    serves: tuple = ()                               # extra cue ids this edit also expresses
    data: dict = field(default_factory=dict)

    def touched_ids(self) -> set:
        ids = set(self.removes) | {r[0] for r in self.retypes}
        for s in self.slots:
            ids.update(s.note_ids)
        return ids


@dataclass
class Solution:
    ops: list
    window: tuple                              # (first tick, last tick) the edit touches
    span: tuple                                # (first row, one past the last row) searched, old rows
    cost_before: float
    cost_after: float
    faults_before: list
    faults_after: list
    events_before: list
    events_after: list
    reselected: list                           # ids of margin notes whose panel changed
    used_margin: int
    path: object = None
    drows: list = field(default_factory=list)
    n_added: int = 0
    n_removed: int = 0

    @property
    def cost_delta(self) -> float:
        return self.cost_after - self.cost_before


class Selector:
    def __init__(self, chart, analysis, model, cfg: dict, seed_key: str = ""):
        self.chart = chart
        self.analysis = analysis
        self.model = model
        loop = cfg.get("loop", {})
        sel = cfg.get("selector", {})
        self.margin = int(loop.get("window_margin_notes", 2))
        self.tail = int(loop.get("tail_rows", 6))
        self.jitter = float(sel.get("jitter", 0.15))
        self.reselect_cost = float(sel.get("reselect_cost", 0.6))
        self.direction_weight = float(sel.get("direction_weight", 1.2))
        self.facing_weight = float(sel.get("facing_weight", 1.5))
        self.variety_weight = float(sel.get("variety_weight", 0.3))
        hazard = cfg.get("gates", {}).get("hazard", {})
        on = model.kind == "feet" and hazard.get("state", "on") != "off" \
            and "no_fatigue_jack" in (hazard.get("always") or ())
        self.quick_jack_s = float(hazard.get("jack_uncued_s", 0.45)) if on else 0.0
        self.fast_jack_s = float(hazard.get("jack_min_s", 0.28)) if on else 0.0
        self.jack_steer = float(sel.get("jack_steer", 0.0)) if on else 0.0
        self.seed_key = seed_key
        self.recent: dict = {}                 # section key -> list of recently chosen panel tuples
        self._mine_ticks = None

    def rebind(self, chart, analysis) -> None:
        self.chart, self.analysis = chart, analysis
        self._mine_ticks = None

    # ---- small helpers ------------------------------------------------------------------- #
    def _noise(self, tick: int, cols: tuple) -> float:
        h = hashlib.sha256(f"{self.seed_key}|{tick}|{cols}".encode()).digest()
        return int.from_bytes(h[:4], "big") / 2 ** 32 * self.jitter

    def _recent_cost(self, key, cols: tuple) -> float:
        seen = self.recent.get(key)
        if not seen:
            return 0.0
        return self.variety_weight * min(3, seen[-6:].count(cols)) / 3.0

    def remember(self, key, cols_list) -> None:
        seen = self.recent.setdefault(key, [])
        seen.extend(cols_list)
        del seen[:-12]

    def _mines(self):
        if self._mine_ticks is None:
            mines = [n for n in self.chart.notes if n.type == MINE]
            self._mine_ticks = ([m.tick for m in mines], mines)
        return self._mine_ticks

    # ---- the search ---------------------------------------------------------------------- #
    def solve(self, prop: Proposal, variety_key=None) -> Solution | None:
        """Panels for the proposal's slots, or None when no legal assignment exists."""
        first = self._solve(prop, 0, variety_key)
        reach = self.margin if prop.margin_notes is None else int(prop.margin_notes)
        trouble = first is None or len(first.faults_after) > len(first.faults_before) or self._quick_jacks(first) > 0
        if trouble and prop.margin and reach:
            wider = self._solve(prop, reach, variety_key)
            if wider is not None and (first is None or self._rank(wider) < self._rank(first)):
                return wider
        return first

    def _quick_jacks(self, sol: Solution) -> int:
        """Quick jacks the edit adds over the rows searched (0 when the profile has no such rule)."""
        lim = self.quick_jack_s
        if not lim:
            return 0
        after = sum(1 for e in sol.events_after if e.kind in REPEAT_KINDS and e.dt_s < lim)
        return after - sum(1 for e in sol.events_before if e.kind in REPEAT_KINDS and e.dt_s < lim)

    def _rank(self, sol: Solution) -> tuple:
        """Fewer hard faults added first, then fewer quick jacks added."""
        return (len(sol.faults_after) - len(sol.faults_before), max(0, self._quick_jacks(sol)))

    def _solve(self, prop: Proposal, margin: int, variety_key) -> Solution | None:
        chart = self.chart
        rows = chart.rows()
        by_id = {n.id: n for n in chart.notes}
        removed = set(prop.removes)
        retyped = {nid: (typ, length) for nid, typ, length in prop.retypes}
        slotted = {nid for s in prop.slots for nid in s.note_ids}
        for nid in removed | set(retyped) | slotted:
            if nid not in by_id:
                return None
        # ---- the window: every tick the proposal touches -----------------------------------
        ticks = [s.tick for s in prop.slots] + [s.tick + s.length_ticks for s in prop.slots]
        ticks += [t for t, _ in prop.mines]
        for nid in removed | slotted:
            ticks += [by_id[nid].tick, by_id[nid].end_tick]
        for nid, (typ, length) in retyped.items():
            ticks += [by_id[nid].tick, by_id[nid].end_tick, by_id[nid].tick + length]
        if not ticks:
            return None
        w0, w1 = min(ticks), max(ticks)
        row_ticks = [r.tick for r in rows]
        i0 = bisect_left(row_ticks, w0)
        i1 = bisect_right(row_ticks, w1)                        # one past the last row in the window
        a = max(0, i0 - margin)
        b = min(len(rows), i1 + margin + self.tail)
        free_margin = set(range(a, i0)) | set(range(i1, min(len(rows), i1 + margin)))

        # ---- what each tick of the new span holds -------------------------------------------
        fixed: dict = {}                                        # tick -> [(col, type, end_tick)]
        free: dict = {}                                         # tick -> [Slot]
        keep_col: dict = {}                                     # id of a margin note -> its panel
        for ri in range(a, b):
            row = rows[ri]
            for n in row.notes:
                if n.id in removed or n.id in slotted:
                    continue
                if n.id in retyped:
                    typ, length = retyped[n.id]
                    if typ in STEP_TYPES:
                        fixed.setdefault(n.tick, []).append((n.column, typ, n.tick + length))
                    continue
                if (ri in free_margin and len(row.notes) == 1 and n.type == TAP and not row.held
                        and not chart.long_over(n.tick)):
                    free.setdefault(n.tick, []).append(Slot(n.tick, note_ids=(n.id,)))
                    keep_col[n.id] = n.column
                else:
                    fixed.setdefault(n.tick, []).append((n.column, n.type, n.end_tick))
        for s in prop.slots:
            free.setdefault(s.tick, []).append(s)
        new_ticks = sorted(set(fixed) | set(free))
        if not new_ticks and a >= b:
            return None

        # ---- holds and notes outside the span that block panels inside it --------------------
        longs = []                                              # (start, end, col) of every hold in force
        singles: dict = {}                                      # col -> sorted ticks of notes kept
        span_lo = min(w0, rows[a].tick) if a < len(rows) and a < b else w0
        span_hi = max(w1, rows[b - 1].tick) if b > a else w1
        for n in chart.notes:
            if n.id in removed or n.id in slotted or n.type == MINE:
                continue
            typ, end = n.type, n.end_tick
            if n.id in retyped:
                typ, end = retyped[n.id][0], n.tick + retyped[n.id][1]
            if typ in LONG_TYPES and end >= span_lo and n.tick <= max(span_hi, w1):
                longs.append((n.tick, end, n.column))
            singles.setdefault(n.column, []).append(n.tick)
        mine_ticks, mines = self._mines()
        mine_at = {(m.tick, m.column) for m in mines if m.id not in removed} | set(prop.mines)

        def blocked(tick: int, length: int = 0) -> set:
            out = {c for s, e, c in longs if s < tick <= e}
            out |= {c for (t, c) in mine_at if t == tick}
            if length:
                end = tick + length
                for c, ts in singles.items():
                    j = bisect_right(ts, tick)
                    if j < len(ts) and ts[j] <= end:
                        out.add(c)
                out |= {c for s, e, c in longs if tick < s <= end}
                out |= {c for (t, c) in mine_at if tick < t <= end}
            return out

        # ---- rows for the search -------------------------------------------------------------
        times = chart.grid.times(new_ticks) if new_ticks else []
        prev_tick = rows[a - 1].tick if a > 0 else None
        prev_time = rows[a - 1].time_s if a > 0 else None
        extra_mines = sorted(prop.mines)
        drows = []
        slot_of_row = []
        past = 0                                                # rows after the window so far
        asked = prop.pass_id in _JACK_ASKED
        for tick, time_s in zip(new_ticks, times):
            fx = fixed.get(tick, [])
            fr = free.get(tick, [])
            base_cols = tuple(c for c, _, _ in fx)
            base_long = tuple((c, e) for c, typ, e in fx if typ in LONG_TYPES)
            options = self._options(tick, base_cols, base_long, fr, blocked, keep_col, variety_key)
            if not options:
                return None
            lo = 0 if prev_tick is None else bisect_right(mine_ticks, prev_tick)
            hi = bisect_right(mine_ticks, tick)
            mset = {m.column for m in mines[lo:hi] if m.id not in removed}
            mset |= {c for t, c in extra_mines if (prev_tick is None or t > prev_tick) and t <= tick}
            dt = float("inf") if prev_time is None else float(time_s - prev_time)
            state_cost = None
            targets = [s.facing for s in fr if s.facing is not None]
            if targets and self.model.kind == "feet":
                state_cost = self._facing_cost(targets[0])
            steer = 0.0
            if tick > w1:
                past += 1
            if self.jack_steer and tick >= w0 and past <= 1 \
                    and (dt < self.fast_jack_s or (dt < self.quick_jack_s and not asked)):
                steer = self.jack_steer
            drows.append(DRow(tick, dt, frozenset(mset), tuple(options), fr, state_cost, steer))
            slot_of_row.append(fr)
            prev_tick, prev_time = tick, float(time_s)

        init = self.analysis.state_before(a) if a > 0 else None
        new_path = self.model.best(drows, init)
        if new_path is None:
            return None
        from .footmodel import drows_of
        old_path = self.model.best(drows_of(chart, a, b), init)
        if old_path is None:
            return None

        # ---- operations -----------------------------------------------------------------------
        ops = [{"op": "remove", "note_id": nid} for nid in sorted(removed)]
        ops += [{"op": "retype", "note_id": nid, "type": typ, "length_ticks": length}
                for nid, (typ, length) in sorted(retyped.items())]
        reselected = []
        n_added = 0
        chosen = []
        for drow, k in zip(drows, new_path.choices):
            opt = drow.options[k]
            for slot, cols in opt.tag or ():
                chosen.append(cols)
                if slot.note_ids:
                    for nid, col in zip(slot.note_ids, cols):
                        note = by_id[nid]
                        if note.tick != slot.tick:
                            ops.append({"op": "move", "note_id": nid, "tick": slot.tick, "column": col})
                        elif note.column != col:
                            ops.append({"op": "set_column", "note_id": nid, "column": col})
                            if nid in keep_col:
                                reselected.append(nid)
                        if slot.type != note.type or (slot.type in LONG_TYPES and slot.length_ticks != note.length_ticks):
                            if nid not in keep_col:
                                ops.append({"op": "retype", "note_id": nid, "type": slot.type,
                                            "length_ticks": slot.length_ticks})
                else:
                    for col in cols:
                        ops.append({"op": "add", "tick": slot.tick, "column": col, "type": slot.type,
                                    "length_ticks": slot.length_ticks})
                        n_added += 1
        ops += [{"op": "add", "tick": t, "column": c, "type": MINE, "length_ticks": 0} for t, c in extra_mines]
        hard = self.model.hard
        # the flow cost of the new rows alone: the soft pins and the tie-break noise that steered
        # the choice are not movement cost, so they come back out
        soft = sum(d.options[k].extra for d, k in zip(drows, new_path.choices))
        soft += sum(d.state_cost(st) for d, st in zip(drows, new_path.states) if d.state_cost is not None)
        soft += sum(drows[i].jack_extra for i in {e.row for e in new_path.events if e.kind in REPEAT_KINDS})
        return Solution(
            ops=ops, window=(w0, w1), span=(a, b), cost_before=old_path.cost, cost_after=new_path.cost - soft,
            faults_before=[e for e in old_path.events if e.kind in hard],
            faults_after=[e for e in new_path.events if e.kind in hard],
            events_before=old_path.events, events_after=new_path.events, reselected=reselected,
            used_margin=margin, path=new_path, drows=drows, n_added=n_added, n_removed=len(removed))

    def _facing_cost(self, target: float):
        w = self.facing_weight

        def cost(state) -> float:
            deg = facing_deg(state[0], state[1])
            if deg is None:
                return 0.0
            d = abs(deg - target) % 360.0
            return w * min(d, 360.0 - d) / 90.0
        return cost

    def _options(self, tick, base_cols, base_long, slots, blocked, keep_col, variety_key) -> list:
        """Every legal way to fill the free slots at `tick` on top of the fixed notes there."""
        partial = [(base_cols, base_long, 0.0, ())]
        for slot in slots:
            block = blocked(tick, slot.length_ticks if slot.type in LONG_TYPES else 0) | set(slot.avoid)
            if slot.n == 1:
                cands = [(c,) for c in range(4)] if slot.col is None else [(slot.col,)]
            elif slot.cols is not None:
                cands = [tuple(sorted(slot.cols))]
            elif slot.n == 2:
                cands = [p for p in _PAIRS if slot.allow is None or p in slot.allow]
                cands = [tuple(sorted(p)) for p in cands]
            else:
                cands = [tuple(c for c in range(4) if c != skip) for skip in range(4)] if slot.n == 3 else [(0, 1, 2, 3)]
            nxt = []
            for cols, long_ends, extra, tag in partial:
                for cand in cands:
                    if any(c in block or c in cols for c in cand):
                        continue
                    cost = extra
                    if slot.x_target is not None:
                        cost += self.direction_weight * abs(sum(_X[c] for c in cand) / len(cand) - slot.x_target) / 2.0
                    if slot.note_ids and slot.note_ids[0] in keep_col:
                        cost += 0.0 if cand[0] == keep_col[slot.note_ids[0]] else self.reselect_cost
                    elif slot.keep is not None:
                        cost += 0.0 if cand[0] == slot.keep else self.reselect_cost
                    elif slot.col is None and slot.cols is None:
                        cost += self._noise(tick, cand) + self._recent_cost(variety_key, cand)
                    le = long_ends
                    if slot.type in LONG_TYPES:
                        le = le + tuple((c, tick + slot.length_ticks) for c in cand)
                    nxt.append((tuple(sorted(cols + cand)), le, cost, tag + ((slot, cand),)))
            partial = nxt
            if not partial:
                return []
        out = [Option(cols, long_ends, extra, tag) for cols, long_ends, extra, tag in partial if cols]
        return out[:48]
