"""footmodel.py — the foot model, the hand model and the search both run on
(design: Chart analysis / Foot model, Hand model, Facing track; FR-20, FR-21).

The foot model reads a chart the way a player's body would: it assigns every step to a foot and
prices the movement. It is a dynamic-programming search over states

    (left-foot panel, right-foot panel, last foot used, left hold end, right hold end)

and returns the cheapest assignment, its cost and the priced events along it (doublestep,
crossover, candle, jack, footswitch ...). The same search chooses panels: a row may offer several
panel options, and the search picks one per row (that is the arrow selector's engine).

Holds and mines are modelled. A foot on a hold cannot move until the hold ends. A mine on the panel
a foot rests on pushes that foot off it, which is what marks a footswitch or an intentional
doublestep; parsers that skip this count such doublesteps as crossovers.

Two stumbles are read as what they are on a pad (v0.2.1, from play):
  * While one foot is pinned on a hold, the free foot takes every step. Slowly, that is a hold walk
    and cheap. Faster than `hold_walk_min_s` between two different panels it is a hop on one leg:
    a `doublestep`, priced and reported like any other.
  * Straight out of a jump, a tap on one of the jump's two panels is the same foot hitting twice
    with the body's weight still on it. Sooner than `jump_jack_min_s` it is a `jump_jack`.
  * The mirror of it (v0.3): a single step, and straight after it a jump that lands on that
    step's panel. One foot comes down twice with no time between, the second time with the whole
    body behind it. Sooner than `jump_jack_min_s` that is a `jump_jack` too.

Two footing models (Step Bible, "Two footing models"):
  alternating      feet alternate on every step; a repeated foot is expensive
  facing_forward   each foot keeps its side of the pad; a foot leaving its side is expensive

Every number comes from the profile's `footing` block (data/defaults.yaml, data/profiles/*.yaml).
The existing engine guard (beatforge.adapters.stepmania.footflow) prices a state of
(left, right, last) with no holds, mines, facing or pinned boundaries, so it is not reused here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .model import LONG_TYPES, PANEL_XY, Chart

LEFT, RIGHT, EITHER = 0, 1, 2
FOOT_NAME = ("L", "R")
PL, PD, PU, PR = 0, 1, 2, 3
_X = tuple(p[0] for p in PANEL_XY)
_Y = tuple(p[1] for p in PANEL_XY)
_DIST = tuple(tuple(math.hypot(_X[a] - _X[b], _Y[a] - _Y[b]) for b in range(4)) for a in range(4))
_ADJACENT = frozenset({(PL, PD), (PL, PU), (PD, PR), (PU, PR)})        # corner pairs one foot can bracket
INF = float("inf")
UNPLAYABLE_COST = 60.0                    # a row with no legal footing, in a lenient read


def facing_deg(l: int, r: int) -> float | None:
    """Which way the hips point with the left foot on `l` and the right on `r`: 0 is square to the
    screen, positive is turned to the left, 180 is back to the screen. None with both feet on one
    panel."""
    if l == r:
        return None
    return math.degrees(math.atan2(_Y[r] - _Y[l], _X[r] - _X[l]))


def _turn(a: float | None, b: float | None) -> float:
    if a is None or b is None:
        return 0.0
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


@dataclass(frozen=True)
class Option:
    """One way to fill a row: the panels pressed, and which of them start a hold or roll."""
    cols: tuple                               # ascending
    long_ends: tuple = ()                     # ((col, end_tick), ...) for panels starting a hold/roll
    extra: float = 0.0                        # soft-pin cost added by the selector
    tag: object = None


@dataclass
class DRow:
    """A row as the search sees it."""
    tick: int
    dt_s: float
    mines: frozenset
    options: tuple                            # of Option; a fixed row has exactly one
    ref: object = None                        # the chart Row or the selector's slot
    state_cost: object = None                 # optional f(state after the row) -> extra cost (soft pins)
    jack_extra: float = 0.0                   # added when this row repeats the panel just hit, as a jack
                                              # or an unmarked switch (the selector's steer)


@dataclass
class Event:
    row: int                                  # index into the rows that were searched
    tick: int
    kind: str
    foot: str                                 # 'L', 'R', or '' for both
    dt_s: float


@dataclass
class Path:
    cost: float
    states: list                              # state after each row
    choices: list                             # index of the option taken at each row
    feet: list                                # per row: ((col, 'L'|'R'), ...)
    events: list                              # of Event
    row_costs: list


# one panel twice running: with the same foot, or with the other and no mine to say so
REPEAT_KINDS = ("jack", "footswitch", "sideswitch")


def _speed(dt: float, free_s: float, full_s: float) -> float:
    """0 at `free_s` or slower, 1 at `full_s` or faster, linear between."""
    if dt >= free_s:
        return 0.0
    if dt <= full_s:
        return 1.0
    return (free_s - dt) / (free_s - full_s)


class _Search:
    """Viterbi over rows of options. Subclasses give `start_states` and `_step`."""

    max_states = 96

    def __init__(self):
        self._memo: dict = {}

    # -- to implement ------------------------------------------------------------------------ #
    def start_states(self) -> dict:
        raise NotImplementedError

    def _step(self, key):                     # -> [(delta_state, cost, events), ...]
        raise NotImplementedError

    def _expand(self, state, drow: DRow, option: Option) -> list:
        raise NotImplementedError

    # -- search ------------------------------------------------------------------------------ #
    def forward(self, drows, init: dict | None = None, keep_back: bool = True, lenient: bool = False):
        """alphas[i]: state after row i -> cheapest cost to get there. backs[i]: state ->
        (previous state, option index, row cost, events, feet).

        A row nobody could play (a tap under its own hold, say) ends the search, unless `lenient`:
        then the player lets go of everything and takes the row from rest, and if even that is
        impossible the row is passed over; either way it is priced and reported as `unplayable`.
        Reading a whole chart is lenient (any file must be readable); the selector's search is not
        (an edit that makes such a row has no solution)."""
        cur = dict(init) if init else self.start_states()
        alphas, backs = [], []
        for drow in drows:
            nxt: dict = {}
            back: dict = {}
            for state, cost in cur.items():
                for k, option in enumerate(drow.options):
                    for new_state, step_cost, events, feet in self._expand(state, drow, option):
                        step_cost += option.extra
                        if drow.state_cost is not None:
                            step_cost += drow.state_cost(new_state)
                        if drow.jack_extra and any(e[0] in REPEAT_KINDS for e in events):
                            step_cost += drow.jack_extra
                        total = cost + step_cost
                        if total < nxt.get(new_state, INF):
                            nxt[new_state] = total
                            if keep_back:
                                back[new_state] = (state, k, step_cost, events, feet)
            if not nxt and lenient and cur:
                came, base = min(cur.items(), key=lambda kv: (kv[1], kv[0]))
                flag = (("unplayable", ""),)
                for state in self.start_states():
                    for k, option in enumerate(drow.options):
                        for new_state, step_cost, events, feet in self._expand(state, drow, option):
                            step_cost += option.extra + UNPLAYABLE_COST
                            if base + step_cost < nxt.get(new_state, INF):
                                nxt[new_state] = base + step_cost
                                back[new_state] = (came, k, step_cost, tuple(events) + flag, feet)
                if not nxt:
                    nxt[came] = base + UNPLAYABLE_COST
                    back[came] = (came, 0, UNPLAYABLE_COST, flag, ())
            if len(nxt) > self.max_states:
                keep = sorted(nxt.items(), key=lambda kv: (kv[1], kv[0]))[:self.max_states]
                nxt = dict(keep)
                back = {s: back[s] for s in nxt} if keep_back else back
            alphas.append(nxt)
            backs.append(back)
            cur = nxt
            if not cur:
                break
        return alphas, backs

    def best(self, drows, init: dict | None = None, final=None) -> Path | None:
        """The cheapest path. `final(state) -> extra cost` prices the state it must hand back
        (INF to forbid one)."""
        if not drows:
            return Path(0.0, [], [], [], [], [])
        alphas, backs = self.forward(drows, init)
        if len(alphas) < len(drows) or not alphas[-1]:
            return None
        last = alphas[-1]
        ranked = sorted(((c + (final(s) if final else 0.0), s) for s, c in last.items()),
                        key=lambda cs: (cs[0], cs[1]))
        total, state = ranked[0]
        if total >= INF:
            return None
        states, choices, feet, events, row_costs = [], [], [], [], []
        for i in range(len(drows) - 1, -1, -1):
            prev, k, step_cost, evs, ft = backs[i][state]
            states.append(state)
            choices.append(k)
            feet.append(ft)
            row_costs.append(step_cost)
            for kind, foot in evs:
                events.append(Event(i, drows[i].tick, kind, foot, drows[i].dt_s))
            state = prev
        for seq in (states, choices, feet, row_costs):
            seq.reverse()
        events.sort(key=lambda e: (e.row, e.kind, e.foot))
        return Path(total, states, choices, feet, events, row_costs)


class FootModel(_Search):
    """Pad footing. `footing` is the profile's block: {"model": ..., "costs": {...}, ...}."""

    def __init__(self, footing: dict):
        super().__init__()
        self.cfg = footing
        self.model = footing.get("model", "alternating")
        if self.model not in ("alternating", "facing_forward"):
            raise ValueError(f"unknown footing model {self.model!r}")
        self.c = dict(footing["costs"])
        self.reset_s = float(footing.get("reset_after_s", 0.9))
        self.brackets = bool(footing.get("brackets", False))
        self.hard = frozenset(footing.get("hard_faults", ("doublestep", "held_foot_move", "jump_crossed")))
        self.kind = "feet"

    def start_states(self) -> dict:
        return {(PL, PR, EITHER, 0, 0): 0.0}

    # -- one row ----------------------------------------------------------------------------- #
    def _expand(self, state, drow: DRow, option: Option) -> list:
        l, r, last, le, re = state
        tick = drow.tick
        lheld = le > tick
        rheld = re > tick
        dtq = 150 if drow.dt_s >= 1.5 else int(drow.dt_s * 100.0 + 0.5)
        longs = frozenset(c for c, _ in option.long_ends) if option.long_ends else frozenset()
        key = (l, r, last, lheld, rheld, option.cols, dtq, drow.mines)
        steps = self._memo.get(key)
        if steps is None:
            steps = self._memo[key] = self._step(key)
        out = []
        for nl, nr, nlast, lcols, rcols, cost, events in steps:
            nle = le if lheld else 0
            nre = re if rheld else 0
            if longs:
                ends = dict(option.long_ends)
                for c in lcols:
                    if c in longs:
                        nle = max(nle, ends[c])
                for c in rcols:
                    if c in longs:
                        nre = max(nre, ends[c])
            feet = tuple((c, "L") for c in lcols) + tuple((c, "R") for c in rcols)
            out.append(((nl, nr, nlast, nle, nre), cost, events, feet))
        return out

    def _step(self, key) -> list:
        l, r, last, lheld, rheld, cols, dtq, mines = key
        dt = dtq / 100.0
        if dt >= self.reset_s:
            last = EITHER
        n = len(cols)
        if n == 1:
            return self._single(l, r, last, lheld, rheld, cols[0], dt, mines)
        if n == 2:
            return self._jump(l, r, last, lheld, rheld, cols, dt, mines)
        return self._hand(l, r, lheld, rheld, cols)

    def _single(self, l, r, last, lheld, rheld, p, dt, mines) -> list:
        c = self.c
        ff = self.model == "facing_forward"
        out = []
        crossed_before = _X[l] > _X[r]
        # `last` is EITHER after a jump, at the start and after a rest; only a jump leaves it so with
        # the next step this close behind
        after_jump = last == EITHER and dt < c.get("jump_jack_min_s", 0.0)
        for f in (LEFT, RIGHT):
            held, other_held = (lheld, rheld) if f == LEFT else (rheld, lheld)
            cur, oth = (l, r) if f == LEFT else (r, l)
            name = FOOT_NAME[f]
            if held:
                if lheld and rheld:
                    # both feet are on holds: this step needs a foot that cannot move
                    out.append((l, r, last, (p,) if f == LEFT else (), (p,) if f == RIGHT else (),
                                c["held_foot_move"], (("held_foot_move", name),)))
                continue
            if p == oth and other_held:
                continue                                    # the other foot's hold is on that panel
            cost = c["travel"] * _DIST[cur][p]
            events = []
            lifted = cur in mines                           # a mine pushed this foot off its panel
            other_lifted = oth in mines and not other_held
            if last == f:
                if p == cur:
                    scale = _speed(dt, c["jack_free_s"], c["jack_full_s"])
                    cost += c["jack"] * scale + (c["jack_after_mine"] if lifted else 0.0)
                    events.append(("jack", name))
                elif other_held:
                    # the free foot does all the stepping: a walk when slow, a hop on one leg when fast
                    if dt < c.get("hold_walk_min_s", 0.0):
                        cost += c["doublestep"]
                        events.append(("doublestep", name))
                    else:
                        cost += c["hold_walk"]
                elif ff:
                    cost += c["ff_repeat"] * _speed(dt, c["ff_repeat_free_s"], c["ff_repeat_full_s"])
                    events.append(("ff_repeat", name))
                elif lifted:
                    cost += c["doublestep_marked"]
                    events.append(("doublestep_marked", name))
                else:
                    cost += c["doublestep"]
                    events.append(("doublestep", name))
            elif p == oth:
                # landing on the panel the other foot rests on (also when both feet already share it:
                # trading feet on one panel is a switch every time, never free)
                kind = "footswitch" if p in (PD, PU) else "sideswitch"
                if last == EITHER:                          # the foot already there would take it
                    cost += c["switch_from_rest"] if p in (PD, PU) else c["switch_from_rest_side"]
                    if after_jump:
                        cost += c.get("jump_jack", 0.0)
                        events.append(("jump_jack", name))
                elif other_lifted:
                    cost += c[kind + "_marked"]
                    events.append((kind + "_marked", name))
                else:
                    cost += c[kind]
                    events.append((kind, name))
            elif last != EITHER and not ff:
                cost += c["alternate"]                      # clean alternation (zero or a small bonus)
            elif p == cur and after_jump:
                cost += c.get("jump_jack", 0.0)             # the same foot again, straight out of a jump
                events.append(("jump_jack", name))
            nl, nr = (p, r) if f == LEFT else (l, p)
            # a foot on the far side panel is crossed even when the other foot is under it
            crossed = _X[nl] > _X[nr] or (nl == nr and p == (PR if f == LEFT else PL))
            if crossed:
                if _X[nl] - _X[nr] >= 2:
                    cost += c["facing_away"]
                    events.append(("facing_away", name))
                elif crossed_before and cur != p and cur in (PD, PU) and p in (PD, PU):
                    cost += c["spin"]                       # the turn goes on through back-to-screen
                    events.append(("spin", name))
                elif not crossed_before:
                    cost += c["crossover"] + c["crossover_fast"] * _speed(dt, c["crossover_free_s"],
                                                                          c["crossover_full_s"])
                    events.append(("crossover", name))
                else:
                    cost += c["crossed_stay"]
            if cur != p and cur in (PD, PU) and p in (PD, PU):
                cost += c["candle"] * (1.0 + c["candle_fast"] * _speed(dt, c["candle_free_s"], c["candle_full_s"]))
                events.append(("candle", name))
            if ff and ((f == LEFT and p == PR) or (f == RIGHT and p == PL)):
                cost += c["side_leave"]
                events.append(("side_leave", name))
            out.append((nl, nr, f, (p,) if f == LEFT else (), (p,) if f == RIGHT else (), cost, tuple(events)))
        return out

    def _jump(self, l, r, last, lheld, rheld, cols, dt, mines) -> list:
        c = self.c
        a, b = cols
        out = []
        before = facing_deg(l, r)
        if lheld or rheld:
            if lheld and rheld:
                return [(l, r, EITHER, cols, (), c["held_foot_move"] * 2, (("held_foot_move", ""),))]
            f = RIGHT if lheld else LEFT
            name = FOOT_NAME[f]
            # one foot is on a hold: the free foot has to take both panels
            if self.brackets and (a, b) in _ADJACENT:
                cost = c["bracket"] + c["travel"] * _DIST[r if f == RIGHT else l][a]
                nl, nr = (l, a) if f == RIGHT else (a, r)
                return [(nl, nr, f, cols if f == LEFT else (), cols if f == RIGHT else (), cost,
                         (("bracket", name),))]
            nl, nr = (l, a) if f == RIGHT else (a, r)
            return [(nl, nr, f, cols if f == LEFT else (), cols if f == RIGHT else (),
                     c["held_foot_move"], (("held_foot_move", name),))]
        # a jump onto the panel a single step has just hit: `last` names the foot that took that
        # step, and it is still standing there
        into = last != EITHER and dt < c.get("jump_jack_min_s", 0.0) and (l if last == LEFT else r) in cols
        for pl, pr in ((a, b), (b, a)):
            cost = c["travel"] * (_DIST[l][pl] + _DIST[r][pr]) + c["jump"]
            events = []
            if into:
                cost += c.get("jump_jack", 0.0)
                events.append(("jump_jack", FOOT_NAME[last]))
            if _X[pl] > _X[pr]:
                cost += c["jump_crossed"]
                events.append(("jump_crossed", ""))
            turn = _turn(before, facing_deg(pl, pr))
            if turn >= 90.0:
                fast = _speed(dt, c["jump_flip_free_s"], c["jump_flip_full_s"])
                cost += c["jump_flip"] * fast
                if fast > 0.0:
                    events.append(("jump_flip", ""))
            out.append((pl, pr, EITHER, (pl,), (pr,), cost, tuple(events)))
        if self.brackets and (a, b) in _ADJACENT and last != EITHER:
            f = 1 - last                                    # the foot whose turn it is brackets
            name = FOOT_NAME[f]
            cur = l if f == LEFT else r
            cost = c["bracket"] + c["travel"] * min(_DIST[cur][a], _DIST[cur][b])
            nl, nr = (a, r) if f == LEFT else (l, a)
            events = (("bracket", name),)
            if into:                                        # the panel is hit twice whichever foot brackets
                cost += c.get("jump_jack", 0.0)
                events += (("jump_jack", FOOT_NAME[last]),)
            out.append((nl, nr, f, cols if f == LEFT else (), cols if f == RIGHT else (), cost, events))
        return out

    def _hand(self, l, r, lheld, rheld, cols) -> list:
        """Three or four panels at once: the feet take the outer two, a hand the rest."""
        by_x = sorted(cols, key=lambda p: (_X[p], _Y[p]))
        pl, pr = by_x[0], by_x[-1]
        cost = self.c["hand"] * (len(cols) - 2)
        if lheld or rheld:
            cost += self.c["held_foot_move"]
        mid = tuple(p for p in cols if p not in (pl, pr))
        return [(pl, pr, EITHER, (pl,) + mid, (pr,), cost, (("hand" if len(cols) == 3 else "quad", ""),))]


class HandModel(_Search):
    """Keyboard: columns 0 and 1 belong to the left hand, 2 and 3 to the right. No assignment is
    searched (a finger owns a column); the model prices jack speed, one-handed trills, chord size
    and chord density. State: (panels of the last row, panels of the row before) as bit masks."""

    def __init__(self, footing: dict):
        super().__init__()
        self.cfg = footing
        self.model = "hands"
        self.c = dict(footing["costs"])
        self.hard = frozenset(footing.get("hard_faults", ()))
        self.kind = "hands"

    def start_states(self) -> dict:
        return {(0, 0, 0, 0, 0): 0.0}

    def _expand(self, state, drow: DRow, option: Option) -> list:
        prev, prev2 = state[0], state[1]
        dtq = 150 if drow.dt_s >= 1.5 else int(drow.dt_s * 100.0 + 0.5)
        key = (prev, prev2, option.cols, dtq)
        res = self._memo.get(key)
        if res is None:
            res = self._memo[key] = self._step(key)
        new_state, cost, events = res
        return [(new_state, cost, events, tuple((c, str(c)) for c in option.cols))]

    def _step(self, key):
        prev, prev2, cols, dtq = key
        c = self.c
        dt = dtq / 100.0
        mask = 0
        for col in cols:
            mask |= 1 << col
        cost = 0.0
        events = []
        if mask & prev:
            scale = _speed(dt, c["jack_free_s"], c["jack_full_s"])
            cost += c["jack"] * scale * bin(mask & prev).count("1")
            if scale > 0.0:
                events.append(("chordjack" if len(cols) >= 2 and bin(prev).count("1") >= 2 else "jack", ""))
        for hand_mask, name in ((0b0011, "L"), (0b1100, "R")):
            now, before, before2 = mask & hand_mask, prev & hand_mask, prev2 & hand_mask
            if now and before and now != before and now == before2 and bin(now).count("1") == 1:
                scale = _speed(dt, c["trill_free_s"], c["trill_full_s"])
                cost += c["trill_one_hand"] * scale
                if scale > 0.0:
                    events.append(("trill_one_hand", name))
        if len(cols) >= 3:
            cost += c["chord3"] if len(cols) == 3 else c["chord4"]
            events.append(("hand" if len(cols) == 3 else "quad", ""))
        elif len(cols) == 2:
            cost += c["chord2"]
        if len(cols) >= 2 and bin(prev).count("1") >= 2:
            cost += c["chord_density"] * _speed(dt, c["chord_free_s"], c["chord_full_s"])
        return (mask, prev, 0, 0, 0), cost, tuple(events)


def make_model(footing: dict):
    """The search for a profile's footing: hands for the keyboard, feet otherwise."""
    return HandModel(footing) if footing.get("model") == "hands" else FootModel(footing)


# ------------------------------------------------------------------------------------------------
# reading a whole chart
# ------------------------------------------------------------------------------------------------
def drows_of(chart: Chart, start: int = 0, stop: int | None = None) -> list:
    """The chart's rows as fixed search rows."""
    out = []
    for row in chart.rows()[start:stop]:
        longs = tuple((n.column, n.end_tick) for n in row.notes if n.type in LONG_TYPES)
        out.append(DRow(row.tick, row.dt_s, row.mines, (Option(row.cols, longs),), row))
    return out


@dataclass
class FootAnalysis:
    """A chart read by the model: the footing, its cost and the priced events."""
    model: str
    cost: float
    drows: list
    path: Path
    alphas: list                              # per row: state -> cheapest cost (search prefix)
    events: list                              # of Event; `row` indexes chart.rows()
    faults: list                              # the events the profile treats as hard faults
    ambiguous: list = field(default_factory=list)      # row indexes where the footing is a guess
    facing: list = field(default_factory=list)         # per row: degrees or None (feet); [] for hands

    def counts(self) -> dict:
        out: dict = {}
        for e in self.events:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    def state_before(self, row_index: int) -> dict | None:
        """States (and their costs) the search can be in just before `row_index`; None before
        the first row (the search then starts from rest)."""
        return dict(self.alphas[row_index - 1]) if row_index > 0 else None


def analyze(chart: Chart, model, ambiguity: dict | None = None, assign: bool = True) -> FootAnalysis:
    """Read `chart` with `model` (a FootModel or HandModel). Writes `foot` on every step note when
    `assign` is set."""
    drows = drows_of(chart)
    if not drows:
        return FootAnalysis(model.model, 0.0, [], Path(0.0, [], [], [], [], []), [], [], [])
    alphas, backs = model.forward(drows, lenient=True)
    path = _trace(model, drows, alphas, backs)
    if assign:
        for drow, feet in zip(drows, path.feet):
            who = dict(feet)
            for n in drow.ref.notes:
                n.foot = who.get(n.column)
    facing = []
    if model.kind == "feet":
        prev = 0.0
        for state in path.states:
            deg = facing_deg(state[0], state[1])
            prev = prev if deg is None else deg
            facing.append(prev)
    out = FootAnalysis(model.model, path.cost, drows, path, alphas, path.events,
                       [e for e in path.events if e.kind in model.hard or e.kind == "unplayable"], facing=facing)
    if ambiguity and model.kind == "feet":
        out.ambiguous = ambiguous_rows(model, drows, path, ambiguity)
    return out


def _trace(model, drows, alphas, backs) -> Path:
    last = alphas[-1]
    total, state = min(((c, s) for s, c in last.items()), key=lambda cs: (cs[0], cs[1]))
    states, choices, feet, events, row_costs = [], [], [], [], []
    for i in range(len(drows) - 1, -1, -1):
        prev, k, step_cost, evs, ft = backs[i][state]
        states.append(state)
        choices.append(k)
        feet.append(ft)
        row_costs.append(step_cost)
        for kind, foot in evs:
            events.append(Event(i, drows[i].tick, kind, foot, drows[i].dt_s))
        state = prev
    for seq in (states, choices, feet, row_costs):
        seq.reverse()
    events.sort(key=lambda e: (e.row, e.kind, e.foot))
    return Path(total, states, choices, feet, events, row_costs)


def ambiguous_rows(model: FootModel, drows, path: Path, cfg: dict, start: int = 0,
                   stop: int | None = None) -> list:
    """Rows where the player has to guess the footing: the other foot costs about the same over
    the next few rows, the two readings do not come back together, and at least one of them runs
    into something that is not plain stepping (a crossover, a switch, a doublestep, a jack)."""
    look = int(cfg.get("lookahead_rows", 4))
    margin = float(cfg.get("margin", 1.5))
    risky = frozenset(cfg.get("risky", ("crossover", "doublestep", "doublestep_marked", "footswitch",
                                        "sideswitch", "spin", "facing_away", "side_leave")))
    out = []
    stop = len(drows) if stop is None else min(stop, len(drows))
    for i in range(max(start, 1), stop):
        drow = drows[i]
        if len(drow.options[0].cols) != 1:
            continue
        before = path.states[i - 1]
        took = path.feet[i][0][1]
        steps = model._expand(before, drow, drow.options[0])
        mine = [s for s in steps if s[3] and s[3][0][1] == took]
        other = [s for s in steps if s[3] and s[3][0][1] != took]
        if not mine or not other:
            continue
        if min(s[1] for s in other) - min(s[1] for s in mine) > margin + 1e-9:
            continue                                        # the foot is obvious on the spot
        tail = drows[i + 1:i + 1 + look]
        best_m = _lookahead(model, mine, tail)
        best_o = _lookahead(model, other, tail)
        if best_m is None or best_o is None:
            continue
        if abs(best_o[0] - best_m[0]) > margin + 1e-9:
            continue                                        # reading a few notes ahead settles it
        if best_m[1] == best_o[1]:
            continue                                        # the two readings join again
        kinds = set(best_m[2]) | set(best_o[2])
        if kinds & risky:
            out.append(i)
    return out


def _lookahead(model, steps, tail):
    """(cost, end state, event kinds) of the cheapest way on from `steps` through `tail`."""
    init = {}
    kinds_of = {}
    for new_state, cost, events, _ in steps:
        if cost < init.get(new_state, INF):
            init[new_state] = cost
            kinds_of[new_state] = tuple(k for k, _ in events)
    if not tail:
        cost, state = min(((c, s) for s, c in init.items()), key=lambda cs: (cs[0], cs[1]))
        return cost, (state[0], state[1], state[2]), kinds_of[state]
    alphas, backs = model.forward(tail, init)
    if len(alphas) < len(tail) or not alphas[-1]:
        return None
    cost, state = min(((c, s) for s, c in alphas[-1].items()), key=lambda cs: (cs[0], cs[1]))
    kinds = []
    end = state
    for i in range(len(tail) - 1, -1, -1):
        prev, _, _, evs, _ = backs[i][state]
        kinds.extend(k for k, _ in evs)
        state = prev
    kinds.extend(kinds_of.get(state, ()))
    return cost, (end[0], end[1], end[2]), tuple(kinds)
