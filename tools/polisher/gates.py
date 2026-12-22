"""gates.py — the seven gates and the hard constraints (design: Polish passes / Gates; Revision loop
/ Hard constraints; Arrow selection / Flow guard).

A gate can veto an edit before scoring. Each takes the run, the proposal, the selector's solution
and a context with the chart as it would be after the edit, and returns None (pass) or a short
reason. Thresholds are read from the config's `gates` block and the Bible; none live here.

    flow        a new hard fault in the window, a new guess-the-foot spot, or cost up past the threshold
    difficulty  a note value, jump shape or pattern the slot denies, or the meter past its ceiling
    budget      a pattern budget or the note-count limit would be exceeded
    confidence  the cue's confidence is under the floor
    density     the section would leave the density band for its energy and difficulty
    hazard      a named hazard of the Bible entry applies, or one every edit answers to (a step beside
                a jump, a false start, a quick jack)
    conflict    the window overlaps an edit already accepted this round for a stronger cue

Hard constraints are never traded against score and do not depend on a gate's state.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right

from .chartmap import estimate_meter, stray_snaps
from .cues import CHART_DERIVED, confidence_floor, stray_rule
from .footmodel import REPEAT_KINDS, ambiguous_rows
from .model import LONG_TYPES, MINE, STEP_TYPES, TPB, TPM, snap_of

PRE = ("confidence", "conflict", "flow")              # judged from the solution alone
#: repairs and slot rules are not rationed by the section edit budget, and do not use it up
REPAIRS = ("P00_flow_repair", "P18_difficulty", "P19_final_flow")
POST = ("difficulty", "budget", "density", "hazard")  # need the chart as it would be


def unrationed(prop) -> bool:
    """Repairs and rules are not counted against a section's edit budget: the repair passes, and
    any proposal a pass marks as a rule (`data["rule"]`, e.g. taking out a false start)."""
    return prop.pass_id in REPAIRS or bool(prop.data.get("rule"))


def _by_slot(value, slot: str, default=None):
    if isinstance(value, dict):
        return value.get(slot, value.get("challenge", default))
    return default if value is None else value


# ------------------------------------------------------------------------------------------------
# hard constraints
# ------------------------------------------------------------------------------------------------
def hard_pre(run, prop, sol) -> str | None:
    """Checked on the selector's solution."""
    new = _new_faults(sol)
    if new:
        return f"hard: new {new[0].kind}"
    return None


def hard_post(run, prop, sol, ctx) -> str | None:
    """Checked on the chart as it would be: nothing under a hold, one note per cell, the section
    edit budget."""
    chart = ctx["chart"]
    lo, hi = sol.window[0] - 4 * TPB, sol.window[1] + 4 * TPB
    cells = set()
    for n in chart.notes_in(lo, hi + 1):
        if (n.tick, n.column) in cells:
            return "hard: two notes on one row and panel"
        cells.add((n.tick, n.column))
    for n in chart.notes:
        if n.type in LONG_TYPES and n.end_tick >= lo and n.tick <= hi:
            for m in chart.notes_in(n.tick + 1, n.end_tick + 1):
                if m.column == n.column:
                    return "hard: a note on a panel a hold occupies"
    if not unrationed(prop):
        over = run.edit_budget_over(ctx["changed_ids"], ctx["added_ticks"])
        if over is not None:
            return f"hard: section {over} edit budget"
    return None


def _new_faults(sol) -> list:
    """Hard-fault events the edit adds: kinds that occur more often after than before."""
    before: dict = {}
    for e in sol.faults_before:
        before[e.kind] = before.get(e.kind, 0) + 1
    out = []
    for e in sol.faults_after:
        if before.get(e.kind, 0) > 0:
            before[e.kind] -= 1
        else:
            out.append(e)
    return out


# ------------------------------------------------------------------------------------------------
# the gates
# ------------------------------------------------------------------------------------------------
def gate_confidence(run, prop, sol, ctx) -> str | None:
    cue = ctx.get("cue")
    if cue is None or cue["type"] in CHART_DERIVED:
        return None
    floor = confidence_floor(run.cfg, cue)
    return None if cue["confidence"] >= floor else f"confidence {cue['confidence']:.2f} under {floor:.2f}"


def gate_conflict(run, prop, sol, ctx) -> str | None:
    cue = ctx.get("cue")
    mine = (cue["strength"] * cue["confidence"]) if cue else 0.0
    a, b = sol.window
    for (x, y, weight, cue_id) in run.round_windows:
        if x <= b and a <= y and weight > mine and (cue is None or cue_id != cue["id"]):
            return "window already edited this round for a stronger cue"
    return None


def gate_flow(run, prop, sol, ctx) -> str | None:
    g = run.cfg["gates"]["flow"]
    new = _new_faults(sol)
    if new:
        return f"new {new[0].kind}"
    allow = float(g.get("max_cost_rise", 6.0)) + float(g.get("cost_rise_per_note", 2.5)) * sol.n_added
    if sol.cost_delta > allow:
        return f"flow cost up {sol.cost_delta:.1f} (limit {allow:.1f})"
    amb = ctx.get("amb_delta")
    if amb is None:
        amb = ctx["amb_delta"] = ambiguity_delta(run, sol)
    if amb > int(g.get("allow_new_ambiguity", 0)):
        return "leaves a spot where the footing is a guess"
    return None


def ambiguity_delta(run, sol) -> int:
    """Guess-the-foot rows after the edit minus before, over the rows the selector searched."""
    if run.model.kind != "feet":
        return 0
    a, b = sol.span
    before = sum(1 for ri in run.analysis.ambiguous if a <= ri < b)
    after = len(ambiguous_rows(run.model, sol.drows, sol.path, run.amb))
    return after - before


def gate_difficulty(run, prop, sol, ctx) -> str | None:
    d = run.cfg["difficulty"]
    slot, profile, bible = run.slot, run.profile, run.bible
    # a repair names the fault it takes out (an anti-pattern, denied by definition)
    if prop.pass_id not in REPAIRS and not prop.data.get("repair") and prop.bible_id in bible.entries \
            and bible.rule(prop.bible_id, profile, slot) == "deny":
        return f"{prop.bible_id} is denied at {slot}"
    chart = ctx["chart"]
    max_snap = run.max_snap
    shapes = run.jump_shapes
    hands_ok = bible.rule("hand", profile, slot) != "deny" if "hand" in bible.entries else False
    mines_ok = bible.rule("mine", profile, slot) != "deny" if "mine" in bible.entries else True
    touched = ctx["touched_ticks"]
    for tick in sorted(touched):
        notes = [n for n in chart.notes_in(tick, tick + 1)]
        steps = [n for n in notes if n.type in STEP_TYPES]
        if not notes:
            continue
        if steps and snap_of(tick) > int(max_snap):
            return f"a {snap_of(tick)}th note at {slot}"
        if any(n.type == MINE for n in notes) and not mines_ok:
            return f"mines are denied at {slot}"
        if len(steps) == 2 and shapes is not None:
            pair = tuple(sorted(n.column for n in steps))
            if pair not in shapes:
                return f"a {'+'.join('LDUR'[c] for c in pair)} jump at {slot}"
        if len(steps) >= 3 and not hands_ok:
            return "three panels at once on pad"
    share = _by_slot(d.get("max_share"), slot, None)
    if share and sol.n_added:
        rows = ctx["cm"].rows
        for snap, cap in share.items():
            fine = sum(1 for r in rows if snap_of(r.tick) >= int(snap))
            base_fine = run.base_fine.get(int(snap), 0)
            if fine > max(base_fine, cap * len(rows)) and any(snap_of(t) >= int(snap) for t in ctx["added_ticks"]):
                return f"too many {snap}th notes for {slot}"
    if sol.n_added or prop.retypes or any(s.type in LONG_TYPES for s in prop.slots):
        est = estimate_meter(chart)
        if est > max(run.scorer.meter_ceiling, run.meter_now) + 1e-9:
            return "estimated meter past its ceiling"
    return None


def gate_budget(run, prop, sol, ctx) -> str | None:
    """Pattern budgets from the Bible (per section and per 100 notes) and the note-count limit."""
    lim = float(run.cfg["limits"].get("note_count_change", 0.15))
    n_now = ctx["cm"].n_steps
    n_base = max(1, run.base_steps)
    if n_now > max(run.cm.n_steps, n_base * (1 + lim)) or n_now < min(run.cm.n_steps, n_base * (1 - lim)):
        return f"note count would change by more than {int(lim * 100)}%"
    # jumps and holds are counted on the chart itself, whatever name the edit that adds one goes by
    # (a jump written as an accent, a neutral jump or a pendulum is still a jump)
    notes_now = max(1, sum(len(r.cols) for r in ctx["cm"].rows))
    for family, count, before in (("jump", _jump_rows, run.n_jump_rows), ("hold", _long_notes, run.n_long_notes)):
        if family not in run.bible.entries:
            continue
        cap = _by_slot((run.bible.budget(family, run.profile) or {}).get("per_100_notes"), run.slot)
        if cap is None:
            continue
        now = count(ctx["cm"])
        if now > before and now * 100.0 / notes_now > float(cap):
            return f"{family} budget of {cap:g} per 100 notes"
    bid = prop.bible_id
    if bid not in run.bible.entries:
        return None
    budget = run.bible.budget(bid, run.profile) or {}
    sec = ctx["section"]
    per_section = _by_slot(budget.get("per_section"), run.slot)
    if per_section is not None and run.pattern_count(bid, sec) + 1 > per_section:
        return f"{bid} budget of {per_section} per section"
    per_100 = _by_slot(budget.get("per_100_notes"), run.slot)
    if per_100 is not None and bid not in ("jump", "hold") \
            and (run.pattern_count(bid) + 1) * 100.0 / max(1, n_now) > per_100:
        return f"{bid} budget of {per_100} per 100 notes"
    return None


def _jump_rows(cm) -> int:
    return sum(1 for r in cm.rows if len(r.cols) >= 2)


def _long_notes(cm) -> int:
    return sum(1 for r in cm.rows for n in r.notes if n.type in LONG_TYPES)


def gate_density(run, prop, sol, ctx) -> str | None:
    if not (sol.n_added or sol.n_removed) or prop.data.get("rule"):
        return None
    cm2 = ctx["cm"]
    for si in ctx["sections"]:
        lo, hi = run.density_band[si]
        n = len(cm2.sec_rows[si])
        before = len(run.cm.sec_rows[si])
        if (n > hi and n > before) or (n < lo and n < before):
            return f"section {run.song.sections[si]['id']} would leave its density band"
    return None


def gate_hazard(run, prop, sol, ctx) -> str | None:
    """Named hazards of the Bible entry the edit writes, plus the ones every edit answers to."""
    g = run.cfg["gates"]["hazard"]
    names = set(run.bible.hazards(prop.bible_id) or ()) if prop.bible_id in run.bible.entries else set()
    names |= set(g.get("always", ()))
    chart, cm2 = ctx["chart"], ctx["cm"]
    fast_s = float(g.get("fast_s", 0.2))
    new_events = _added_events(sol)
    rows_after = {i: d for i, d in enumerate(sol.drows)}
    for name in sorted(names):
        if name == "no_step_next_to_jump":
            gap = int(_by_slot(g.get("jump_neighbour_ticks"), run.slot, 0) or 0)
            touched = ctx["touched_ticks"]
            if gap and touched:
                # judged by what the edit adds: a chart that already has a step beside a jump may
                # still be repaired there, but no edit may make one more such spot
                lo, hi = min(touched) - gap, max(touched) + gap
                if _crowded_jumps(cm2, lo, hi, gap) > _crowded_jumps(run.cm, lo, hi, gap):
                    return "a step right next to a jump"
        elif name == "anti_orphan_island":
            # judged against where the base chart began, so an edit cannot move the start to suit itself
            rule = run.bible.tolerance("intro_island") or {}
            was = {t for isl in run.cm.intro_islands(rule, before_tick=run.intro_anchor) for t in isl["ticks"]}
            had = run.cm.has_row
            for grp in cm2.intro_runs(rule, before_tick=run.intro_anchor):
                if grp["island"] and any(t not in was for t in grp["ticks"]):
                    return "leaves a few steps stranded before the chart begins"
                if any(t in was for t in grp["ticks"]) and any(not had(t) for t in grp["ticks"]):
                    return "adds to a few steps stranded before the chart begins"
        elif name == "no_lead_in":
            # the chart starts where its author started it: nothing is written, and nothing moved,
            # to before the base chart's first note
            first = run.base_first_tick
            if any(op["op"] in ("add", "move") and op.get("tick", first) < first for op in sol.ops):
                return "a note before the base chart's first note"
        elif name == "mine_spacing":
            gap = int(g.get("mine_min_ticks", 12))
            lo, hi = sol.window[0] - gap, sol.window[1] + gap + 1
            near = chart.notes_in(lo, hi)
            for m in near:
                if m.type != MINE:
                    continue
                for n in near:
                    if n.type in STEP_TYPES and n.column == m.column and 0 < abs(n.tick - m.tick) < gap:
                        return "a mine too close to a note on its panel"
                    if n.type in STEP_TYPES and n.column == m.column and n.tick == m.tick:
                        return "a mine on a note"
        elif name == "free_foot_taps_only":
            for e in new_events:
                if e.kind == "crossover" and _held_at(chart, e.tick):
                    return "a tap under a hold forces a crossover"
        elif name == "no_crossover_on_exit":
            for e in new_events:
                if e.kind == "crossover" and _hold_just_ended(chart, e.tick, cm2):
                    return "a crossover straight out of a hold"
        elif name == "no_flip_into_jump":
            if any(e.kind == "jump_flip" for e in new_events):
                return "a fast facing flip into a jump"
        elif name == "needs_signal":
            if any(e.kind in ("footswitch", "sideswitch", "bracket") for e in new_events):
                return "tech with no mine or hold to signal it"
        elif name == "no_candle_fast":
            if any(e.kind == "candle" and e.dt_s < fast_s for e in new_events):
                return "a candle at speed"
        elif name == "no_crossover_fast":
            if any(e.kind == "crossover" and e.dt_s < fast_s for e in new_events):
                return "a crossover at speed"
        elif name == "no_face_away":
            if any(e.kind in ("spin", "facing_away") for e in new_events) \
                    and run.bible.rule("spin", run.profile, run.slot) == "deny":
                return "turns the body away from the screen"
        elif name == "no_fatigue_jack":
            # One panel hit twice in a hurry (see _jacks_under). No edit may add one faster than
            # `jack_min_s`. Up to `jack_uncued_s` an edit may add one only where the music repeats
            # a hit (the repeats pass on a repeated-hit cue); a repair may leave one in place of a
            # hard fault. Judged by what the edit adds over the rows the selector searched.
            if run.model.kind == "feet":
                fast = float(g.get("jack_min_s", 0.28))
                uncued = float(g.get("jack_uncued_s", 0.45))
                n_fast = _jacks_under(sol.events_after, fast) - _jacks_under(sol.events_before, fast)
                if n_fast > 0:
                    return f"a jack faster than {fast:g} s"
                cue = ctx.get("cue")
                asked = (prop.pass_id == "P08_repeats" and cue is not None and cue["type"] == "repeat_hit") \
                    or prop.pass_id in REPAIRS
                if not asked and _jacks_under(sol.events_after, uncued) > _jacks_under(sol.events_before, uncued):
                    return "a quick jack nothing in the music asks for"
        elif name == "no_long_jack":
            cap = int(g.get("max_jack_notes", 3))
            run_len, prev = 1, None
            for d, feet in zip(sol.drows, sol.path.feet):
                cols = tuple(c for c, _ in feet)
                fast = d.dt_s < float(g.get("jack_s", 0.4))
                run_len = run_len + 1 if (prev == cols and len(cols) == 1 and fast) else 1
                prev = cols
                if run_len > cap:
                    return f"a jack longer than {cap} notes"
        elif name == "snap_consistency":
            for t in ctx["touched_ticks"]:
                beat = t - t % TPB
                snaps = {snap_of(x) for x in cm2.row_ticks if beat <= x < beat + TPB}
                if snaps & {12, 24} and snaps & {16, 32}:
                    return "straight and swung notes inside one beat"
            # v0.3: no edit may leave a note value stranded (a 12th or a 24th with no triplet figure
            # around it, a 16th flam alone in a sparse passage) where there was none. Judged by what
            # the edit adds around the rows it touched; the clean-up of such notes answers to it too.
            rule = stray_rule(run.cfg, run.bible)
            if rule:
                lo, hi = sol.window[0] - TPB, sol.window[1] + TPB
                new = _strays_in(cm2, run.song, rule, lo, hi) - _strays_in(run.cm, run.song, rule, lo, hi)
                if new:
                    kind = new[min(new)]
                    return ("a flam alone in a sparse passage" if kind == "flam"
                            else "a 12th or 24th with no triplet figure around it")
    del rows_after
    return None


class _Strays(dict):
    """tick -> kind, with set difference on the ticks."""
    def __sub__(self, other):
        return _Strays({t: k for t, k in self.items() if t not in other})


def _strays_in(cm, song, rule: dict, lo: int, hi: int) -> "_Strays":
    """The stray note values (chartmap.stray_snaps) among the rows from `lo` to `hi`, read with two
    measures of the chart on either side so that the edges see their neighbours."""
    a = bisect_left(cm.row_ticks, lo - 2 * TPM)
    b = bisect_right(cm.row_ticks, hi + 2 * TPM)
    return _Strays({s["tick"]: s["kind"] for s in stray_snaps(cm.rows[a:b], song, rule) if lo <= s["tick"] <= hi})


def _crowded_jumps(cm, lo: int, hi: int, gap: int) -> int:
    """Pairs of rows closer than `gap` ticks where one of the two is a jump, among the rows in
    [lo, hi]."""
    from bisect import bisect_left, bisect_right
    ticks, rows = cm.row_ticks, cm.rows
    a, b = bisect_left(ticks, lo), bisect_right(ticks, hi)
    n = 0
    for i in range(a, b):
        j = i + 1
        while j < b and ticks[j] - ticks[i] < gap:
            if len(rows[i].cols) >= 2 or len(rows[j].cols) >= 2:
                n += 1
            j += 1
    return n


def _jacks_under(events, limit_s: float) -> int:
    """One panel hit twice running, closer than `limit_s`. The foot model may give the second hit
    to the same foot (a jack) or, to keep the feet alternating, to the other one (a switch with no
    mine to mark it); on the pad both are the same quick double tap, so both count."""
    return sum(1 for e in events if e.kind in REPEAT_KINDS and e.dt_s < limit_s)


def _added_events(sol) -> list:
    """Priced events the edit adds (by kind, counted over the searched span)."""
    before: dict = {}
    for e in sol.events_before:
        before[e.kind] = before.get(e.kind, 0) + 1
    out = []
    for e in sol.events_after:
        if before.get(e.kind, 0) > 0:
            before[e.kind] -= 1
        else:
            out.append(e)
    return out


def _held_at(chart, tick: int) -> bool:
    return bool(chart.long_over(tick))


def _hold_just_ended(chart, tick: int, cm) -> bool:
    """Did a hold end between the previous row and this one (this row included)?"""
    i = cm.row_ticks.index(tick) if tick in cm.row_ticks else -1
    prev = cm.row_ticks[i - 1] if i > 0 else tick - TPB
    return any(n.type in LONG_TYPES and prev <= n.end_tick <= tick for n in chart.notes_in(prev - 16 * TPB, tick))


GATES = {"flow": gate_flow, "difficulty": gate_difficulty, "budget": gate_budget,
         "confidence": gate_confidence, "density": gate_density, "hazard": gate_hazard,
         "conflict": gate_conflict}
