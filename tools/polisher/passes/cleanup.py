"""passes/cleanup.py — P00 flow repair, P01 rests, P02 layer, P18 difficulty, P19 final flow."""
from __future__ import annotations

from .. import gates as G
from ..model import LONG_TYPES, MINE, TAP, TPB, snap_of
from .base import Pass, Slot, is_tap_row, pick, row_at, rows_in


def repair_slots(run, row_index: int, reach: int, kind: str = "") -> list:
    """Soft-pinned slots for the plain steps within `reach` rows of a fault: the selector may give
    them new panels, and pays a little for each one it changes. When the fault sits on the head of
    a hold or a roll (a hold that starts on a panel of the jump just landed, say), that hold may
    take another panel too, whole: same start, same length.

    A jump jack (`kind`) is a step and a jump sharing a panel, in either order. Its jump may give
    that panel up too: each of the jump's two notes is offered, so the selector can move the step,
    or the one panel of the jump, whichever leaves the footing cleaner. A hold that starts on the
    step before the jump (and is over by the time the jump lands) may move whole as well."""
    rows = run.cm.rows
    slots = []
    jj = kind == "jump_jack"
    for j in range(max(0, row_index - reach), min(len(rows), row_index + reach + 1)):
        r = rows[j]
        if is_tap_row(r):
            n = r.notes[0]
            slots.append(Slot(r.tick, note_ids=(n.id,), keep=n.column))
        elif len(r.notes) == 1 and r.notes[0].type in LONG_TYPES and (j == row_index or (jj and j == row_index - 1)):
            n = r.notes[0]
            slots.append(Slot(r.tick, type=n.type, length_ticks=n.length_ticks, note_ids=(n.id,), keep=n.column))
        elif jj and abs(j - row_index) <= 1 and is_tap_row(r, 2) and not r.held:
            for n in r.notes:
                slots.append(Slot(r.tick, note_ids=(n.id,), keep=n.column))
    return slots


class _Repair(Pass):
    needs_analysis = True           # the rule below counts the whole chart's hard faults

    def accepts(self, run, ev) -> bool:
        """A repair that takes a hard fault out (the hard gate has seen that it adds none) is kept
        whatever the score says: the distance weight is there to stop edits nobody needs, and this
        one is needed. Anything else a repair does has to raise the score.

        Two counts say whether a fault went: the window's own reading, before and after, and the
        whole chart's. They can differ, because a window read alone may step a spot another way
        than the chart read whole does (a footswitch the whole chart is forced into can read as two
        jacks inside its window). Either count falling is enough, as long as the other does not rise."""
        local = len(ev.sol.faults_after) - len(ev.sol.faults_before) if ev.sol is not None else 0
        whole = ev.chart_faults[1] - ev.chart_faults[0] if ev.chart_faults else 0
        cue = getattr(ev, "cue", None)
        if cue is not None and cue["type"] == "fast_jack":
            # One panel twice in a hurry is a rule of the same standing (v0.3): the re-panelling is
            # kept when fewer quick repeats are left on the rows searched and no hard fault came of it.
            if not self.opt(run, "always_fix_fast_jacks", True) or ev.sol is None:
                return ev.delta > run.min_gain
            lim = float(cue["data"]["min_s"])
            fewer = G._jacks_under(ev.sol.events_after, lim) < G._jacks_under(ev.sol.events_before, lim)
            if fewer and local <= 0 and whole <= 0:
                ev.prop.data["rule"] = True
                return True
            return False
        if self.opt(run, "always_fix_hard_faults", True) and ev.sol is not None:
            if (local < 0 and whole <= 0) or (whole < 0 and local <= 0):
                ev.prop.data["rule"] = True
                return True
        return ev.delta > run.min_gain


class FlowRepair(_Repair):
    """Re-selects panels to remove footing faults the profile does not allow, and spots where the
    player has to guess the foot. Since v0.3 also one panel hit twice or more in a hurry (a
    `fast_jack` cue). Panels only."""
    id = "P00_flow_repair"

    def _fast_jack(self, run, cue: dict) -> list:
        """Every second step of the run gets another panel (the middle one of three, the second of
        two). A jack in a run of steps also decides which foot takes everything after it, so two
        wider tries follow: the same, with the steps around the run free to change panel as well
        (`fast_jack_reach`: rows before and after), a hold that starts among them moving whole."""
        rows = [r for r in (row_at(run, t) for t in cue["data"]["ticks"]) if r is not None]
        panel = cue["data"]["panel"]
        rows = [r for r in rows if len(r.notes) == 1 and r.cols == (panel,)]
        if len(rows) < 2:
            return []
        bid = pick(cue, "anti_long_jack")

        def slot(r, shut: bool):
            n = r.notes[0]
            long_ = n.type in LONG_TYPES
            return Slot(r.tick, type=n.type if long_ else TAP, length_ticks=n.length_ticks if long_ else 0,
                        note_ids=(n.id,), avoid=frozenset((panel,)) if shut else frozenset(),
                        keep=None if shut else n.column)

        what = "a jackhammer" if len(rows) >= 3 else "one panel twice in a hurry"
        out = [self.prop(cue, bid, slots=[slot(r, True) for r in rows[1::2]], margin=False,
                         note=f"{what}: every second step to another panel")]
        first, last = rows[0].index, rows[-1].index
        all_rows = run.cm.rows
        for before, after in self.opt(run, "fast_jack_reach", [[1, 3], [2, 6]]):
            wide = []
            for j in range(max(0, first - int(before)), min(len(all_rows), last + int(after) + 1)):
                r = all_rows[j]
                if first <= j <= last:
                    wide.append(slot(r, (j - first) % 2 == 1))
                elif len(r.notes) == 1 and not r.held and (r.notes[0].type == TAP or r.notes[0].type in LONG_TYPES):
                    wide.append(slot(r, False))
            if len(wide) > len(rows):
                out.append(self.prop(cue, bid, slots=wide, margin=False,
                                     note=f"{what}: every second step to another panel, and the steps around "
                                          f"it ({before} before, {after} after) free to follow"))
        return out

    def propose(self, run, cue: dict) -> list:
        if cue["type"] == "fast_jack":
            return self._fast_jack(run, cue)
        ri = run.chart.row_index_at(cue["start_tick"])
        if ri >= len(run.cm.rows):
            return []
        bid = pick(cue, "anti_ambiguity" if cue["data"].get("kind") == "ambiguous" else "anti_doublestep")
        out = []
        for reach in self.opt(run, "reach_rows", [1, 2, 3]):
            slots = repair_slots(run, ri, int(reach), cue["data"].get("kind") or "")
            if slots:
                out.append(self.prop(cue, bid, slots=slots, margin=False,
                                     note=f"re-select panels within {reach} rows of a {cue['data'].get('kind')}"))
        return out


class FinalFlow(_Repair):
    """The last flow check: repairs any fault still in the chart. The hard-constraint check that
    follows it is part of the loop and always runs."""
    id = "P19_final_flow"
    sweeps = True

    def sweep(self, run, k: int) -> list:
        reaches = self.opt(run, "reach_rows", [1, 2, 3])
        reach = int(reaches[min(k, len(reaches) - 1)])
        an = run.analysis
        spots = [(e.row, e.kind) for e in an.faults] + [(ri, "ambiguous") for ri in an.ambiguous]
        out, seen = [], set()
        for ri, kind in sorted(spots)[:int(self.opt(run, "max_props", 24))]:
            if ri in seen:
                continue
            seen.add(ri)
            slots = repair_slots(run, ri, reach, kind)
            if slots:
                out.append(self.prop(None, "anti_ambiguity" if kind == "ambiguous" else "anti_doublestep",
                                     slots=slots, margin=False,
                                     note=f"re-select panels within {reach} rows of a {kind}"))
        return out


class Rests(Pass):
    """Removes notes where the music rests, a false start (a few steps at the very beginning with
    seconds of nothing after them) and a stumble in the last measures (two or three quick notes
    on their own with no drum fill under them)."""
    id = "P01_rests"

    def accepts(self, run, ev) -> bool:
        if ev.cue is not None and ev.cue["type"] in ("intro_island", "outro_stumble"):
            return True             # a rule, like a slot rule: not traded against score; the gates still apply
        return ev.delta > run.min_gain

    def _outro(self, run, cue: dict) -> list:
        if not self.opt(run, "clear_outro_stumbles", True):
            cue["reason"] = "clearing outro stumbles is switched off"
            return []
        rows = [r for r in (row_at(run, t) for t in cue["data"]["ticks"]) if r is not None]
        if any(not is_tap_row(r, None) for r in rows):
            return []
        # the notes off the 8th grid go; with none of them on it, the first stays
        off = [r for r in rows if snap_of(r.tick) > 8]
        if len(off) == len(rows):
            off = off[1:]
        gone = [n.id for r in off for n in r.notes]
        if not gone:
            return []
        return [self.prop(cue, pick(cue, "rest"), removes=gone, data={"rule": True},
                          note=f"take a {len(rows)}-note stumble out of the last measures")]

    def propose(self, run, cue: dict) -> list:
        if cue["type"] == "outro_stumble":
            return self._outro(run, cue)
        if cue["type"] == "intro_island":
            if not self.opt(run, "clear_intro_islands", True):
                cue["reason"] = "clearing false starts is switched off"
                return []
            ticks = cue["data"]["ticks"]
            gone = [n.id for n in run.chart.notes_in(ticks[0], ticks[-1] + 1)]
            if not gone:
                return []
            return [self.prop(cue, pick(cue, "rest"), removes=gone, data={"rule": True},
                              note=f"take out a false start: {len(ticks)} row(s), then "
                                   f"{cue['data'].get('gap_s', 0):.1f} s of nothing")]
        a, b = cue["start_tick"], cue["end_tick"]
        edge = int(self.opt(run, "keep_edges_ticks", 0))
        rows = [r for r in rows_in(run, a + edge, b - edge)]
        if not rows:
            return []
        bid = pick(cue, "rest")
        if cue["type"] == "silence":
            every = [n.id for r in rows for n in r.notes]
            quiet = [n.id for r in rows if not run.cm.row_aligned(r.index) for n in r.notes]
            out = [self.prop(cue, bid, removes=every, note="clear the silence")]
            if quiet and len(quiet) < len(every):
                out.append(self.prop(cue, bid, removes=quiet, note="clear the steps with no sound behind them"))
            return out
        # a percussion dropout: the pulse stops, so the chart keeps only its skeleton
        keep = self.opt(run, "dropout_keep", "quarter")
        drop = []
        for r in rows:
            stays = (r.tick % TPB == 0) if keep == "quarter" else run.cm.row_aligned(r.index)
            if not stays and all(n.type == TAP for n in r.notes):
                drop.extend(n.id for n in r.notes)
        if not drop:
            # already on the skeleton: thin every other beat when it is still too dense
            beats = [r for r in rows if is_tap_row(r)]
            drop = [r.notes[0].id for r in beats if (r.tick // TPB) % 2 == 1]
        return [self.prop(cue, bid, removes=drop, note="thin the dropout")] if drop else []


class Layer(Pass):
    """Moves or removes steps that line up with no sound, in sections where the rest of the steps
    do follow the music. Since v0.3 also a stray note value (a `stray_snap` cue): a 12th or a 24th
    with no triplet figure around it, a 16th flam alone in a sparse passage."""
    id = "P02_layer"

    def accepts(self, run, ev) -> bool:
        if ev.cue is not None and ev.cue["type"] == "stray_snap":
            return True             # a rule (the proposal says so): not traded against score; the gates still apply
        return ev.delta > run.min_gain

    def _stray(self, run, cue: dict) -> list:
        """The step goes to the nearest quarter, 8th or 16th the song has a sound on (a quarter or
        an 8th for a flam), within `stray_reach_ticks`. With no such place, or when the gates have
        refused every one of them in an earlier round, it is taken out."""
        if not self.opt(run, "clean_stray_snaps", True):
            cue["reason"] = "cleaning up stray note values is switched off"
            return []
        row = row_at(run, cue["start_tick"])
        if row is None:
            return []
        # A stray step under another panel's hold is cleaned up like any other (22 of the 32 left in
        # the owner's pack were such steps): the gates refuse a move that would make a hop there.
        # a hold that starts on the stray step may move with it, whole; it is never taken out
        long_head = len(row.notes) == 1 and row.notes[0].type in LONG_TYPES
        if not long_head and not is_tap_row(row, None):
            cue["reason"] = "the stray step is part of a jump with a hold: left alone"
            return []
        flam = cue["data"].get("kind") == "flam"
        reach = int(self.opt(run, "stray_reach_ticks", 24))
        fine = min(8 if flam else 16, run.max_snap)
        step = 4 * TPB // 16
        grid = run.chart.grid
        t0 = row.tick
        first = run.base_first_tick
        spots = []
        for t in range(t0 - reach - (t0 - reach) % step, t0 + reach + 1, step):
            if t == t0 or abs(t - t0) > reach or t < first or snap_of(t) > fine or row_at(run, t) is not None:
                continue
            if run.song.has_onsets and not run.song.is_aligned(float(grid.time(t))):
                continue
            spots.append(t)
        spots.sort(key=lambda t: (abs(t - t0), -run.song.onset_strength(t), t))
        bid = pick(cue, "simplify", "layer")
        what = "a flam alone in a sparse passage" if flam else f"a stray {snap_of(t0)}th"
        out = []
        if len(row.notes) == 1 and (cue["status"] != "rejected" or long_head):
            n = row.notes[0]
            for t in spots[:int(self.opt(run, "stray_max_moves", 2))]:
                out.append(self.prop(cue, bid, data={"rule": True, "repair": True},
                                     slots=[Slot(t, type=n.type if long_head else TAP,
                                                 length_ticks=n.length_ticks if long_head else 0,
                                                 note_ids=(n.id,), keep=n.column)],
                                     note=f"{what}: onto the {snap_of(t)}th beside it, where the song has a sound"))
        if long_head:
            if not out:
                cue["reason"] = "a hold starts on the stray step and no place on the grid within reach has a sound"
            return out
        if not out:
            out.append(self.prop(cue, bid, removes=[n.id for n in row.notes], data={"rule": True, "repair": True},
                                 note=f"{what}: no sound on the grid within reach, so it goes"))
        return out

    def propose(self, run, cue: dict) -> list:
        if cue["type"] == "stray_snap":
            return self._stray(run, cue)
        row = row_at(run, cue["start_tick"])
        if row is None or not is_tap_row(row, None):
            return []
        if cue["data"].get("on_beat") and self.opt(run, "protect_on_beat", True):
            cue["reason"] = "on the beat: kept as pulse at this difficulty"
            return []
        sec = run.section_index(row.tick)
        mine = [ev for ev in run.kept if ev.prop.pass_id == self.id]
        gone = sum(ev.sol.n_removed for ev in mine if run.section_index(ev.sol.window[0]) == sec)
        cap = float(self.opt(run, "max_section_share", 0.15)) * max(1, len(run.cm.sec_rows[sec]) + gone)
        # ... and over the whole chart: where the detectors hear little of what the chart follows
        # (a sung lead with soft attacks), "no sound behind it" is a guess, and the pass stops early
        gone_all = sum(ev.sol.n_removed - ev.sol.n_added for ev in mine)
        cap_all = float(self.opt(run, "max_chart_share", 1.0)) * max(1, run.base_steps)
        bid = pick(cue, "layer", "anti_overstep")
        out = []
        reach = int(self.opt(run, "move_reach_ticks", 12))
        if len(row.notes) == 1 and reach:
            near = [t for t in run.song.onsets_between(row.tick - reach, row.tick + reach + 1)
                    if t != row.tick and self.snap_ok(run, t) and row_at(run, t) is None]
            near.sort(key=lambda t: (-run.song.onset_strength(t), abs(t - row.tick)))
            n = row.notes[0]
            for t in near[:1]:
                out.append(self.prop(cue, bid, slots=[Slot(t, note_ids=(n.id,), keep=n.column)],
                                     note="move the step onto the sound it missed"))
        if gone + 1 <= cap and gone_all + len(row.notes) <= cap_all:
            out.append(self.prop(cue, bid, removes=[n.id for n in row.notes], note="remove a step with no sound behind it"))
        elif not out:
            cue["reason"] = "the pass has taken out as much of this chart as it may"
        return out


class Difficulty(Pass):
    """Removes note values and shapes the difficulty does not allow. A rule is applied to every
    row that breaks it, so a figure is simplified the same way each time it comes round."""
    id = "P18_difficulty"
    sweeps = True

    def sweep(self, run, k: int) -> list:
        out = []
        limit = int(self.opt(run, "max_props", 24))
        shapes = run.jump_shapes
        hands_ok = run.rule("hand") != "deny"
        mines_ok = run.rule("mine") != "deny"
        for row in run.cm.rows:
            if len(out) >= limit:
                break
            if snap_of(row.tick) > run.max_snap:
                out.append(self.prop(None, "simplify", removes=[n.id for n in row.notes],
                                     note=f"a {snap_of(row.tick)}th note at {run.slot}"))
                continue
            if len(row.cols) == 2 and shapes is not None and row.cols not in shapes and is_tap_row(row, 2):
                out.append(self.prop(None, "simplify", note="a jump shape this difficulty does not use",
                                     slots=[Slot(row.tick, n=2, allow=tuple(sorted(shapes)),
                                                 note_ids=tuple(n.id for n in row.notes))]))
                continue
            if len(row.cols) >= 3 and not hands_ok and run.model.kind == "feet":
                extra = [n for n in row.notes if n.type == TAP][: len(row.cols) - 2]
                if extra:
                    out.append(self.prop(None, "simplify", removes=[n.id for n in extra],
                                         note="three panels at once on pad"))
        if not mines_ok and len(out) < limit:
            mines = [n.id for n in run.chart.notes if n.type == MINE]
            if mines:
                out.append(self.prop(None, "simplify", removes=mines[:64], note=f"mines at {run.slot}"))
        return out

    def accepts(self, run, ev) -> bool:
        return True                 # a slot rule is not traded against score; the gates still apply
