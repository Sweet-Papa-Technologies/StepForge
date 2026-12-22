"""passes/notes.py — P05 holds, P06 rolls, P07 accents, P08 repeats, P16 mines: the passes that
decide what a note is."""
from __future__ import annotations

from ..model import HOLD, ROLL, TPB, TPM
from .base import Pass, Slot, is_tap_row, pick, row_at, rows_in

_ADJACENT = ((0, 1), (0, 2), (1, 3), (2, 3))


def _grid_tick(run, tick: int) -> int:
    """`tick` moved to the nearest position this difficulty's notes may sit on."""
    step = TPM // min(run.max_snap, 16) if run.max_snap in (4, 8, 16) else 1
    return int(round(tick / step)) * step


class _Sustained(Pass):
    kind = HOLD

    def _anchor(self, run, cue: dict):
        """(tick, row or None) where the long note starts: the step at the sustain's start, or the
        nearest position the difficulty allows."""
        start = cue["start_tick"]
        tol = int((run.bible.tolerance(cue["type"]) or {}).get("start_tol_ticks", TPB // 4))
        near = rows_in(run, start - tol, start + tol + 1)
        if near:
            row = min(near, key=lambda r: (abs(r.tick - start), r.tick))
            return row.tick, row
        t = _grid_tick(run, start)
        return (t, None) if abs(t - start) <= tol else (None, None)


class Holds(_Sustained):
    """Turns the step at a sustained tone's start into a hold, or adds one there."""
    id = "P05_holds"

    def propose(self, run, cue: dict) -> list:
        tick, row = self._anchor(run, cue)
        if tick is None:
            cue["reason"] = "the sustain starts off this difficulty's grid"
            return []
        if row is not None and (row.starts_long or not is_tap_row(row, None)):
            return []
        if row is None and not self.opt(run, "allow_add", True):
            return []
        step = int(self.opt(run, "length_step_ticks", 24))
        min_len = int(self.opt(run, "min_hold_ticks", 48))
        max_len = int(float(self.opt(run, "max_hold_beats", 12)) * TPB)
        gap = int(self.opt(run, "release_gap_ticks", 24))
        under_max = int(self.opt(run, "max_taps_under_hold", 4))
        full = min(cue["end_tick"] - tick, max_len)
        full -= full % step
        cover = float((run.bible.tolerance(cue["type"]) or {}).get("min_cover", 0.6))
        need = int(cover * (cue["end_tick"] - cue["start_tick"]))
        need += -need % step
        after = rows_in(run, tick + 1, tick + full + 1)
        lengths = [full]
        # While this foot holds, the other takes every step. Two of them in a hurry on different
        # panels is a hop on one leg, so one candidate ends the hold before the second of the pair.
        hop_s = float(run.model.c.get("hold_walk_min_s", 0.0)) if run.model.kind == "feet" else 0.0
        if hop_s:
            for x, y in zip(after, after[1:]):
                if y.time_s - x.time_s < hop_s and x.cols != y.cols:
                    lengths.append(y.tick - gap - tick)
                    break
        if len(after) > under_max:                 # stop before the tap that would be one too many
            lengths.append(after[under_max].tick - gap - tick)
        if after:
            lengths.append(after[0].tick - gap - tick)
        if need < full:
            lengths.append(need)
        out, seen = [], set()
        bid = pick(cue, "rail" if cue["data"].get("rail") else "hold", "hold")
        for length in lengths:
            length -= length % step
            if length < min_len or length in seen:
                continue
            seen.add(length)
            under = [r for r in rows_in(run, tick + 1, tick + length + 1)]
            removes = []
            if len(under) > under_max:
                loose = sorted((r for r in under if is_tap_row(r)),
                               key=lambda r: (r.tick % TPB == 0, run.song.onset_strength(r.tick), r.tick))
                drop = loose[:len(under) - under_max]
                if len(drop) < len(under) - under_max or len(drop) > 3:
                    continue
                removes = [r.notes[0].id for r in drop]
            if row is None:
                slots = [Slot(tick, type=self.kind, length_ticks=length)]
                out.append(self.prop(cue, bid, slots=slots, removes=removes,
                                     note=f"add a {length / TPB:g}-beat {self.kind} on the sustain"))
            elif len(row.notes) == 1:
                n = row.notes[0]
                slots = [Slot(tick, type=self.kind, length_ticks=length, note_ids=(n.id,), keep=n.column)]
                out.append(self.prop(cue, bid, slots=slots, removes=removes,
                                     note=f"hold the step for {length / TPB:g} beats"))
            else:
                for n in row.notes:
                    nxt = [m.tick for m in run.chart.notes_in(tick + 1, tick + length + 1) if m.column == n.column]
                    if not nxt:
                        out.append(self.prop(cue, bid, retypes=[(n.id, self.kind, length)], removes=removes,
                                             note=f"hold one panel of the jump for {length / TPB:g} beats"))
                        break
        return out


class Rolls(_Sustained):
    """Places a roll on a drum roll or tremolo; the steps the roll covers go."""
    id = "P06_rolls"
    kind = ROLL

    def propose(self, run, cue: dict) -> list:
        tick, row = self._anchor(run, cue)
        if tick is None or (row is not None and (row.starts_long or not is_tap_row(row))):
            return []
        gap = int(self.opt(run, "release_gap_ticks", 12))
        end = int(cue["data"].get("target") or cue["end_tick"])
        length = end - gap - tick
        length -= length % (TPB // 4)
        if length < int(self.opt(run, "min_roll_ticks", 48)):
            return []
        inside = rows_in(run, tick + 1, tick + length + 1)
        if any(not is_tap_row(r, None) for r in inside) or len(inside) > 8:
            return []
        removes = [n.id for r in inside for n in r.notes]
        ids = (row.notes[0].id,) if row is not None else ()
        keep = row.notes[0].column if row is not None else None
        return [self.prop(cue, pick(cue, "roll"), removes=removes,
                          slots=[Slot(tick, type=ROLL, length_ticks=length, note_ids=ids, keep=keep)],
                          note=f"a {length / TPB:g}-beat roll on the drum roll")]


class Accents(Pass):
    """Places a jump (a chord on keyboard) on a crash, a standout hit or a phrase end. Since v0.3
    it also takes jumps away: where the chart holds more of them than the profile's budget for the
    difficulty (a `jump_excess` cue), the weakest become single steps."""
    id = "P07_accents"

    def accepts(self, run, ev) -> bool:
        if ev.cue is not None and ev.cue["type"] == "jump_excess":
            return True             # a rule (the proposal says so): not traded against score; the gates still apply
        return ev.delta > run.min_gain

    def _demote(self, run, cue: dict) -> list:
        """One of the jump's two notes goes; the other may stay or take the panel just freed,
        whichever the selector finds keeps the feet alternating."""
        if not self.opt(run, "always_thin_excess_jumps", True):
            cue["reason"] = "thinning excess jumps is switched off"
            return []
        row = row_at(run, cue["start_tick"])
        if row is None or not is_tap_row(row, 2) or row.held:
            return []
        a, b = row.notes
        others = frozenset(range(4)) - {a.column, b.column}
        bid = pick(cue, "anti_excess")
        over = f"over the budget of {cue['data']['cap']:g} jumps per 100 notes"
        return [self.prop(cue, bid, removes=[b.id], slots=[Slot(row.tick, note_ids=(a.id,), avoid=others)],
                          margin=False, data={"rule": True, "repair": True},
                          note=f"a jump back to a single step ({over})")]

    def propose(self, run, cue: dict) -> list:
        if cue["type"] == "jump_excess":
            return self._demote(run, cue)
        t = cue["start_tick"]
        if not self.snap_ok(run, t):
            cue["reason"] = "the accent falls off this difficulty's grid"
            return []
        row = row_at(run, t)
        size = int(self.opt(run, "crash_chord_size" if cue["type"] == "crash" else "chord_size", 2))
        if row is not None and (len(row.cols) >= size or not is_tap_row(row, None)):
            return []
        removes = self._neighbours(run, t)
        if removes is None:
            cue["reason"] = "steps that stay sit right next to it"
            return []
        shapes = run.jump_shapes
        held = run.chart.long_over(t)
        if held and run.model.kind == "feet":
            if "bracket" not in (cue.get("candidates") or []) or row is not None:
                return []
            pairs = tuple(p for p in _ADJACENT if not any(h.column in p for h in held))
            return [self.prop(cue, "bracket", removes=removes, slots=[Slot(t, n=2, allow=pairs)],
                              note="a bracket for the free foot")] if pairs else []
        bid = pick(cue, "jump", "accent")
        if size >= 3:
            n_new = size - (len(row.cols) if row is not None else 0)
            slots = [Slot(t, n=1) for _ in range(n_new)] if row is not None else [Slot(t, n=size)]
            return [self.prop(cue, pick(cue, "hand", "jump"), removes=removes, slots=slots, note="a chord on the accent")]
        if row is None:
            return [self.prop(cue, bid, removes=removes, note="a jump on the accent",
                              slots=[Slot(t, n=2, allow=tuple(sorted(shapes)) if shapes is not None else None)])]
        note = row.notes[0]
        c0 = note.column
        if shapes is None:
            return [self.prop(cue, bid, removes=removes, slots=[Slot(t, n=1)], note="make the step a jump")]
        out = []
        with_c0 = [p for p in sorted(shapes) if c0 in p]
        for p in with_c0:                          # keep the step's own panel when a legal shape has it
            other = p[0] if p[1] == c0 else p[1]
            out.append(self.prop(cue, bid, removes=removes, slots=[Slot(t, col=other)], note="make the step a jump"))
        for p in sorted(shapes):
            if c0 not in p:
                out.append(self.prop(cue, bid, removes=removes, note="make the step a jump",
                                     slots=[Slot(t, col=p[0], note_ids=(note.id,)), Slot(t, col=p[1])]))
        return out

    def _neighbours(self, run, t: int):
        """Ids of off-beat steps to take out so the jump has clean air around it; [] when there is
        nothing to clear; None when a step that must stay is in the way."""
        gap = int((run.cfg["gates"]["hazard"].get("jump_neighbour_ticks") or {}).get(run.slot, 0)
                  if isinstance(run.cfg["gates"]["hazard"].get("jump_neighbour_ticks"), dict)
                  else run.cfg["gates"]["hazard"].get("jump_neighbour_ticks") or 0)
        if not gap or "no_step_next_to_jump" not in run.cfg["gates"]["hazard"].get("always", ()):
            return []
        near = [r for r in rows_in(run, t - gap + 1, t + gap) if r.tick != t]
        if not near:
            return []
        if not self.opt(run, "clear_neighbours", True) or len(near) > 2:
            return None
        if any(r.tick % TPB == 0 or not is_tap_row(r) for r in near):
            return None
        return [r.notes[0].id for r in near]


class Repeats(Pass):
    """Shapes repeated hits into jacks, two alternating sounds into a drill, and a pickup into a
    gallop."""
    id = "P08_repeats"

    def propose(self, run, cue: dict) -> list:
        ticks = list(cue["data"]["ticks"])
        if cue["type"] == "repeat_hit":
            ticks = ticks[-int(self.opt(run, "max_jack_notes", 3)):]
            if len(ticks) < 2:
                return []
            # one foot on one panel: hits closer together than this tire the leg and say nothing
            apart = float(self.opt(run, "min_jack_s", 0.0) or 0.0)
            if apart and run.model.kind == "feet" \
                    and min(run.chart.time(b) - run.chart.time(a) for a, b in zip(ticks, ticks[1:])) < apart:
                cue["reason"] = f"the hits are under {apart:g} s apart: too quick a jack for a pad"
                return []
        rows = [row_at(run, t) for t in ticks]
        missing = [t for t, r in zip(ticks, rows) if r is None]
        if missing and (not self.opt(run, "allow_add", True) or not all(self.snap_ok(run, t) for t in missing)):
            return []
        if any(r is not None and (not is_tap_row(r) or r.held) for r in rows):
            return []
        have = [r.cols[0] for r in rows if r is not None]

        def slots_for(cols) -> list:
            out = []
            for t, r, c in zip(ticks, rows, cols):
                if r is None:
                    out.append(Slot(t, col=c))
                elif r.cols[0] != c:
                    out.append(Slot(t, col=c, note_ids=(r.notes[0].id,)))
            return out

        out = []
        if cue["type"] == "repeat_hit":
            order = list(dict.fromkeys(have + [1, 2, 0, 3]))
            for c in order[:3]:
                s = slots_for([c] * len(ticks))
                if s:
                    out.append(self.prop(cue, pick(cue, "jack"), slots=s, note="the same panel for the same sound"))
        elif cue["type"] == "ostinato":
            pairs = []
            if len(have) >= 2 and have[0] != have[1]:
                pairs.append((have[0], have[1]))
            pairs += [(0, 3), (1, 2), (3, 0), (2, 1)]
            for a, b in list(dict.fromkeys(pairs))[:3]:
                s = slots_for([a if k % 2 == 0 else b for k in range(len(ticks))])
                if s:
                    out.append(self.prop(cue, pick(cue, "drill"), slots=s, note="two panels for two sounds"))
        else:                                       # pickup: a quick step leading into the beat
            first, second = rows
            if first is None:
                avoid = frozenset(second.cols) if second is not None else frozenset()
                s = [Slot(ticks[0], avoid=avoid)] + ([] if second is not None else [Slot(ticks[1])])
            elif second is None:
                s = [Slot(ticks[1], avoid=frozenset(first.cols))]
            else:
                s = [Slot(ticks[0], note_ids=(first.notes[0].id,), avoid=frozenset(second.cols))]
            out.append(self.prop(cue, pick(cue, "gallop"), slots=s, note="a pickup into the beat"))
        return out


class Mines(Pass):
    """Places a mine as punctuation after a cut-off or a staccato hit."""
    id = "P16_mines"

    def propose(self, run, cue: dict) -> list:
        row = row_at(run, cue["start_tick"])
        if row is None or not is_tap_row(row, None):
            return []
        t = cue["start_tick"] + int(self.opt(run, "offset_ticks", 24))
        gap = int(run.cfg["gates"]["hazard"].get("mine_min_ticks", 12))
        out = []
        for c in row.cols:
            near = [n for n in run.chart.notes_in(t - gap, t + gap + 1) if n.column == c]
            if not near and not run.chart.long_over(t, c):
                out.append(self.prop(cue, pick(cue, "mine"), mines=[(t, c)], note="a mine on the cut-off"))
        return out[:1]
