"""passes/rhythm.py — P03 density, P04 consistency, P09 feel, P10 fills, P11 streams: the passes
that decide where notes are."""
from __future__ import annotations

from ..model import SLOTS, TPB, TPM
from ..templates import expand
from ..config import by_slot
from .base import Pass, Slot, is_tap_row, pick, row_at, rows_in, writes_into_outro


class Density(Pass):
    """Thins bars that are busier than their section's energy calls for, adds steps on the strongest
    unused sounds in bars that are emptier, and clears the beat before a drop."""
    id = "P03_density"

    def propose(self, run, cue: dict) -> list:
        if cue["type"] == "drop":
            return self._drop(run, cue)
        a, b = cue["start_tick"], cue["end_tick"]
        lo, hi = cue["data"]["band"]
        rows = rows_in(run, a, b)
        n = len(rows)
        if n < lo:
            return self._thicken(run, cue, a, b, int(lo - n))
        if n > hi:
            return self._thin(run, cue, rows, int(n - hi))
        return []

    def _drop(self, run, cue: dict) -> list:
        t = cue["data"]["tick"]
        clear = int((run.bible.tolerance("drop") or {}).get("clear_ticks", TPB // 2))
        before = rows_in(run, t - clear, t)
        if any(not is_tap_row(r, None) for r in before):
            return []
        slots = [] if row_at(run, t) is not None or not self.snap_ok(run, t) else [Slot(t)]
        if not before and not slots:
            return []
        return [self.prop(cue, pick(cue, "rest"), removes=[n.id for r in before for n in r.notes], slots=slots,
                          note="clear the beat before the drop")]

    def _thicken(self, run, cue: dict, a: int, b: int, need: int) -> list:
        song = run.song
        top = max(range(len(song.sections)), key=lambda i: (float(song.sections[i].get("energy", 0) or 0), -i))
        top_start = song.sections[top]["start_tick"]
        if top_start - int(self.opt(run, "recovery_bars", 2)) * TPM <= a < top_start:
            cue["reason"] = "recovery stretch before the hardest section"
            return []
        floor = float(self.opt(run, "min_onset_strength", 0.35))
        # never before the base chart's first note: the chart starts where its author started it
        first = a if self.opt(run, "lead_in", False) else max(a, run.base_first_tick)
        free = [t for t in song.onsets_between(first, b)
                if self.snap_ok(run, t) and row_at(run, t) is None and song.onset_strength(t) >= floor
                and song.in_silence(t) is None]
        free.sort(key=lambda t: (-song.onset_strength(t), t))
        free = self._clear_of_holds(run, free)
        k = min(need, int(self.opt(run, "max_add_per_bar", 2)), len(free))
        out = []
        bid = pick(cue, "waves", "layer")
        for kk in sorted({k, (k + 1) // 2}, reverse=True):
            if kk > 0:
                out.append(self.prop(cue, bid, slots=[Slot(t) for t in sorted(free[:kk])],
                                     note=f"add {kk} step(s) on the strongest unused sounds"))
        return out

    def _clear_of_holds(self, run, ticks: list) -> list:
        """`ticks` (strongest first) without the ones that would put quick taps under a hold: while
        a foot is pinned the other does all the stepping, so a step under a hold keeps
        `under_hold_min_ticks` from every other step under it (and from the ones picked before it)."""
        gap = int(self.opt(run, "under_hold_min_ticks", 0) or 0)
        if not gap or run.model.kind != "feet":
            return ticks
        out = []
        for t in ticks:
            holds = run.chart.long_over(t)
            if holds:
                lo, hi = min(h.tick for h in holds), max(h.end_tick for h in holds)
                near = [r.tick for r in rows_in(run, max(lo + 1, t - gap + 1), min(hi, t + gap))]
                near += [u for u in out if lo < u < hi and abs(u - t) < gap]
                if near:
                    continue
            out.append(t)
        return out

    def _thin(self, run, cue: dict, rows: list, extra: int) -> list:
        song, cm = run.song, run.cm
        loose = [r for r in rows if is_tap_row(r)]
        # weakest first: steps with no sound behind them, then off-beat ones, then by loudness
        loose.sort(key=lambda r: (cm.row_aligned(r.index), r.tick % TPB == 0, song.onset_strength(r.tick), r.tick))
        k = min(extra, int(self.opt(run, "max_remove_per_bar", 2)), len(loose))
        out = []
        bid = pick(cue, "waves", "rest")
        for kk in sorted({k, (k + 1) // 2}, reverse=True):
            if kk > 0:
                out.append(self.prop(cue, bid, removes=[r.notes[0].id for r in loose[:kk]],
                                     note=f"take out the {kk} weakest step(s)"))
        return out


class Consistency(Pass):
    """Gives the two occurrences of a repeated section the same rhythm, one bar at a time. Both
    directions are offered (the repeat takes the first occurrence's bar, or the first takes the
    repeat's) and the score picks, so the choice does not hang on which of the two happens to look
    better charted at the moment. Rhythm only: panels stay the selector's."""
    id = "P04_consistency"

    def propose(self, run, cue: dict) -> list:
        d = cue["data"]
        # v0.3: two occurrences that already step nearly alike in the base chart, with no hard fault
        # in either, keep the rhythm they have. Matching the last few bars was change for its own sake.
        alike = float(self.opt(run, "leave_alone_similarity", 0.0) or 0.0)
        sim = run.base_similarity.get((d["source"], d["target"]))
        if alike and sim is not None and sim >= alike:
            clean = not ({d["source"], d["target"]} & run.base_fault_sections)
            if clean or not self.opt(run, "leave_alone_needs_clean", True):
                cue["reason"] = f"the two sections already step alike in the base chart ({sim:.2f}): left alone"
                return []
        out = []
        frozen = False
        for ref, tgt in ((d["source"], d["target"]), (d["target"], d["source"])):
            got = self._match(run, cue, ref, tgt)
            if got is None:
                continue
            if self.opt(run, "outro_freeze", True) and writes_into_outro(run, got.slots):
                frozen = True
                continue
            out.append(got)
        if frozen and not out:
            cue["reason"] = "the chart's last measures, with the music winding down: no steps are copied in"
        return out

    def _match(self, run, cue: dict, ref: int, tgt: int):
        d = cue["data"]
        song = run.song

        def bar_rows(i: int):
            s = song.sections[i]
            start = s["start_tick"] - s["start_tick"] % TPM + d["bar"] * TPM
            lo, hi = max(start, s["start_tick"]), min(start + TPM, s["end_tick"])
            return start, {r.tick - start: r for r in rows_in(run, lo, hi)}, (lo - start, hi - start)

        ref_start, ref_rows, _ = bar_rows(ref)
        tgt_start, tgt_rows, (lo_off, hi_off) = bar_rows(tgt)
        want = sorted(o for o in ref_rows if lo_off <= o < hi_off)
        extra = sorted(o for o in tgt_rows if o not in ref_rows)
        missing = [o for o in want if o not in tgt_rows]
        if not extra and not missing:
            return None
        if len(extra) + len(missing) > int(self.opt(run, "max_changes_per_bar", 4)):
            cue["reason"] = "the two bars differ too much to reconcile"
            return None
        if any(not is_tap_row(tgt_rows[o]) for o in extra):
            return None
        slots, removes = [], []
        for o in extra:
            n = tgt_rows[o].notes[0]
            near = min(missing, key=lambda m: (abs(m - o), m)) if missing else None
            if near is not None and abs(near - o) <= TPB // 2 and self.snap_ok(run, tgt_start + near):
                slots.append(Slot(tgt_start + near, note_ids=(n.id,), keep=n.column))
                missing.remove(near)
            else:
                removes.append(n.id)
        for o in missing:
            if not self.snap_ok(run, tgt_start + o):
                return None
            slots.append(Slot(tgt_start + o))
        return self.prop(cue, pick(cue, "consistency"), slots=slots, removes=removes,
                         note=f"section {song.sections[tgt]['id']} takes the rhythm of section {song.sections[ref]['id']}")


class Feel(Pass):
    """Re-snaps the off-beat steps of a swung section to the triplet grid, and moves a stray step
    onto an off-beat accent."""
    id = "P09_feel"

    def propose(self, run, cue: dict) -> list:
        if cue["type"] == "swing":
            slots = []
            for r in rows_in(run, cue["start_tick"], cue["end_tick"]):
                if r.tick % TPB == TPB // 2 and is_tap_row(r, None) and not r.held:
                    t = r.tick - TPB // 2 + 2 * TPB // 3
                    if row_at(run, t) is None and self.snap_ok(run, t):
                        for n in r.notes:
                            slots.append(Slot(t, note_ids=(n.id,), col=n.column))
            return [self.prop(cue, pick(cue, "swing"), slots=slots, note="straight 8ths to the swung grid")] if slots else []
        t = cue["start_tick"]
        if row_at(run, t) is not None or not self.snap_ok(run, t):
            return []
        reach = int(self.opt(run, "move_reach_ticks", 24))
        weaker = float(by_slot(self.opt(run, "weaker_than", 0.0), run.slot, 0.0) or 0.0)
        accent = run.song.onset_strength(t)
        near = []
        for r in rows_in(run, t - reach, t + reach + 1):
            if not is_tap_row(r) or r.held:
                continue
            if not run.cm.row_aligned(r.index):
                near.append((0, abs(r.tick - t), r.tick, r, "a step with no sound behind it moves onto the off-beat accent"))
            elif weaker > 0 and r.tick % TPM and run.song.onset_strength(r.tick) < weaker * accent:
                # the pulse gives way to the accent: only above the difficulties that keep every beat,
                # and never the first beat of a bar
                near.append((1, run.song.onset_strength(r.tick), r.tick, r, "a step on a weak sound moves onto the off-beat accent beside it"))
        near.sort(key=lambda c: c[:3])
        out = []
        for _rank, _k, _tick, r, why in near[:2]:
            n = r.notes[0]
            out.append(self.prop(cue, pick(cue, "syncopation"), slots=[Slot(t, note_ids=(n.id,), keep=n.column)],
                                 note=why))
        return out


def _pinned(run, ticks: list, pins: list) -> list | None:
    """Slots for a run of rows with their panels pinned; None when a row cannot take its pin."""
    slots = []
    for t, cols in zip(ticks, pins):
        row = row_at(run, t)
        if len(cols) != 1:
            return None
        if row is None:
            slots.append(Slot(t, col=cols[0]))
        elif is_tap_row(row) and not row.held:
            if row.cols != cols:
                slots.append(Slot(t, col=cols[0], note_ids=(row.notes[0].id,)))
        else:
            return None
    return slots


def _soft_kept(run, ticks) -> list:
    """Soft-pinned slots for the plain steps already on `ticks`. A run written between notes whose
    panels cannot move has to repeat a panel wherever the feet come out wrong, which at 16th speed
    is a string of jacks; with these the selector may move a note of the base chart instead (it
    pays the re-select cost for each one it moves)."""
    out = []
    for t in ticks:
        r = row_at(run, t)
        if r is not None and is_tap_row(r) and not r.held and not run.chart.long_over(t):
            n = r.notes[0]
            out.append(Slot(t, note_ids=(n.id,), keep=n.column))
    return out


class Fills(Pass):
    """Writes a run into a drum fill, ending on the downbeat it leads to."""
    id = "P10_fills"

    def propose(self, run, cue: dict) -> list:
        d = cue["data"]
        ticks = [t for t in d["slots"] if self.snap_ok(run, t)]
        if len(ticks) < 3:
            cue["reason"] = "the fill is faster than this difficulty's notes"
            return []
        missing = [t for t in ticks if row_at(run, t) is None]
        cap = int(self.opt(run, "max_added", 4))
        if not missing or cap <= 0:
            return []
        if len(missing) > cap:                      # keep the end of the fill: it leads into the downbeat
            first = missing[-cap]
            ticks = [t for t in ticks if t >= first]
            missing = missing[-cap:]
        out = []
        for bid in (cue.get("candidates") or ["staircase"]):
            template = run.bible.template(bid) if bid in run.bible.entries else None
            for pins in expand(template, len(ticks), limit=2):
                slots = _pinned(run, ticks, pins)
                if slots:
                    out.append(self.prop(cue, bid, slots=slots, note=f"a {bid} through the fill"))
        bid = pick(cue, "triple", "staircase", "stream")
        slots = [Slot(t) for t in missing] + _soft_kept(run, ticks)
        out.insert(0, self.prop(cue, bid, slots=sorted(slots, key=lambda x: x.tick), note="a run through the fill"))
        return out


class Streams(Pass):
    """Fills a bar of driving 16th percussion with a 16th stream."""
    id = "P11_streams"

    def propose(self, run, cue: dict) -> list:
        if SLOTS.index(run.slot) < SLOTS.index(self.opt(run, "min_slot", "beginner")):
            cue["reason"] = f"streams start at {self.opt(run, 'min_slot', 'beginner')} in this profile"
            return []
        a = cue["start_tick"]
        ticks = [a + k * (TPB // 4) for k in range(16)]
        if not all(self.snap_ok(run, t) for t in ticks):
            return []
        missing = [t for t in ticks if row_at(run, t) is None]
        if not missing or len(missing) > int(self.opt(run, "max_added", 12)):
            return []
        slots = [Slot(t) for t in missing] + _soft_kept(run, ticks)
        return [self.prop(cue, pick(cue, "stream"), slots=sorted(slots, key=lambda x: x.tick),
                          note="a 16th stream on the drums")]
