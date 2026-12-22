"""passes/panels.py — P12 motifs, P13 contour, P14 body flow, P15 tech, P17 variety: the passes
that choose panels for meaning."""
from __future__ import annotations

from ..model import TPB
from .base import Pass, Slot, is_tap_row, pick, row_at, rows_in, writes_into_outro

IDENTITY = (0, 1, 2, 3)
MIRROR_LR = (3, 1, 2, 0)
SWAP_UD = (0, 2, 1, 3)
ROTATE = (3, 2, 1, 0)


def copy_phrase(pass_, run, ref_start: int, start: int, length: int, perm, copy_rhythm: bool):
    """(slots, removes, shared) that make the phrase at `start` step like the one at `ref_start`
    under the panel map `perm`. None when a row cannot take its pin."""
    ref = {r.tick - ref_start: r for r in rows_in(run, ref_start, ref_start + length)}
    mine = {r.tick - start: r for r in rows_in(run, start, start + length)}
    if not ref:
        return None
    slots, removes = [], []
    for off, rr in sorted(ref.items()):
        want = tuple(sorted(perm[c] for c in rr.cols))
        mr = mine.get(off)
        if mr is None:
            if copy_rhythm and pass_.snap_ok(run, start + off) and len(want) <= 2:
                slots.append(Slot(start + off, n=len(want), col=want[0] if len(want) == 1 else None,
                                  cols=want if len(want) > 1 else None))
            continue
        if mr.cols == want or not is_tap_row(mr, None) or len(mr.cols) != len(want) or mr.held:
            continue
        ids = tuple(n.id for n in mr.notes)
        if len(want) == 1:
            slots.append(Slot(mr.tick, col=want[0], note_ids=ids))
        else:
            slots.append(Slot(mr.tick, n=len(want), cols=want, note_ids=ids))
    if copy_rhythm:
        for off, mr in mine.items():
            if off not in ref and is_tap_row(mr):
                removes.append(mr.notes[0].id)
    shared = sum(1 for off in ref if off in mine) / len(ref)
    return slots, removes, shared


class Motifs(Pass):
    """Gives each occurrence of a motif the step phrase of its best-charted occurrence; later
    occurrences get the phrase mirrored or rotated."""
    id = "P12_motifs"

    def propose(self, run, cue: dict) -> list:
        d = cue["data"]
        later = int(d.get("index", 0)) >= int(self.opt(run, "vary_from", 2))
        perms = (MIRROR_LR, SWAP_UD, IDENTITY) if later else (IDENTITY, MIRROR_LR)
        names = {IDENTITY: "the same phrase", MIRROR_LR: "the phrase mirrored", SWAP_UD: "the phrase with up and down swapped",
                 ROTATE: "the phrase rotated"}
        out = []
        modes = (False, True) if self.opt(run, "copy_rhythm", True) else (False,)
        for perm in perms:
            for copy_rhythm in modes:
                got = copy_phrase(self, run, d["reference"], cue["start_tick"], d["length"], perm, copy_rhythm)
                if got is None:
                    continue
                slots, removes, shared = got
                if not copy_rhythm and shared < float(self.opt(run, "min_shared", 0.5)):
                    continue
                if self.opt(run, "outro_freeze", True) and writes_into_outro(run, slots):
                    cue["reason"] = "the chart's last measures, with the music winding down: no steps are copied in"
                    continue
                if slots or removes:
                    out.append(self.prop(cue, pick(cue, "consistency", "variation"), slots=slots, removes=removes,
                                         note=names[perm] + (" and rhythm" if copy_rhythm else "") + " as the motif's reference"))
        return out


class Contour(Pass):
    """Leans the panels of a run toward the direction its melody moves: rising goes right."""
    id = "P13_contour"

    def propose(self, run, cue: dict) -> list:
        # every single step under the line, whether or not it sits on one of the melody's own notes
        rows = [r for r in rows_in(run, cue["start_tick"], cue["end_tick"] + 1) if is_tap_row(r) and not r.held]
        if len(rows) < int(self.opt(run, "min_singles", 3)):
            cue["reason"] = "too few single steps under the line"
            return []
        direction = cue["data"]["direction"]
        t0, span = rows[0].tick, max(1, rows[-1].tick - rows[0].tick)
        slots = [Slot(r.tick, note_ids=(r.notes[0].id,), x_target=direction * (2.0 * (r.tick - t0) / span - 1.0))
                 for r in rows]
        return [self.prop(cue, pick(cue, "pitch"), slots=slots,
                          note="panels follow the " + ("rising" if direction > 0 else "falling") + " line")]


class BodyFlow(Pass):
    """Turns the body at phrase and section starts, and answers a call with its mirror."""
    id = "P14_bodyflow"
    needs_analysis = True

    def propose(self, run, cue: dict) -> list:
        if run.model.kind != "feet":
            return []
        if cue["type"] == "call_response":
            got = copy_phrase(self, run, cue["data"]["call"], cue["start_tick"], cue["data"]["length"], MIRROR_LR, False)
            if got is None or not got[0] or got[2] < 0.5:
                return []
            return [self.prop(cue, pick(cue, "mirrored_flow", "sway"), slots=got[0], note="the answer mirrors the call")]
        if cue["type"] == "phrase" and self.opt(run, "strength", "full") == "light":
            cue["reason"] = "body flow at light strength: section starts and answers only"
            return []
        start = cue["start_tick"]
        rows = [r for r in rows_in(run, start, start + int(float(self.opt(run, "span_beats", 2.0)) * TPB))
                if is_tap_row(r) and not r.held]
        if len(rows) < 2:
            return []
        facing = run.analysis.facing
        before = rows[0].index - 1
        lean = 0.0
        while before >= 0 and lean == 0.0 and rows[0].tick - run.cm.rows[before].tick < 16 * TPB:
            deg = facing[before] if before < len(facing) else 0.0
            lean = deg if abs(deg) > 30.0 else 0.0
            before -= 1
        deg = float(self.opt(run, "lean_deg", 45.0))
        targets = [-deg if lean > 0 else deg] if lean else [deg if (start // (4 * TPB)) % 2 == 0 else -deg]
        out = []
        for target in targets:
            slots = [Slot(r.tick, note_ids=(r.notes[0].id,), facing=target, keep=r.notes[0].column) for r in rows]
            out.append(self.prop(cue, pick(cue, "sway", "mirrored_flow"), slots=slots,
                                 note="turn to the " + ("left" if target > 0 else "right") + " as the phrase starts"))
        return out


class Tech(Pass):
    """Writes a footswitch or a sideswitch on the same sound played twice, with a mine on the
    panel between the two steps so the switch reads."""
    id = "P15_tech"

    def propose(self, run, cue: dict) -> list:
        if run.model.kind != "feet":
            return []
        t1, t2 = cue["data"]["ticks"]
        a, b = row_at(run, t1), row_at(run, t2)
        # the chart may have only one of the two hits: the pass may write the other (`allow_add`)
        missing = [t for t, r in ((t1, a), (t2, b)) if r is None]
        if len(missing) == 2 or (missing and not (self.opt(run, "allow_add", False) and self.snap_ok(run, missing[0]))):
            return []
        if any(r is not None and (not is_tap_row(r) or r.held) for r in (a, b)):
            return []
        if any(run.chart.long_over(t) for t in missing):
            return []
        if run.chart.time(t2) - run.chart.time(t1) < float(self.opt(run, "min_gap_s", 0.18)):
            return []
        mid = (t1 + t2) // 2
        if rows_in(run, t1 + 1, t2):
            return []
        out = []
        for bid, cols in (("footswitch", (2, 1)), ("sideswitch", (0, 3))):
            if bid not in (cue.get("candidates") or []):
                continue
            for c in cols:
                slots = [Slot(t, col=c) if r is None else Slot(t, col=c, note_ids=(r.notes[0].id,))
                         for t, r in ((t1, a), (t2, b)) if r is None or r.cols[0] != c]
                out.append(self.prop(cue, bid, slots=slots, mines=[(mid, c)], note=f"a marked {bid}"))
        return out

    def accepts(self, run, ev) -> bool:
        t1, t2 = ev.cue["data"]["ticks"]
        marked = any(e.kind.endswith("switch_marked") and t1 <= e.tick <= t2 for e in ev.sol.events_after)
        return marked and ev.delta > run.min_gain


class Variety(Pass):
    """Breaks up a short figure that keeps coming round: every other occurrence is mirrored or has
    up and down swapped, which costs the feet the same."""
    id = "P17_variety"

    def propose(self, run, cue: dict) -> list:
        d = cue["data"]
        n = int(d["n"])
        rows = run.cm.rows
        starts = [i for i in d["rows"] if i + n <= len(rows)]
        # the occurrences that do not overlap, every other one
        picked, last = [], -n
        for i in starts:
            if i >= last + n:
                picked.append(i)
                last = i
        picked = picked[1::2]
        cap = int(self.opt(run, "max_rows", 6))
        out = []
        for perm, name in ((MIRROR_LR, "mirrored"), (SWAP_UD, "with up and down swapped"), (ROTATE, "rotated")):
            slots = []
            for i in picked:
                if len(slots) + n > max(cap, n):
                    break
                block = rows[i:i + n]
                if any(not is_tap_row(r) or r.held for r in block):
                    continue
                for r in block:
                    c = perm[r.cols[0]]
                    if c != r.cols[0]:
                        slots.append(Slot(r.tick, col=c, note_ids=(r.notes[0].id,)))
            if slots:
                out.append(self.prop(cue, pick(cue, "variation"), slots=slots, note=f"a repeated figure {name}"))
        return out
