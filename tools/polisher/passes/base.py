"""passes/base.py — what every pass shares (design: Polish passes / Contract for every pass).

A pass never writes to the chart: it returns `Proposal`s (rhythm and note type; panels are the
selector's job unless a template pins them) and the loop evaluates, gates, scores and applies
them. Every proposal names the cue it serves and the Bible ID it used.
"""
from __future__ import annotations

from bisect import bisect_left

from ..config import by_slot
from ..model import TAP, TPM, snap_of
from ..selector import Proposal, Slot

__all__ = ["Pass", "Proposal", "Slot", "rows_in", "row_at", "is_tap_row", "pick", "writes_into_outro"]


def rows_in(run, start_tick: int, end_tick: int) -> list:
    """Rows with start_tick <= tick < end_tick."""
    cm = run.cm
    return cm.rows[bisect_left(cm.row_ticks, start_tick):bisect_left(cm.row_ticks, end_tick)]


def row_at(run, tick: int):
    cm = run.cm
    i = bisect_left(cm.row_ticks, tick)
    return cm.rows[i] if i < len(cm.rows) and cm.row_ticks[i] == tick else None


def is_tap_row(row, n: int | None = 1) -> bool:
    """A row of plain taps (exactly `n` of them, any number when n is None)."""
    return all(x.type == TAP for x in row.notes) and (n is None or len(row.notes) == n)


def pick(cue: dict, *prefer: str) -> str:
    """The Bible ID to write for a cue: the first preferred ID the cue's candidates hold, else
    the cue's first candidate."""
    cands = cue.get("candidates") or []
    for p in prefer:
        if p in cands:
            return p
    return cands[0] if cands else (prefer[0] if prefer else "")


def writes_into_outro(run, slots) -> bool:
    """Would these slots put a step where the chart has none now, inside its last measures, while
    the music there is winding down? The stretch and the energy line are the Bible's outro rule
    (`tolerances.outro_stumble`: `measures`, `max_energy`); the last measures are counted back from
    the base chart's last note. With no energy curve for the song, nothing is frozen."""
    if not run.song.energy or not slots:
        return False
    rule = run.bible.tolerance("outro_stumble") or {}
    zone = run.base_last_tick - int(float(rule.get("measures", 2)) * TPM)
    quiet = float(rule.get("max_energy", 0.5))
    by_id = None
    for s in slots:
        if s.tick < zone or run.song.energy_at(s.tick) > quiet:
            continue
        if not s.note_ids:
            return True                                    # a new note
        if by_id is None:
            by_id = {n.id: n for n in run.chart.notes}
        if any(by_id[i].tick != s.tick for i in s.note_ids if i in by_id):
            return True                                    # a note moved in from somewhere else
    return False


class Pass:
    id = ""
    needs_analysis = False          # the pass's acceptance or its cues' tests read the foot analysis
    sweeps = False                  # a whole-chart pass: `sweep` is called, not `propose`

    def opt(self, run, key: str, default=None):
        """A pass parameter from the config, per difficulty when it is given that way."""
        return by_slot(run.cfg["passes"][self.id].get(key), run.slot, default)

    def prop(self, cue: dict | None, bible_id: str, **kw) -> Proposal:
        return Proposal(self.id, cue["id"] if cue else None, bible_id, **kw)

    def snap_ok(self, run, tick: int) -> bool:
        return snap_of(tick) <= run.max_snap

    # ---- to implement ---------------------------------------------------------------------- #
    def propose(self, run, cue: dict) -> list:
        """Candidate edits for one unmet cue, best guess first."""
        return []

    def sweep(self, run, k: int) -> list:
        """Whole-chart passes: what the chart needs on sweep number `k`."""
        return []

    def accepts(self, run, ev) -> bool:
        """Is this evaluated candidate worth keeping? By default: the score rose."""
        return ev.delta > run.min_gain
