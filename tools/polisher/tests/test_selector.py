"""Arrow selector: pinned boundaries, holds, removals (design: Arrow selection and flow guard)."""
from __future__ import annotations

from helpers import E, Q, chart_of, make_run, walk
from polisher.footmodel import analyze
from polisher.model import HOLD
from polisher.selector import Proposal, Slot


def test_a_free_slot_gets_a_panel_that_keeps_the_flow():
    rows = [(0, "L"), (E, "D"), (3 * E, "R"), (4 * E, "U"), (5 * E, "L"), (6 * E, "D")]
    run = make_run(chart_of(rows))
    sol = run.selector.solve(Proposal("P03_density", None, "step", slots=[Slot(2 * E)]))
    assert sol is not None and sol.n_added == 1
    assert sol.faults_after == []
    add = [o for o in sol.ops if o["op"] == "add"]
    assert len(add) == 1 and add[0]["tick"] == 2 * E


def test_the_window_cost_matches_a_full_reading_of_the_edited_chart():
    """The selector searches a window with pinned boundaries; the cost change it reports must be
    the cost change of the whole chart, or the footing it assumed outside the window is wrong."""
    rows = walk(8, step=E, pattern="LDURLURD")
    del rows[9]
    run = make_run(chart_of(rows))
    sol = run.selector.solve(Proposal("P03_density", None, "step", slots=[Slot(9 * E)]))
    before = run.analysis.cost
    run.chart.apply(sol.ops)
    after = analyze(run.chart, run.model, run.cfg["ambiguity"]).cost
    assert abs((after - before) - sol.cost_delta) < 1e-6


def test_a_hard_pin_is_honoured_and_a_bad_one_shows_as_a_fault():
    rows = [(0, "L"), (E, "R"), (2 * E, "L"), (4 * E, "L"), (5 * E, "R")]
    run = make_run(chart_of(rows))
    good = run.selector.solve(Proposal("P08_repeats", None, "step", slots=[Slot(3 * E, col=3)]))
    assert [o["column"] for o in good.ops if o["op"] == "add"] == [3]
    assert good.faults_after == []
    # left foot just stepped on L; pinning L again at speed then L again forces a jack run, not a fault,
    # but pinning both feet's panels under holds does
    held = chart_of([(0, [("L", "hold", 4 * Q), ("R", "hold", 4 * Q)]), (5 * Q, "U")])
    run2 = make_run(held)
    bad = run2.selector.solve(Proposal("P03_density", None, "step", slots=[Slot(2 * Q)]))
    assert bad is not None and len(bad.faults_after) > len(bad.faults_before)


def test_a_hold_never_lands_on_a_panel_with_a_note_inside_its_length():
    rows = [(0, "L"), (Q, "D"), (2 * Q, "U"), (3 * Q, "D"), (4 * Q, "L")]
    run = make_run(chart_of(rows))
    note = run.chart.notes_in(0, 1)[0]
    sol = run.selector.solve(Proposal("P05_holds", None, "hold",
                                      slots=[Slot(0, type=HOLD, length_ticks=3 * Q, note_ids=(note.id,), keep=note.column)]))
    assert sol is not None
    run.chart.apply(sol.ops)
    hold = [n for n in run.chart.notes if n.type == HOLD][0]
    assert hold.column in (0, 3)                      # D and U have notes under the hold
    assert run.chart.collisions() == []


def test_no_panel_free_means_no_solution():
    rows = [(0, [("L", "hold", 2 * Q), ("D", "hold", 2 * Q), ("U", "hold", 2 * Q), ("R", "hold", 2 * Q)]), (4 * Q, "L")]
    run = make_run(chart_of(rows))
    assert run.selector.solve(Proposal("P03_density", None, "step", slots=[Slot(Q)])) is None


def test_a_removal_is_priced_through_the_same_search():
    rows = walk(4, step=E, pattern="LDUR")
    run = make_run(chart_of(rows))
    victim = run.chart.notes_in(3 * E, 3 * E + 1)[0]
    sol = run.selector.solve(Proposal("P01_rests", None, "rest", removes=[victim.id]))
    assert sol.n_removed == 1 and sol.ops == [{"op": "remove", "note_id": victim.id}]
    before = run.analysis.cost
    run.chart.apply(sol.ops)
    after = analyze(run.chart, run.model, run.cfg["ambiguity"]).cost
    assert abs((after - before) - sol.cost_delta) < 1e-6


def test_margin_reselects_neighbours_only_when_it_removes_a_fault():
    rows = [(0, "L"), (E, "R"), (2 * E, "L"), (3 * E, "R")]
    run = make_run(chart_of(rows))
    sol = run.selector.solve(Proposal("P03_density", None, "step", slots=[Slot(4 * E)]))
    assert sol.used_margin == 0 and sol.reselected == []


def test_same_inputs_same_panels():
    rows = walk(8, step=E, pattern="LDURLURD")
    del rows[5]
    a = make_run(chart_of(rows)).selector.solve(Proposal("P03_density", None, "step", slots=[Slot(5 * E)]))
    b = make_run(chart_of(rows)).selector.solve(Proposal("P03_density", None, "step", slots=[Slot(5 * E)]))
    assert a.ops == b.ops
