"""Each gate vetoes the edit it exists to stop (design: Gates; Hard constraints)."""
from __future__ import annotations

from helpers import E, Q, S, chart_of, empty_map, make_cue, make_run, onsets_on, sections, walk
from polisher.model import TPM
from polisher.selector import Proposal, Slot
from stub_bible import StubBible


def test_flow_gate_stops_an_edit_that_adds_a_fault():
    held = chart_of([(0, [("L", "hold", 4 * Q), ("R", "hold", 4 * Q)]), (5 * Q, "U")])
    run = make_run(held)
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(2 * Q)]))
    assert ev.gate in ("hard", "flow") and "held_foot_move" in ev.reason


def test_flow_gate_stops_a_big_cost_rise_and_can_be_bypassed():
    rows = walk(24, step=E, pattern="LRLR")
    prop = lambda: Proposal("P08_repeats", None, "jack", slots=[Slot(48 * E + k * S, col=1) for k in range(7)])
    run = make_run(chart_of(rows), sets=["gate.hazard.state=off", "gate.difficulty.state=off"])
    ev = run.evaluate(prop())
    assert ev.gate == "flow" and "flow cost up" in ev.reason, (ev.gate, ev.reason)
    run2 = make_run(chart_of(rows), sets=["gate.flow.state=bypass", "gate.hazard.state=off", "gate.difficulty.state=off"])
    ev2 = run2.evaluate(prop())
    assert ev2.gates["flow"].startswith("would veto") and ev2.gate != "flow"
    assert run2.cfg["unsafe"] is True


def test_difficulty_gate_stops_a_note_value_the_slot_does_not_allow():
    # the edit budget is lifted: the selector may move a neighbour to keep a quick jack out, and
    # this test is about the note value, not about how many notes one edit may touch
    run = make_run(chart_of(walk(8), slot="easy"), sets=["limits.edit_budget=1.0"])
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(Q + S)]))
    assert ev.gate == "difficulty" and "16th" in ev.reason
    ok = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(Q + E)]))
    assert ok.gates.get("difficulty") == "pass"


def test_difficulty_gate_stops_a_corner_jump_at_beginner():
    run = make_run(chart_of(walk(8, pattern="LRLR"), slot="beginner"))
    ev = run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(8 * Q, n=2, cols=(0, 1))]))
    assert ev.gate == "difficulty" and "L+D" in ev.reason
    ok = run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(8 * Q, n=2, cols=(0, 3))]))
    assert ok.gate != "difficulty"


def test_difficulty_gate_stops_a_pattern_the_bible_denies():
    run = make_run(chart_of(walk(8), slot="medium"), bible=StubBible(deny=[("jump", "medium")]))
    ev = run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(8 * Q, n=2)]))
    assert ev.gate == "difficulty" and "denied" in ev.reason


def test_budget_gate_stops_the_note_count_from_drifting():
    run = make_run(chart_of(walk(4)), sets=["gate.density.state=off", "gate.hazard.state=off",
                                           "limits.edit_budget=1.0", "gate.flow.state=off"])
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(16 * Q + k * Q) for k in range(4)]))
    assert ev.gate == "budget" and "note count" in ev.reason


def test_budget_gate_enforces_a_pattern_budget():
    run = make_run(chart_of(walk(16)), bible=StubBible(budgets={"jump": {"per_section": 1}}))
    first = run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(64 * Q, n=2)]))
    assert first.gates.get("budget") == "pass"
    run.pattern_added[("jump", 0)] = 1
    second = run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(66 * Q, n=2)]))
    assert second.gate == "budget" and "per section" in second.reason


def test_confidence_gate_stops_a_weak_cue():
    run = make_run(chart_of(walk(8)))
    cue = make_cue(run, "accent", 8 * Q, confidence=0.2)
    ev = run.evaluate(Proposal("P07_accents", cue["id"], "jump", slots=[Slot(8 * Q, n=2)]), cue)
    assert ev.gate == "confidence"


def test_density_gate_keeps_a_section_inside_its_band():
    ch = chart_of(walk(32))
    m = empty_map(ch, sections=sections(8, 4, energies=[0.1, 0.9]), onsets=onsets_on(ch, range(0, 32 * Q, E)))
    run = make_run(ch, m, sets=["gate.budget.state=off", "gate.flow.state=off", "limits.edit_budget=1.0",
                                "gate.hazard.state=off", "gate.difficulty.state=off"])
    lo, hi = run.density_band[0]
    n = len(run.cm.sec_rows[0])
    extra = int(hi - n) + 2
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(k * Q + E) for k in range(extra)]))
    assert ev.gate == "density", (ev.gate, ev.reason)


def test_hazard_gate_stops_a_mine_on_top_of_a_step_panel():
    run = make_run(chart_of(walk(4, step=E, pattern="LRLR"), slot="challenge"), profile="keyboard")
    ev = run.evaluate(Proposal("P16_mines", None, "mine", mines=[(E + 6, 3)]))
    assert ev.gate == "hazard" and "mine" in ev.reason


def test_hazard_gate_stops_a_step_right_next_to_a_jump_at_low_difficulty():
    run = make_run(chart_of(walk(32, pattern="LRLR"), slot="easy"))
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(32 * Q, n=2, cols=(0, 3)), Slot(32 * Q + E)]))
    assert ev.gate == "hazard" and "next to a jump" in ev.reason, (ev.gate, ev.reason)
    hard = make_run(chart_of(walk(32, pattern="LRLR"), slot="hard"))
    ev2 = hard.evaluate(Proposal("P03_density", None, "step", slots=[Slot(32 * Q, n=2, cols=(0, 3)), Slot(32 * Q + E)]))
    assert ev2.gate != "hazard"


def test_conflict_gate_gives_the_window_to_the_stronger_cue():
    run = make_run(chart_of(walk(32)))
    strong = make_cue(run, "accent", 32 * Q, strength=0.9)
    weak = make_cue(run, "accent", 33 * Q, strength=0.3)
    ev = run.evaluate(Proposal("P07_accents", strong["id"], "jump", slots=[Slot(32 * Q, n=2), Slot(33 * Q)]), strong)
    assert ev.reason is None, ev.reason
    run.record(ev, True)
    run.commit(ev)
    ev2 = run.evaluate(Proposal("P07_accents", weak["id"], "jump", slots=[Slot(33 * Q, n=1)]), weak)
    assert ev2.gate == "conflict", (ev2.gate, ev2.reason)


def test_hard_constraint_one_note_per_cell_holds_with_every_gate_off():
    rows = [(0, [("L", "hold", 2 * Q)]), (4 * Q, "R")]
    sets = [f"gate.{g}.state=off" for g in ("flow", "difficulty", "budget", "confidence", "density", "hazard", "conflict")]
    run = make_run(chart_of(rows), sets=sets)
    note = run.chart.notes_in(4 * Q, 4 * Q + 1)[0]
    ev = run.evaluate(Proposal("P09_feel", None, "step", slots=[Slot(Q, col=0, note_ids=(note.id,))]))
    assert ev.sol is None or ev.gate == "hard" or ev.gate == "selector"


def test_section_edit_budget_is_a_hard_limit():
    ch = chart_of(walk(8))
    run = make_run(ch, sets=["limits.edit_budget=0.1", "limits.edit_budget_min_notes=1", "gate.budget.state=off",
                             "gate.density.state=off"])
    ids = [n.id for n in run.chart.notes[:6]]
    ev = run.evaluate(Proposal("P01_rests", None, "rest", removes=ids))
    assert ev.gate == "hard" and "edit budget" in ev.reason
    assert TPM


def test_jump_and_hold_budgets_count_the_chart_itself_by_difficulty():
    """A jump is a jump whatever the edit calls it, and the cap can differ by difficulty."""
    rows = walk(100, pattern="LRLR")
    for slot, gate in (("easy", "budget"), ("hard", None)):
        run = make_run(chart_of(rows, slot=slot), sets=["gate.hazard.state=off", "gate.difficulty.state=off"],
                       budgets={"jump": {"per_100_notes": {"easy": 1, "hard": 50}}})
        first = run.evaluate(Proposal("P07_accents", None, "jump_neutral", slots=[Slot(16 * Q, col=0, note_ids=(run.chart.notes_in(16 * Q, 16 * Q + 1)[0].id,)), Slot(16 * Q, col=3)]))
        assert first.reason is None, first.reason
        run.record(first, True)
        run.commit(first)
        second = run.evaluate(Proposal("P07_accents", None, "accent", slots=[Slot(40 * Q, col=0, note_ids=(run.chart.notes_in(40 * Q, 40 * Q + 1)[0].id,)), Slot(40 * Q, col=3)]))
        assert second.gate == gate, (slot, second.gate, second.reason)
        if gate:
            assert "jump budget of 1 per 100 notes" in second.reason
