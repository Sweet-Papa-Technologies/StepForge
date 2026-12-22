"""Foot and hand model: hand-written step sequences with known footing (design: Correctness tests)."""
from __future__ import annotations

from helpers import E, Q, S, chart_of, make_run, walk
from polisher import config
from polisher.engine import model_for
from polisher.footmodel import analyze, facing_deg, make_model
from stub_bible import StubBible


def model(profile=None, footing=None, sets=()):
    cfg = config.resolve(profile=profile, sets=[f"footing.model={footing}"] if footing else list(sets))
    return make_model(cfg["footing"]), cfg


def kinds(an):
    return sorted(e.kind for e in an.events)


def feet(chart):
    return "".join(n.foot or "?" for n in chart.notes if n.type != "mine")


def test_plain_alternation_has_no_events():
    m, cfg = model()
    ch = chart_of([(0, "L"), (Q, "R"), (2 * Q, "L"), (3 * Q, "R"), (4 * Q, "D"), (5 * Q, "U")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert an.faults == [] and an.ambiguous == []
    assert feet(ch)[:4] == "LRLR"
    assert an.cost < 3.0


def test_staircase_alternates_without_faults():
    m, cfg = model()
    ch = chart_of(walk(4, step=E, pattern="LDUR"))
    an = analyze(ch, m, cfg["ambiguity"])
    assert an.faults == []
    f = feet(ch)
    assert all(a != b for a, b in zip(f, f[1:])), f


def test_fast_repeat_on_one_panel_is_a_jack_not_a_switch():
    m, cfg = model()
    ch = chart_of([(0, "L"), (Q, "U"), (Q + E, "U"), (2 * Q, "L")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert "jack" in kinds(an) and "footswitch" not in kinds(an)


def test_a_mine_on_the_panel_marks_a_footswitch():
    m, cfg = model()
    ch = chart_of([(0, "L"), (Q, "U"), (Q + S, "MU"), (Q + E, "U"), (2 * Q, "R")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert "footswitch_marked" in kinds(an), kinds(an)
    assert "jack" not in kinds(an)


def test_candle_is_one_foot_between_up_and_down():
    m, cfg = model()
    ch = chart_of([(0, "L"), (E, "U"), (2 * E, "L"), (3 * E, "D"), (4 * E, "L")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert "candle" in kinds(an)
    assert an.faults == []


def test_crossover_is_read_and_is_not_a_doublestep():
    m, cfg = model()
    ch = chart_of([(0, "L"), (E, "D"), (2 * E, "R"), (3 * E, "D"), (4 * E, "L")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert "crossover" in kinds(an) and "doublestep" not in kinds(an)


def test_free_foot_walks_under_a_hold():
    m, cfg = model()
    ch = chart_of([(0, [("L", "hold", 4 * Q)]), (Q, "D"), (2 * Q, "U"), (3 * Q, "R")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert an.faults == []
    assert feet(ch) == "LRRR"


def test_a_step_while_both_feet_hold_is_a_fault():
    m, cfg = model()
    ch = chart_of([(0, [("L", "hold", 4 * Q), ("R", "hold", 4 * Q)]), (2 * Q, "U")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert [e.kind for e in an.faults] == ["held_foot_move"]


def test_hold_end_frees_the_foot_on_the_same_tick():
    m, cfg = model()
    ch = chart_of([(0, [("L", "hold", 2 * Q)]), (Q, "R"), (2 * Q, "D"), (3 * Q, "R")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert an.faults == []


def test_facing_forward_keeps_feet_on_their_sides():
    m, cfg = model(footing="facing_forward")
    assert m.model == "facing_forward"
    ch = chart_of([(0, "L"), (E, "D"), (2 * E, "R"), (3 * E, "U"), (4 * E, "L")])
    an = analyze(ch, m, cfg["ambiguity"])
    assert "side_leave" not in kinds(an) and "crossover" not in kinds(an)
    assert "ff_repeat" in kinds(an)
    by_col = {n.column: n.foot for n in ch.notes}
    assert by_col[0] == "L" and by_col[3] == "R"


def test_slot_rules_turn_a_denied_pattern_into_a_hard_fault():
    cfg = config.resolve()
    bible = StubBible(deny=[("crossover", "beginner")])
    ch = chart_of([(0, "L"), (E, "D"), (2 * E, "R"), (3 * E, "D"), (4 * E, "L")], slot="beginner")
    strict = analyze(ch, model_for(cfg, bible, "beginner"), cfg["ambiguity"])
    loose = analyze(ch, model_for(cfg, bible, "hard"), cfg["ambiguity"])
    assert any(e.kind == "crossover" for e in strict.faults)
    assert loose.faults == []


def test_facing_degrees():
    assert facing_deg(0, 3) == 0.0
    assert facing_deg(0, 2) > 0 and facing_deg(0, 1) < 0
    assert facing_deg(1, 1) is None
    assert abs(facing_deg(3, 0)) == 180.0


def test_hand_model_prices_jacks_and_reads_chords():
    m, cfg = model(profile="keyboard")
    assert m.kind == "hands"
    ch = chart_of([(0, "L"), (S, "L"), (2 * S, "L"), (Q, "LDU"), (2 * Q, "LDUR")])
    an = analyze(ch, m, cfg["ambiguity"])
    k = kinds(an)
    assert "jack" in k and "hand" in k and "quad" in k
    assert an.faults == [] and an.facing == []


def test_analysis_is_deterministic():
    m, cfg = model()
    rows = walk(16, step=E, pattern="LDURLRUD")
    a = analyze(chart_of(rows), m, cfg["ambiguity"])
    b = analyze(chart_of(rows), make_model(cfg["footing"]), cfg["ambiguity"])
    assert a.cost == b.cost and a.path.feet == b.path.feet


def test_a_chart_nobody_could_play_is_still_read():
    """A tap under its own hold has no legal footing: the read goes on and reports it."""
    from polisher.model import HOLD
    ch = chart_of(walk(4, pattern="LRLR"))
    ch.add(4 * Q, 0, HOLD, 4 * Q)
    ch.add(5 * Q, 0, "tap", 0)
    ch.add(6 * Q, 3, "tap", 0)
    for profile in (None, "keyboard"):
        run = make_run(ch.copy(), profile=profile)
        a = run.analysis
        assert len(a.path.states) == len(a.drows)
        if profile is None:
            assert [e.tick for e in a.faults if e.kind == "unplayable"] == [5 * Q]
