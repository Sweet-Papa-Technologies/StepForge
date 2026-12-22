"""The revision loop as a whole (design: Property tests): it stops, it keeps the hard constraints, the
log explains every change, switches do what they say, and a run is the same every time."""
from __future__ import annotations

import copy

import pytest

from helpers import E, Q, chart_of, make_cue, make_run, plain_chart, rich_map, sig, walk
from polisher import passes
from polisher.config import PASS_IDS
from stub_bible import StubBible
from test_passes import best

SLOTS = ("beginner", "easy", "medium", "hard", "challenge")


def polished(slot="hard", profile=None, sets=(), preset=None, seed=3, bars=48):
    ch = plain_chart(bars, slot)
    run = make_run(ch, rich_map(ch, seed), profile=profile, sets=sets, preset=preset)
    return run.run()


@pytest.mark.parametrize("slot", SLOTS)
def test_the_loop_stops_and_keeps_the_hard_constraints(slot):
    run = polished(slot)
    assert run.stop_reason in ("a round accepted no edits", "max_rounds reached")
    assert 1 <= run.round <= run.loop["max_rounds"]
    assert run.chart.collisions() == []
    assert len(run.analysis.faults) <= len(run.base_analysis.faults)
    assert run.hard_problems() == [] and not run.stats["hard_check"]["fell_back_to_base"]
    assert run.chart.grid is run.base.grid or run.chart.grid == run.base.grid          # timing is never edited


@pytest.mark.parametrize("slot,profile", [("easy", None), ("hard", None), ("hard", "ddr"), ("challenge", "itg_tech"),
                                          ("medium", "keyboard"), ("challenge", "itg_stamina")])
def test_the_log_explains_every_change(slot, profile):
    run = polished(slot, profile)
    accepted = [e for e in run.edits if e["accepted"]]
    assert accepted, "the made-up song should give the loop something to do"
    replay = run.base.copy()
    for e in accepted:
        replay.apply(copy.deepcopy(e["ops"]))
    assert sig(replay) == sig(run.chart)
    assert len(accepted) == len(run.kept) and all(e["reject_reason"] is None for e in accepted)
    assert all(e["reject_reason"] for e in run.edits if not e["accepted"])
    assert all(set(e["gates"]) <= {"flow", "difficulty", "budget", "confidence", "density", "hazard", "conflict"}
               for e in run.edits)


def test_a_run_is_the_same_every_time():
    a, b = polished("hard"), polished("hard")
    assert sig(a.chart) == sig(b.chart)
    assert [(e["pass"], e["accepted"], e["ops"]) for e in a.edits] == [(e["pass"], e["accepted"], e["ops"]) for e in b.edits]
    assert a.score == b.score


def test_the_seed_only_breaks_ties():
    a, b = polished("hard"), polished("hard", sets=["seed=2"])
    assert b.hard_problems() == [] and b.score > b.base_score
    assert abs(a.score - b.score) < 0.5


def test_the_score_never_ends_below_the_base():
    for slot in SLOTS:
        run = polished(slot)
        assert run.score >= run.base_score - 1e-9
        run.rescore()                                   # the running total matches a fresh count
        assert run.score >= run.base_score - 1e-9


def test_passthrough_changes_nothing():
    run = polished("hard", preset="passthrough")
    assert sig(run.chart) == sig(run.base) and run.edits == [] and run.kept == []


def test_no_rounds_changes_nothing():
    run = polished("hard", sets=["loop.max_rounds=0"])
    assert sig(run.chart) == sig(run.base) and run.stop_reason == "max_rounds is 0"


def test_a_pass_in_bypass_logs_what_it_would_do_and_does_nothing():
    sets = [f"pass.{p}.state=bypass" for p in PASS_IDS]
    run = polished("hard", sets=sets)
    assert sig(run.chart) == sig(run.base)
    assert not any(e["accepted"] for e in run.edits)
    would = [e for e in run.edits if e.get("would_apply") or "bypass" in (e["reject_reason"] or "")]
    assert would, "bypassed passes still propose and log"


def test_one_pass_off_never_shows_in_the_log():
    run = polished("hard", sets=["pass.P07_accents.state=off", "pass.P05_holds.state=off"])
    assert not any(e["pass"] in ("P07_accents", "P05_holds") for e in run.edits)
    assert any(e["accepted"] for e in run.edits)


def test_a_gate_in_bypass_logs_would_veto_and_lets_the_edit_through():
    on = polished("hard")
    vetoed = {e["gates"].get("flow") for e in on.edits}
    assert "veto" in vetoed
    off = polished("hard", sets=["gate.flow.state=bypass"])
    marks = [e["gates"].get("flow", "") for e in off.edits]
    assert any(m.startswith("would veto") for m in marks) and "veto" not in marks
    assert off.cfg["unsafe"] is True and on.cfg["unsafe"] is False
    assert off.hard_problems() == []                    # hard constraints hold with the gate out


def test_all_gates_off_still_ends_legal():
    sets = [f"gate.{g}.state=off" for g in ("flow", "difficulty", "budget", "confidence", "density", "hazard", "conflict")]
    for slot in ("easy", "hard"):
        run = polished(slot, sets=sets)
        assert run.chart.collisions() == []
        assert len(run.analysis.faults) <= len(run.base_analysis.faults)


def test_edit_budget_holds_in_every_section():
    run = polished("hard")
    for i, (used, allow) in enumerate(zip(run.sec_changed, run.edit_allow)):
        assert used <= allow, (i, used, allow)


def test_note_count_stays_inside_the_limit():
    for slot in SLOTS:
        run = polished(slot)
        steps0 = sum(1 for n in run.base.notes if n.type != "mine")
        steps1 = sum(1 for n in run.chart.notes if n.type != "mine")
        assert abs(steps1 - steps0) <= run.cfg["limits"]["note_count_change"] * steps0 + 1


def test_low_slots_keep_their_note_values():
    for slot, snap in (("beginner", 4), ("easy", 8)):
        run = polished(slot)
        from polisher.model import snap_of
        assert max(snap_of(n.tick) for n in run.chart.notes) <= max(snap, max(snap_of(n.tick) for n in run.base.notes))


def test_ddr_never_adds_a_doublestep_or_a_mine():
    run = polished("challenge", "ddr")
    kinds = lambda a: sum(1 for e in a.events if e.kind.startswith("doublestep"))
    assert kinds(run.analysis) <= kinds(run.base_analysis)
    assert not any(n.type == "mine" for n in run.chart.notes)


def test_a_second_polish_finds_little_left_to_do():
    first = polished("hard")
    n1 = len(first.kept)
    again = make_run(first.chart, rich_map(first.chart, 3)).run()
    assert len(again.kept) <= max(3, n1 // 2), (n1, len(again.kept))


def test_rebuild_replays_the_surviving_edits():
    ch = chart_of(walk(64, pattern="LRLR"), slot="beginner")
    run = make_run(ch)
    a = best(run, "P07_accents", make_cue(run, "crash", 16 * Q))
    after_a = sig(run.chart)
    b = best(run, "P07_accents", make_cue(run, "crash", 40 * Q))
    assert sig(run.chart) != after_a and len(run.kept) == 2
    run._rebuild(run.base, run._state0, 0, [a])
    assert sig(run.chart) == after_a and run.kept == [a]
    run._rebuild(run.base, run._state0, 0, [])
    assert sig(run.chart) == sig(run.base) and run.kept == []


def test_the_final_check_takes_back_only_the_edit_that_broke_a_rule():
    ch = chart_of(walk(64, pattern="LRLR"), slot="beginner")
    run = make_run(ch)
    a = best(run, "P07_accents", make_cue(run, "crash", 16 * Q))
    after_a = sig(run.chart)
    b = best(run, "P07_accents", make_cue(run, "crash", 40 * Q))
    real = run.hard_problems
    calls = {"n": 0}

    def problems():
        calls["n"] += 1
        return ["1 new doublestep"] if calls["n"] == 1 else real()

    run.hard_problems = problems
    run._new_fault_ticks = lambda: {40 * Q}
    run.final_validation()
    assert sig(run.chart) == after_a and run.kept == [a]
    assert b.entry["accepted"] is False and b.entry["reverted"] is True
    assert run.stats["hard_check"] == {"problems_found": ["1 new doublestep"], "fell_back_to_base": False,
                                       "edits_reverted": 1}


def test_the_final_check_returns_the_base_chart_when_nothing_else_works():
    ch = chart_of(walk(64, pattern="LRLR"), slot="beginner")
    run = make_run(ch)
    best(run, "P07_accents", make_cue(run, "crash", 16 * Q))
    run.hard_problems = lambda: ["1 new doublestep"]
    run._new_fault_ticks = lambda: set()
    run.final_validation()
    assert sig(run.chart) == sig(run.base) and run.kept == []
    assert run.stats["hard_check"]["fell_back_to_base"] is True
    assert not any(e["accepted"] for e in run.edits)


def test_cancel_stops_the_loop():
    from polisher.engine import Cancelled, Run
    from polisher import config
    ch = plain_chart(48, "hard")
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 5

    run = Run(ch, rich_map(ch), config.resolve(), StubBible(), passes.build(), song_hash="t", cancel=cancel)
    with pytest.raises(Cancelled):
        run.run()


def test_every_cue_ends_with_a_status_and_rejected_cues_say_why():
    run = polished("hard")
    assert run.cues
    for c in run.cues:
        assert c["status"] in ("unmet", "applied", "rejected", "expressed", "skipped"), c
        if c["status"] == "rejected":
            assert c["reason"]
    assert any(c["status"] == "applied" for c in run.cues)
