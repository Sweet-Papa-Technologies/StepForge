"""The v0.2 calibration (first pad play test, Dec 2026): regression tests for its six fixes.

  1  jump fatigue: lower jump budgets, clear air round a jump at Hard and Challenge, and no accent
     on a chord change that has no hit under it
  2  false starts: no edit may strand a few steps before the chart begins, and the rests pass
     takes a false start out of a base chart
  3  over-editing: coverage counts for less, distance for more, weak cues are left alone
  4  crossovers: `ddr` and `sm_casual` keep the ones a chart has
  5  convergence: every round is scored on the same scale, a motif's reference is read from the
     song, and a second polish finds next to nothing
  6  `itg_tech` and `itg_stamina` act on what the DSP backend hears
"""
from __future__ import annotations

import pytest

try:
    from . import audio_synth as S
except ImportError:                                    # tests collected without a package
    import audio_synth as S
from helpers import E, Q, chart_of, empty_map, make_cue, make_run, onsets_on, plain_chart, rich_map, sections, walk
from polisher import config
from polisher.bible import load_bible
from polisher.chartmap import chart_start, intro_islands
from polisher.model import TPB, TPM
from polisher.selector import Proposal, Slot
from test_audio_detectors import run as detect

SLOTS = ("beginner", "easy", "medium", "hard", "challenge")
SX = Q // 4                                            # a 16th in ticks
BAR = 4 * Q


# ------------------------------------------------------------------------------------------------
# Fix 1: jump fatigue
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", ["sm_casual", "ddr", "itg_tech"])     # itg_tech since v0.2.1
def test_the_jump_budget_is_the_human_median(profile):
    cfg = config.resolve(profile=profile)
    view = config.BibleView(load_bible(), cfg)
    want = {"beginner": 4, "easy": 5, "medium": 7, "hard": 7.5, "challenge": 8}
    assert {s: view.for_slot(s).budget("jump", profile)["per_100_notes"] for s in SLOTS} == want


@pytest.mark.parametrize("profile", ["itg_stamina", "keyboard"])
def test_the_other_profiles_keep_the_bibles_own_jump_budget(profile):
    bible = load_bible()
    view = config.BibleView(bible, config.resolve(profile=profile))
    assert view.budget("jump", profile) == bible.budget("jump", profile)


def spacing_run(slot: str, step: int):
    """Two bars of quarters, a bar of steps `step` ticks apart, two more bars of quarters."""
    rows = walk(8) + walk(4, start=8 * Q, step=step, pattern="LRLR") + walk(8, start=12 * Q)
    return make_run(chart_of(rows, slot=slot), sets=["gate.density.state=off", "gate.budget.state=off"])


def jump_on(run, tick: int):
    """Make the step at `tick` a jump, the way the accent pass does."""
    return run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(tick)]))


def test_a_jump_keeps_clear_of_16ths_at_hard_and_of_24ths_at_challenge():
    assert config.resolve()["gates"]["hazard"]["jump_neighbour_ticks"] == {
        "beginner": 48, "easy": 48, "medium": 24, "hard": 24, "challenge": 12}
    ev = jump_on(spacing_run("hard", SX), 9 * Q)                 # a jump in the middle of a 16th run
    assert ev.gate == "hazard" and "next to a jump" in ev.reason, (ev.gate, ev.reason)
    assert jump_on(spacing_run("hard", E), 9 * Q).gates.get("hazard") == "pass"       # 8ths either side: fine
    assert jump_on(spacing_run("challenge", SX), 9 * Q).gates.get("hazard") == "pass"
    ev = jump_on(spacing_run("challenge", Q // 6), 9 * Q)        # 24ths
    assert ev.gate == "hazard" and "next to a jump" in ev.reason, (ev.gate, ev.reason)


def test_a_step_may_not_be_put_flush_against_a_jump_either():
    rows = walk(8) + [(8 * Q, "LR")] + walk(8, start=9 * Q)
    run = make_run(chart_of(rows, slot="hard"), sets=["gate.density.state=off", "gate.budget.state=off"])
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(8 * Q + SX)]))
    assert ev.gate == "hazard" and "next to a jump" in ev.reason, (ev.gate, ev.reason)
    assert run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(8 * Q + E)])).gates.get("hazard") == "pass"


def test_jump_spacing_is_judged_by_what_the_edit_adds():
    """A base chart that already has a 16th beside a jump can still be worked on there."""
    rows = walk(8) + [(8 * Q, "LR"), (8 * Q + SX, "U")] + walk(8, start=9 * Q)
    run = make_run(chart_of(rows, slot="hard"), sets=["gate.density.state=off", "gate.budget.state=off"])
    note = run.chart.notes_in(8 * Q + SX, 8 * Q + SX + 1)[0]
    moved = run.evaluate(Proposal("P14_bodyflow", None, "sway", slots=[Slot(8 * Q + SX, col=1, note_ids=(note.id,))]))
    assert moved.gates.get("hazard") == "pass", (moved.gate, moved.reason)
    worse = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(8 * Q - SX)]))
    assert worse.gate == "hazard", (worse.gate, worse.reason)


def test_from_hard_up_an_accent_does_not_clear_fast_steps_to_make_room():
    opt = config.resolve()["passes"]["P07_accents"]["clear_neighbours"]
    assert opt == {"beginner": True, "easy": True, "medium": True, "hard": False, "challenge": False}
    rows = walk(8) + walk(4, start=8 * Q, step=SX, pattern="LRLR") + walk(8, start=12 * Q)
    run = make_run(chart_of(rows, slot="hard"))
    cue = make_cue(run, "crash", 9 * Q)
    from polisher import passes
    assert passes.build()["P07_accents"].propose(run, cue) == []
    assert "right next to it" in cue["reason"]


BRIGHT = (1.0, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.3, 0.25, 0.25, 0.2, 0.2, 0.2, 0.2)


def chord_and_snare_song(bpm=120.0):
    """Twelve bars of a plain groove with three things laid over it, none on a drum: a bright
    synth stab (bar 4), one loud snare (bar 6) and a soft-edged pad chord coming in (bar 8)."""
    buf = S.buffer(S.beat_s(48, bpm) + 1.0)
    for bar in range(12):
        S.drum_bar(buf, bar, bpm, gain=0.5)
    S.add(buf, S.chord([S.midi_hz(72 + k) for k in (0, 4, 7)], 1.2, 1.0, attack_s=0.005, harmonics=BRIGHT), S.beat_s(13.5, bpm), 3.0)
    S.add(buf, S.snare(seed=7), S.beat_s(21.5, bpm), 3.0)
    S.add(buf, S.chord([S.midi_hz(60 + k) for k in (0, 3, 7, 10)], 2.0, 1.0, attack_s=0.06), S.beat_s(29.5, bpm), 3.0)
    return buf


def test_a_chord_change_with_no_hit_under_it_is_not_an_accent():
    bpm = 120.0
    buf = chord_and_snare_song(bpm)
    chord, snare = int(29.5 * TPB), int(21.5 * TPB)
    loose = detect(buf, bpm, "accents", accents={"transient_min": 0.0})["accents"]
    strict = detect(buf, bpm, "accents")["accents"]
    heard = {a["tick"]: a for a in loose}
    assert chord in heard, "without the test the chord change is an accent (the v0.1 behaviour)"
    assert heard[chord]["transient"] < 0.5 <= heard[snare]["transient"]
    # a stab with a hard edge is a hit in its own right: it stays
    assert int(13.5 * TPB) in {a["tick"] for a in strict}
    assert chord not in {a["tick"] for a in strict}
    assert (snare, "hit") in {(a["tick"], a["kind"]) for a in strict}
    assert strict and all(a["transient"] >= 0.5 for a in strict)


def test_the_crash_and_the_loud_hit_still_pass_the_transient_test():
    from test_audio_detectors import BAR as ABAR, drum_song
    bpm = 125.0
    buf = drum_song(bpm)
    S.add(buf, S.snare(seed=7), S.beat_s(9.5, bpm), 3.0)
    kinds = {(a["tick"], a["kind"]) for a in detect(buf, bpm, "accents")["accents"]}
    assert (4 * ABAR, "crash") in kinds and (int(9.5 * TPB), "hit") in kinds


# ------------------------------------------------------------------------------------------------
# Fix 2: false starts ("orphan islands")
# ------------------------------------------------------------------------------------------------
def late_chart(lead, start_bar=4, bars=12, slot="hard"):
    """`lead` rows, then nothing until the chart begins at `start_bar` (120 BPM: a bar is 2 s)."""
    return chart_of(list(lead) + walk(4 * bars, start=start_bar * BAR), slot=slot)


def test_an_island_is_a_few_steps_then_seconds_of_nothing_before_the_chart_begins():
    rows = late_chart([(0, "L"), (Q, "R")]).rows()
    (isl,) = intro_islands(rows)
    assert isl["ticks"] == [0, Q] and isl["end_tick"] == 4 * BAR and isl["gap_s"] == 7.5
    assert chart_start(rows) == 4 * BAR
    assert intro_islands(rows, clean=True) == [isl]
    # four rows are a cluster, not an island; four rows within two measures are where the chart begins
    assert intro_islands(late_chart([(0, "L"), (BAR, "R"), (2 * BAR, "L"), (3 * BAR, "R")], start_bar=8).rows()) == []
    assert chart_start(late_chart(walk(4)).rows()) == 0
    # a short gap is a rest, not a false start: under 3.5 s and under two measures
    assert intro_islands(late_chart([(0, "L")], start_bar=1).rows()) == []
    assert intro_islands(chart_of(walk(32)).rows()) == []


def test_the_two_readings_of_the_island_rule():
    # 3.75 s of nothing: no edit may make this (3.5 s), but the rests pass leaves it (4.0 s)
    rows = chart_of([(0, "L")] + walk(32, start=7 * Q + E)).rows()
    assert len(intro_islands(rows)) == 1 and intro_islands(rows, clean=True) == []
    # a false start past the opening 20 s is not cleaned up
    rows = late_chart([(13 * BAR, "L")], start_bar=18).rows()
    assert len(intro_islands(rows)) == 1 and intro_islands(rows, clean=True) == []
    # a hold that rings for half the gap bridges it for the clean-up; the guard still counts the
    # empty stretch after the hold (3.5 s here), and a hold that leaves under 3.5 s is no island
    rows = late_chart([(0, "L"), (Q, [("R", "hold", 8 * Q)])]).rows()
    assert len(intro_islands(rows)) == 1 and intro_islands(rows, clean=True) == []
    assert intro_islands(late_chart([(0, "L"), (Q, [("R", "hold", 12 * Q)])]).rows()) == []


PAD_ALWAYS = "[mine_spacing, no_step_next_to_jump, no_long_jack, no_fatigue_jack, snap_consistency, anti_orphan_island]"
KEY_ALWAYS = "[mine_spacing, no_long_jack, snap_consistency, anti_orphan_island]"
# the hazard list as it was before v0.2.1 added `no_lead_in`, per profile
NO_LEAD_IN_RULE = {p: [f"gates.hazard.always={KEY_ALWAYS if p == 'keyboard' else PAD_ALWAYS}"]
                   for p in (None, "ddr", "itg_tech", "itg_stamina", "keyboard")}


def island_run(lead=(), start_bar=8, slot="hard", sets_extra=(), **kw):
    """The density gate and the section edit budget are out of the way, so the hazard gate is reached."""
    return make_run(late_chart(lead, start_bar=start_bar, slot=slot),
                    sets=["gate.density.state=off", "limits.edit_budget_min_notes=12"] + list(sets_extra), **kw)


@pytest.mark.parametrize("profile", [None, "ddr", "itg_tech", "itg_stamina", "keyboard"])
def test_no_edit_may_strand_steps_before_the_chart_begins(profile):
    run = island_run(profile=profile)
    for prop in (Proposal("P07_accents", None, "jump", slots=[Slot(0, n=2)]),
                 Proposal("P05_holds", None, "hold", slots=[Slot(BAR, type="hold", length_ticks=2 * Q)]),
                 Proposal("P08_repeats", None, "jack", slots=[Slot(2 * BAR), Slot(2 * BAR + Q)])):
        ev = run.evaluate(prop)
        assert ev.gate == "hazard" and "stranded before the chart begins" in ev.reason, (prop.pass_id, ev.gate, ev.reason)
    # a pickup into the chart is not an island, and neither is a phrase of its own. v0.2 let both
    # through; since v0.2.1 nothing at all is written before the base chart's first note
    # (test_v021.py), so they are refused, but not as islands
    for prop in (Proposal("P03_density", None, "step", slots=[Slot(8 * BAR - Q)]),
                 Proposal("P12_motifs", None, "consistency", slots=[Slot(2 * BAR + k * Q) for k in range(4)])):
        ev = run.evaluate(prop)
        assert ev.gate == "hazard" and "before the base chart's first note" in ev.reason
    v02 = island_run(profile=profile, sets_extra=NO_LEAD_IN_RULE[profile])
    for prop in (Proposal("P03_density", None, "step", slots=[Slot(8 * BAR - Q)]),
                 Proposal("P12_motifs", None, "consistency", slots=[Slot(2 * BAR + k * Q) for k in range(4)])):
        assert v02.evaluate(prop).gates.get("hazard") == "pass"


def test_no_edit_may_add_to_an_island_the_base_chart_has():
    run = island_run([(0, "L"), (Q, "R"), (2 * Q, "L")])
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(3 * Q)]))      # would make it four rows
    assert ev.gate == "hazard" and "adds to a few steps stranded" in ev.reason, (ev.gate, ev.reason)
    two = island_run([(0, "L")])
    ev = two.evaluate(Proposal("P08_repeats", None, "jack", slots=[Slot(Q)]))
    assert ev.gate == "hazard", (ev.gate, ev.reason)


def test_no_edit_may_thin_the_opening_down_to_an_island():
    # five rows, then eight seconds of nothing: taking two out would leave a false start
    lead = [(k * Q, "LDUR"[k % 4]) for k in range(5)]
    run = island_run(lead, start_bar=6)
    gone = [n.id for n in run.chart.notes_in(3 * Q, 5 * Q)]
    ev = run.evaluate(Proposal("P03_density", None, "waves", removes=gone))
    assert ev.gate == "hazard" and "stranded before the chart begins" in ev.reason, (ev.gate, ev.reason)


def test_the_guard_measures_from_where_the_base_chart_began():
    """A phrase written early does not make the islands after it fair game."""
    run = island_run([(2 * BAR, "L")], start_bar=8)
    both = Proposal("P12_motifs", None, "consistency",
                    slots=[Slot(k * Q) for k in range(4)] + [Slot(2 * BAR + Q)])
    ev = run.evaluate(both)
    assert ev.gate == "hazard" and "adds to a few steps stranded" in ev.reason, (ev.gate, ev.reason)


@pytest.mark.parametrize("slot", ["easy", "hard"])
def test_the_rests_pass_takes_a_false_start_out_of_a_base_chart(slot):
    ch = late_chart([(0, "L"), (Q, "R")], start_bar=4, bars=24, slot=slot)     # on the beat: protected at Easy
    m = empty_map(ch, sections=sections(28, 4), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    run = make_run(ch, m)
    cues = [c for c in run.cues if c["type"] == "intro_island"]
    assert len(cues) == 1 and cues[0]["pass"] == "P01_rests" and cues[0]["status"] == "unmet"
    base_score = run.score
    out = run.run()
    assert out.cm.rows[0].tick == 4 * BAR
    took = [e for e in out.edits if e["accepted"] and e["pass"] == "P01_rests"]
    assert len(took) == 1 and "false start" in took[0]["note"]
    assert out.score > base_score                              # an island left in costs the score
    assert out.terms["chart_problems"] < out.base_terms["chart_problems"]


def test_a_false_start_a_hold_bridges_or_one_past_the_opening_stays():
    bridged = late_chart([(0, "L"), (Q, [("R", "hold", 8 * Q)])], start_bar=4, bars=24)
    late = late_chart([(13 * BAR, "L")], start_bar=18, bars=24)
    for ch in (bridged, late):
        m = empty_map(ch, sections=sections(44, 4), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
        run = make_run(ch, m)
        assert not [c for c in run.cues if c["type"] == "intro_island"]
        first = run.cm.rows[0].tick
        assert run.run().cm.rows[0].tick == first


def test_the_clean_up_can_be_switched_off():
    ch = late_chart([(0, "L"), (Q, "R")], start_bar=4, bars=24)
    m = empty_map(ch, sections=sections(28, 4), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    out = make_run(ch, m, sets=["pass.P01_rests.clear_intro_islands=false"]).run()
    assert out.cm.rows[0].tick == 0


@pytest.mark.parametrize("slot", SLOTS)
def test_a_polish_never_leaves_an_island_the_base_chart_did_not_have(slot):
    """Additive passes are handed cues in an empty intro: a crash, a sustain, a motif."""
    ch = late_chart([], start_bar=8, bars=40, slot=slot)
    m = rich_map(ch, 3)
    g = ch.grid
    m["accents"] += [{"tick": t, "kind": "crash", "strength": 1.0, "confidence": 0.9, "backend": "dsp"} for t in (0, 3 * BAR)]
    m["sustains"] += [{"start_tick": BAR, "end_tick": BAR + 4 * Q, "layer": "mid", "pitch": None, "strength": 1.0,
                       "confidence": 0.9, "backend": "dsp"}]
    m["onsets"] += [{"tick": t, "time_s": float(g.time(t)), "band": "mid", "strength": 1.0, "snap_error_s": 0.0,
                     "confidence": 0.9, "backend": "dsp"} for t in (0, BAR, 3 * BAR)]
    run = make_run(ch, m)
    rule = run.bible.tolerance("intro_island")
    out = run.run()
    assert intro_islands(out.cm.rows, rule, before_tick=run.intro_anchor) == []
    assert [e for e in out.edits if not e["accepted"] and "stranded" in (e.get("reject_reason") or "")], \
        "the test is only worth something when an early note was proposed"


# ------------------------------------------------------------------------------------------------
# Fix 3: over-editing
# ------------------------------------------------------------------------------------------------
V01 = {"weights": {"coverage": 3.0, "chart_problems": 3.0, "distance": 0.15},
       "cues": {"strength_floor": {"beginner": 0.75, "easy": 0.6, "medium": 0.4, "hard": 0.2, "challenge": 0.0}}}


def test_the_v02_weights_and_floors():
    """v0.2 set coverage 1.3, distance 0.40 and floors of 0.80 to 0.20. v0.2.1 keeps the coverage
    weight and takes the distance weight and the floors of the what-if run that edited human charts
    least (test_v021.py pins those)."""
    cfg = config.resolve()
    assert cfg["weights"]["coverage"] == 1.3 and cfg["weights"]["distance"] >= 0.40
    v02 = {"beginner": 0.80, "easy": 0.65, "medium": 0.50, "hard": 0.35, "challenge": 0.20}
    assert all(cfg["cues"]["strength_floor"][s] >= v02[s] for s in v02)


V01_WEIGHTS = {"weights": V01["weights"]}


def test_a_middling_cue_no_longer_pays_for_rewriting_a_bar():
    """One cue of middling weight on a sheet of ten strong ones, and an edit that expresses it but
    moves six other steps on the way. Coverage against distance: worth it at 3.0 and 0.15, not at
    1.3 and 0.40. (An edit that touches one note for the same cue still pays at both.)"""
    def trade(wide: bool, **over):
        ch = chart_of(walk(64, pattern="LDUR"), slot="medium")
        run = make_run(ch, sets=["gate.hazard.state=off", "gate.budget.state=off"], **over)
        for k in range(10):
            make_cue(run, "accent", (4 + 4 * k) * Q + 2 * Q, strength=0.9, confidence=0.9)
        cue = make_cue(run, "accent", 8 * Q, strength=0.35, confidence=0.6)
        slots = [Slot(8 * Q)]
        if wide:
            for n in run.chart.notes_in(9 * Q, 15 * Q):
                slots.append(Slot(n.tick, col=(n.column + 2) % 4, note_ids=(n.id,)))
        ev = run.evaluate(Proposal("P07_accents", cue["id"], "jump", slots=slots), cue)
        assert ev.terms["coverage"] > 0 and ev.terms["distance"] == pytest.approx((7 if wide else 1) / 64)
        w = run.scorer.w
        return w["coverage"] * ev.terms["coverage"] - w["distance"] * ev.terms["distance"]
    assert trade(True, **V01_WEIGHTS) > 0 > trade(True)
    assert trade(False) > 0 and trade(False, **V01_WEIGHTS) > 0


def test_a_weak_cue_is_left_alone_at_medium():
    ch = plain_chart(16, "medium")
    m = empty_map(ch, sections=sections(16), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    m["sustains"] = [{"start_tick": b * BAR, "end_tick": b * BAR + 4 * Q, "layer": "mid", "pitch": None,
                      "strength": s, "confidence": 0.9, "backend": "dsp"}
                     for b, s in ((1, 0.1), (3, 0.25), (6, 0.4), (9, 0.6), (11, 0.8), (14, 1.0))]
    run = make_run(ch, m)
    by_tick = {c["start_tick"]: c for c in run.cues if c["type"] == "sustain"}
    assert by_tick[BAR]["status"] == "skipped" and "strength floor" in by_tick[BAR]["reason"]
    assert by_tick[14 * BAR]["status"] != "skipped"
    in_play = sum(c["status"] != "skipped" for c in by_tick.values())
    old = make_run(ch, m, **V01)
    assert in_play < sum(c["status"] != "skipped" for c in old.cues if c["type"] == "sustain")


# ------------------------------------------------------------------------------------------------
# Fix 4: crossovers
# ------------------------------------------------------------------------------------------------
ALL_RISKY = ["crossover", "doublestep", "doublestep_marked", "footswitch", "sideswitch", "spin", "facing_away",
             "side_leave"]


@pytest.mark.parametrize("profile,cost", [("ddr", 1.5), ("sm_casual", 2.2)])
def test_a_crossover_alone_is_not_a_guess_from_medium_up(profile, cost):
    cfg = config.resolve(profile=profile)
    assert cfg["footing"]["costs"]["crossover"] == cost and cfg["footing"]["costs"]["crossover_fast"] == 4.0
    for slot in ("beginner", "easy"):
        assert config.ambiguity_for(cfg, slot)["risky"] == ALL_RISKY
    for slot in ("medium", "hard", "challenge"):
        risky = config.ambiguity_for(cfg, slot)["risky"]
        assert "crossover" not in risky and set(risky) == set(ALL_RISKY) - {"crossover"}
    run = make_run(chart_of(walk(8), slot="hard"), profile=profile, bible=load_bible())
    assert "crossover" not in run.amb["risky"] and run.model.c["crossover"] == cost
    assert "crossover" in make_run(chart_of(walk(8), slot="easy"), profile=profile).amb["risky"]
    # a crossover that is not resolved, and a doublestep nobody marked, are still hard faults
    assert {"doublestep", "spin", "facing_away"} <= set(run.model.hard)


@pytest.mark.parametrize("profile", ["itg_tech", "itg_stamina"])
def test_the_itg_profiles_read_crossovers_as_before(profile):
    cfg = config.resolve(profile=profile)
    assert config.ambiguity_for(cfg, "hard")["risky"] == ALL_RISKY
    assert cfg["footing"]["costs"]["crossover"] == 5.0


def crossover_chart(slot="hard"):
    """Quarter notes. Every other bar walks L D R D: the left foot crosses over to the right panel
    and comes back, slowly."""
    rows, t = [], 0
    for bar in range(16):
        for c in ("LDRD" if bar % 2 else "LRLR"):
            rows.append((t, c))
            t += Q
    return chart_of(rows, slot=slot)


@pytest.mark.parametrize("profile,cost", [("ddr", 1.5), ("sm_casual", 2.2)])
def test_a_slow_crossover_costs_the_feet_less_than_a_jack(profile, cost):
    """Sixteen slow crossovers: the chart's flow cost falls by the price difference for each."""
    def flow(**over):
        run = make_run(crossover_chart("hard"), profile=profile, bible=load_bible(), **over)
        return run.analysis.cost, run.analysis.counts().get("crossover", 0), len(run.analysis.faults)
    new, n, faults = flow()
    old, n_old, _ = flow(footing={"costs": {"crossover": 5.0}})
    assert n == n_old >= 8 and faults == 0
    assert old - new == pytest.approx((5.0 - cost) * n, rel=0.05)


def test_ddr_keeps_body_flow_at_full():
    assert config.resolve(profile="ddr")["passes"]["P14_bodyflow"] == \
        dict(config.resolve(profile="ddr")["passes"]["P14_bodyflow"], state="on", strength="full")


@pytest.mark.parametrize("profile", ["ddr", "sm_casual"])
def test_a_polish_keeps_the_crossovers_of_a_clean_chart(profile):
    ch = crossover_chart("hard")
    m = empty_map(ch, sections=sections(16, 4), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    run = make_run(ch, m, profile=profile, bible=load_bible())
    before = run.analysis.counts().get("crossover", 0)
    assert before >= 8 and not [c for c in run.cues if c["type"] == "flow_fault"]
    out = run.run()
    assert out.analysis.counts().get("crossover", 0) >= before


# ------------------------------------------------------------------------------------------------
# Fix 5: convergence
# ------------------------------------------------------------------------------------------------
def test_coverage_counts_the_songs_cues_only_and_its_total_never_moves():
    ch = plain_chart(48, "hard")
    run = make_run(ch, rich_map(ch, 3))
    total = run.base_terms["_cov_total"]
    song_cues = [c for c in run.cues if c["status"] != "skipped" and c["type"] not in
                 ("flow_fault", "overstep", "blandness", "budget_overrun", "intro_island")]
    assert total == pytest.approx(sum(c["strength"] * c["confidence"] + 0.02 for c in song_cues))
    assert any(c["type"] == "overstep" for c in run.cues), "the chart has problems of its own to price"
    assert run.base_terms["chart_problems"] > 0
    out = run.run()
    assert out.terms["_cov_total"] == total
    assert out.terms["chart_problems"] < out.base_terms["chart_problems"]
    assert "chart_problems" in config.resolve()["weights"]


@pytest.mark.parametrize("slot", ["easy", "hard"])
def test_a_polished_chart_scores_the_same_read_fresh(slot):
    """Round scores compare with each other because nothing in them hangs on a list rebuilt between
    rounds: reading the finished chart as a new base gives the same terms (distance apart, which
    is measured from the base)."""
    ch = plain_chart(48, slot)
    out = make_run(ch, rich_map(ch, 3)).run()
    fresh = make_run(out.chart, rich_map(ch, 3))
    for term, value in out.terms.items():
        if term not in ("distance", "_cov_got"):
            assert fresh.base_terms[term] == pytest.approx(value, abs=1e-9), term
    assert fresh.base_terms["_cov_got"] == pytest.approx(out.terms["_cov_got"], abs=1e-9)
    assert fresh.base_score == pytest.approx(out.score + out.scorer.w["distance"] * out.terms["distance"], abs=1e-9)


def test_every_round_scores_at_least_as_high_as_the_one_before():
    for slot in ("medium", "challenge"):
        ch = plain_chart(48, slot)
        out = make_run(ch, rich_map(ch, 4)).run()
        scores = [out.base_score] + [r["score"] for r in out.stats["rounds"]]
        assert all(b >= a - 1e-4 for a, b in zip(scores, scores[1:])), scores


def motif_reference(chart):
    m = rich_map(chart, 3)
    run = make_run(chart, m)
    return {c["start_tick"]: c["data"]["reference"] for c in run.cues if c["type"] == "motif"}


def test_a_motifs_reference_is_read_from_the_song_not_the_chart():
    a, b = plain_chart(48, "hard", seed=5), plain_chart(48, "hard", seed=11)
    refs = motif_reference(a)
    assert refs and refs == motif_reference(b)
    polished = make_run(a, rich_map(a, 3)).run().chart
    assert motif_reference(polished) == refs


def test_the_clearest_occurrence_is_the_reference_and_the_earliest_on_a_tie():
    ch = plain_chart(48, "hard")
    m = empty_map(ch, sections=sections(48))
    occ = [8 * BAR, 16 * BAR, 24 * BAR]
    m["motifs"] = [{"id": "M0", "bars": 2, "occurrences": occ, "signature": "x", "layer": "mid", "strength": 0.8,
                    "confidence": 0.8, "backend": "dsp"}]
    figure = (0, Q, Q + E, 2 * Q, 3 * Q + E, 4 * Q, 6 * Q)
    m["onsets"] = [o for start, s in zip(occ, (0.5, 0.9, 0.9)) for o in onsets_on(ch, [start + t for t in figure], strength=s)]
    refs = {c["data"]["reference"] for c in make_run(ch, m).cues if c["type"] == "motif"}
    assert refs == {16 * BAR}


def generated_chart(m: dict, n_bars: int, slot: str):
    """A chart of the kind the generator writes for this song map: a step on every beat with a
    sound on it (every second one at Beginner), and on the off-beat sounds too from Hard up."""
    heard = {o["tick"] for o in m["onsets"]}
    rows, last, k = [], "L", 0
    for beat in range(n_bars * 4):
        for off in ((0, E) if slot in ("hard", "challenge") else (0,)):
            t = beat * Q + off
            if t in heard and not (slot == "beginner" and beat % 2):
                last = "LDUR"[("LDUR".index(last) + (1, 2, 3, 1, 2)[k % 5]) % 4]
                rows.append((t, last))
                k += 1
    return chart_of(rows, slot=slot)


def second_polish(sets=()) -> tuple:
    first = second = 0
    for slot in SLOTS:
        for seed in (3, 4, 5):
            m = rich_map(plain_chart(48, slot), seed)
            run = make_run(generated_chart(m, 48, slot), m, sets=list(sets)).run()
            again = make_run(run.chart, m, sets=list(sets)).run()
            first += len(run.kept)
            second += len(again.kept)
    return first, second


def test_a_second_polish_changes_under_five_percent():
    """The play-test target: polishing a polished chart keeps under 5 % of the edits the first
    polish kept, summed over the five difficulties and three songs.

    The section edit budget is lifted here. It is a ration for one run (a share of what the run
    was handed), so a second run is handed a fresh one and spends it on what the first run was
    refused; that is the budget working, not the loop failing to settle, and the next test puts a
    number on it."""
    first, second = second_polish(["limits.edit_budget=1.0"])
    assert first >= 200, first
    assert second < 0.05 * first, (first, second)


def test_with_the_edit_budget_on_a_second_polish_spends_a_fresh_ration():
    first, second = second_polish()
    assert second < 0.30 * first, (first, second)
    run_first, _ = second_polish(["limits.edit_budget=1.0"])
    assert first < run_first                                   # the budget did hold the first run back


# ------------------------------------------------------------------------------------------------
# Fix 6: itg_tech and itg_stamina on the DSP backend
# ------------------------------------------------------------------------------------------------
def drum(ch, tick, kind="snare", strength=0.8, confidence=0.42, backend="dsp"):
    return {"tick": tick, "time_s": float(ch.grid.time(tick)), "kind": kind, "strength": strength,
            "snap_error_s": 0.0, "confidence": confidence, "backend": backend}


NO_DSP_FLOORS = {"gates": {"confidence": {"dsp_floors": {"tech_spot": 0.5, "drum_roll": 0.5}}}}


def tech_song(slot="hard", backend="dsp"):
    """8ths. In bars 2, 4 and 6 the same snare twice, an 8th apart, with room either side, heard
    by the drum reading at 0.42."""
    ch = chart_of(walk(32, step=E, pattern="LDUR"), slot=slot)
    m = empty_map(ch, sections=sections(8, 8, energies=[0.8]), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    m["energy"]["per_beat"] = [0.8] * 32
    for bar in (2, 4, 6):
        m["drums"] += [drum(ch, bar * BAR + Q, backend=backend), drum(ch, bar * BAR + Q + E, backend=backend)]
    return ch, m


def test_the_itg_profiles_take_dsp_tech_and_roll_cues_at_038():
    # v0.2.1 takes the tech-spot floor of itg_tech down to 0.33 (test_v021.py); the rest is as v0.2 set it
    assert config.resolve(profile="itg_stamina")["gates"]["confidence"]["dsp_floors"] == {"tech_spot": 0.38, "drum_roll": 0.38}
    assert config.resolve(profile="itg_tech")["gates"]["confidence"]["dsp_floors"]["drum_roll"] == 0.38
    assert config.resolve()["gates"]["confidence"]["dsp_floors"] == {}
    ch, m = tech_song()
    run = make_run(ch, m, profile="itg_tech")
    spots = [c for c in run.cues if c["type"] == "tech_spot"]
    assert len(spots) == 3 and all(c["confidence"] == 0.42 for c in spots)
    assert not any("confidence" in (c["reason"] or "") for c in spots)
    # at the general floor they are dropped (v0.1), and so is a cue under 0.38
    old = make_run(ch, m, profile="itg_tech", **NO_DSP_FLOORS)
    assert all(c["status"] == "skipped" and "confidence" in c["reason"] for c in old.cues if c["type"] == "tech_spot")
    ch2, m2 = tech_song()
    for d in m2["drums"]:
        d["confidence"] = 0.3
    low = make_run(ch2, m2, profile="itg_tech")
    assert all(c["status"] == "skipped" for c in low.cues if c["type"] == "tech_spot")


def test_the_lower_floor_is_for_the_dsp_backend_only():
    ch, m = tech_song(backend="demucs")
    run = make_run(ch, m, profile="itg_tech")
    assert all(c["status"] == "skipped" and "confidence" in c["reason"] for c in run.cues if c["type"] == "tech_spot")


def test_itg_tech_writes_a_marked_switch_on_a_dsp_cue():
    ch, m = tech_song()
    out = make_run(ch, m, profile="itg_tech").run()
    assert out.stats["passes"]["P15_tech"]["accepted"] >= 1
    assert any(e.kind.endswith("switch_marked") for e in out.analysis.events)
    old = make_run(ch, m, profile="itg_tech", **NO_DSP_FLOORS).run()
    assert old.stats.get("passes", {}).get("P15_tech", {}).get("accepted", 0) == 0


def test_the_confidence_gate_uses_the_same_floor():
    ch, m = tech_song()
    run = make_run(ch, m, profile="itg_tech")
    from polisher import passes
    tech = passes.build()["P15_tech"]
    cue = next(c for c in run.cues if c["type"] == "tech_spot" and c["status"] != "skipped")
    t1, t2 = cue["data"]["ticks"]
    ev = run.evaluate(tech.propose(run, cue)[0], cue)
    assert ev.gates.get("confidence") == "pass"
    old = make_run(ch, m, profile="itg_tech", **NO_DSP_FLOORS)
    cue2 = make_cue(old, "tech_spot", t1, t2 + 1, confidence=0.42, ticks=[t1, t2], kind="footswitch")
    ev2 = old.evaluate(tech.propose(old, cue2)[0], cue2)
    assert ev2.gate == "confidence" and "under 0.50" in ev2.reason


def stream_song(slot="hard"):
    """8ths with a bar of 16ths already in it (bar 0, so the chart's own peak rate leaves the
    meter ceiling room), and two bars of steady 16th percussion in a loud section."""
    rows = walk(4, step=SX, pattern="LDUR") + walk(28, start=4 * Q, step=E, pattern="LDUR")
    ch = chart_of(rows, slot=slot)
    m = empty_map(ch, sections=sections(8, 8, energies=[0.9]), onsets=onsets_on(ch, range(0, 32 * Q, SX)))
    m["energy"]["per_beat"] = [0.9] * 32
    for bar in (2, 5):
        m["drums"] += [drum(ch, bar * BAR + k * SX, "hat", 0.6, 0.6) for k in range(16)]
    return ch, m


@pytest.mark.parametrize("profile", ["itg_stamina", "itg_tech"])
def test_streams_are_for_hard_and_challenge_with_room_to_unwind(profile):
    cfg = config.resolve(profile=profile)
    assert cfg["passes"]["P11_streams"]["min_slot"] == "hard"
    assert cfg["passes"]["P11_streams"]["window_margin_notes"] == 4 and cfg["loop"]["window_margin_notes"] == 2
    assert config.resolve()["passes"]["P11_streams"]["min_slot"] == "hard"
    ch, m = stream_song("medium")
    run = make_run(ch, m, profile=profile)
    drive = [c for c in run.cues if c["type"] == "drive"]
    from polisher import passes
    assert drive and all(passes.build()["P11_streams"].propose(run, c) == [] for c in drive)


def test_a_pass_may_carry_its_own_margin_to_the_selector():
    ch, m = stream_song()
    run = make_run(ch, m, profile="itg_stamina")
    cue = next(c for c in run.cues if c["type"] == "drive" and c["status"] != "skipped")
    from polisher import passes
    prop = passes.build()["P11_streams"].propose(run, cue)[-1]
    assert prop.margin_notes is None
    run.evaluate(prop, cue)
    assert prop.margin_notes == 4
    other = Proposal("P03_density", None, "step", slots=[Slot(Q + E // 2)])
    run.evaluate(other)
    assert other.margin_notes is None                          # every other pass keeps the loop's 2
    with pytest.raises(Exception):
        config.resolve(config={"passes": {"P11_streams": {"window_margin": 4}}})


@pytest.mark.parametrize("profile", ["itg_stamina", "itg_tech"])
def test_the_itg_profiles_write_a_16th_stream_on_driving_percussion(profile):
    ch, m = stream_song()
    out = make_run(ch, m, profile=profile).run()
    assert out.stats["passes"]["P11_streams"]["accepted"] >= 1
    filled = [b for b in (2, 5) if sum(b * BAR <= r.tick < (b + 1) * BAR for r in out.cm.rows) >= 14]
    assert filled, "a bar of 16ths was written"
    assert len(out.analysis.faults) <= len(out.base_analysis.faults)



def test_the_meter_ceiling_still_stops_a_stream_the_chart_has_no_room_for():
    """A bar of 16ths in a chart of plain 8ths raises the 4-second peak rate by half, which is
    more than one meter. On the play-test songs this, not footing, is what stops most streams."""
    ch = chart_of(walk(32, step=E, pattern="LDUR"), slot="hard")
    _, m = stream_song()
    out = make_run(ch, m, profile="itg_stamina").run()
    st = out.stats["passes"]["P11_streams"]
    assert st["accepted"] == 0 and st["reasons"].get("difficulty", 0) >= 1


def test_known_drum_hits_are_heard_above_the_general_floor():
    """The DSP drum reading is not scaled low: on a synthetic full mix, where every kick and snare
    is known, the typical one is well over 0.5. Real mixes run lower (about half the snares of
    the play-test songs are under 0.5), which is what the per-cue floors are for."""
    import numpy as np
    got = S.demo_song(150.0)
    buf = got[0] if isinstance(got, tuple) else got
    drums = detect(buf, 150.0, "drums")["drums"]
    for kind in ("kick", "snare"):
        conf = [d["confidence"] for d in drums if d["kind"] == kind and d["backend"] == "dsp"]
        assert len(conf) >= 10 and float(np.median(conf)) >= 0.6, (kind, len(conf))
