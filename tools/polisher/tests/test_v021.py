"""v0.2.1 (the live pad play test of the v0.2 packs, Dec 2026): regression tests.

  1  a hop on one leg: while one foot is pinned on a hold, the free foot going from one panel to
     another in under 0.28 s is a `doublestep` hard fault, not a cheap walk; `P03_density` writes
     no quick taps under a hold and nothing before the base chart's first note; `P05_holds` offers
     a hold that ends before such a pair
  2  jacks nobody asked for: no edit adds a jack faster than 0.28 s, and none adds one faster than
     0.45 s unless a repeated sound asks for it (taking Y out of X-Y-X re-panels a neighbour or is
     refused); `P08_repeats` writes no jack under 0.28 s; `P02_layer` leaves steps that sit on a
     sung note and takes out 5% of a chart at most
  3  the last measures: an isolated two- or three-note 16th stumble with no drum fill under it is
     cleaned up, and a tap on a panel of the jump just landed (under 0.28 s) is a hard fault
  4  the promoted settings: floors and distance weight of the run that edited human charts least,
     the human-median jump budget in `itg_tech`, tech cues the DSP hears from 0.33 and a tech pass
     that may write the missing step, and the `itg_stamina` meter ceiling of 2.5
  5  what the higher distance weight and the two new hard faults needed from the loop: a repair
     that removes a hard fault is kept whatever the score says, and the final check does not send
     a chart back to its base because one awkward spot is read as another kind of fault
"""
from __future__ import annotations

import pytest

from types import SimpleNamespace

from helpers import E, Q, S, chart_of, empty_map, make_cue, make_run, onsets_on, sections, walk
from polisher import __version__, config, passes
from polisher.bible import load_bible
from polisher.footmodel import REPEAT_KINDS, analyze, make_model
from polisher.metrics import bible_metrics
from polisher.model import TPM
from polisher.selector import Proposal, Slot
from test_v02 import late_chart, stream_song, tech_song

BAR = TPM
P = passes.build()
SLOTS = ("beginner", "easy", "medium", "hard", "challenge")
PAD = ("sm_casual", "ddr", "itg_tech", "itg_stamina")
# the edit budget, the density gate and the pattern budgets out of the way, so the gate under test is reached
FREE = ["limits.edit_budget=1.0", "gate.density.state=off", "gate.budget.state=off"]


def read(rows, profile=None, bpm=120.0, slot="hard"):
    cfg = config.resolve(profile=profile)
    ch = chart_of(rows, slot=slot, bpm=bpm)
    return analyze(ch, make_model(cfg["footing"]), cfg["ambiguity"])


def kinds(an) -> list:
    return sorted(e.kind for e in an.events)


def faults(an) -> list:
    return [(f.tick, f.kind) for f in an.faults]


def quick_jacks(events, limit_s: float) -> list:
    return [e.tick for e in events if e.kind == "jack" and e.dt_s < limit_s]


def test_this_is_v021():
    assert __version__ == "0.3.2" and load_bible().version == "0.3.0"


# ------------------------------------------------------------------------------------------------
# 1. The hop on one leg under a hold
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", PAD)
def test_a_quick_hop_under_a_hold_is_a_doublestep_hard_fault(profile):
    """The play-test case: the right foot is on a hold from tick 372, and the left goes Up at 408
    and Left at 432, 0.20 s apart at 150 BPM."""
    an = read([(0, "L"), (Q, "D"), (372, [("R", "hold", 144)]), (408, "U"), (432, "L"), (576, "R"), (624, "L")],
              profile=profile, bpm=150)
    assert faults(an) == [(432, "doublestep")]
    hop = [e for e in an.events if e.kind == "doublestep"][0]
    assert hop.foot == "L" and round(hop.dt_s, 2) == 0.20


def test_the_same_two_steps_taken_slowly_are_a_walk():
    # quarters at 120 BPM are 0.5 s apart; 8ths at 100 BPM are 0.30 s apart, just over the line
    assert read([(0, [("R", "hold", 4 * Q)]), (Q, "U"), (2 * Q, "L"), (3 * Q, "D"), (5 * Q, "R")]).events == []
    assert read([(0, [("R", "hold", 4 * Q)]), (Q, "U"), (Q + E, "L"), (5 * Q, "R")], bpm=100).events == []
    # ... and 8ths at 120 BPM are 0.25 s apart, under it
    assert faults(read([(0, [("R", "hold", 4 * Q)]), (Q, "U"), (Q + E, "L"), (5 * Q, "R")])) == [(Q + E, "doublestep")]


def test_the_same_panel_twice_under_a_hold_is_a_jack_not_a_hop():
    an = read([(0, [("R", "hold", 4 * Q)]), (Q, "U"), (Q + E, "U"), (5 * Q, "R")])
    assert kinds(an) == ["jack"] and an.faults == []


def test_the_line_is_the_profiles_to_move():
    cfg = config.resolve()
    assert cfg["footing"]["costs"]["hold_walk_min_s"] == 0.28
    assert "doublestep" in cfg["footing"]["hard_faults"]
    off = config.resolve(sets=["footing.costs.hold_walk_min_s=0"])
    ch = chart_of([(0, [("R", "hold", 4 * Q)]), (Q, "U"), (Q + E, "L"), (5 * Q, "R")])
    assert analyze(ch, make_model(off["footing"]), off["ambiguity"]).faults == []


def test_hands_on_a_keyboard_do_not_hop():
    an = read([(0, [("R", "hold", 4 * Q)]), (Q, "U"), (Q + E, "L"), (5 * Q, "R")], profile="keyboard")
    assert an.faults == []


def hold_chart(slot="hard"):
    """Two bars of quarters, a bar-long hold on the right with one step under it, two more bars."""
    return chart_of(walk(8) + [(8 * Q, [("R", "hold", 4 * Q)]), (9 * Q, "U")] + walk(8, start=13 * Q), slot=slot)


def test_no_edit_may_write_a_hop_under_a_hold():
    run = make_run(hold_chart(), sets=FREE)
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(9 * Q + E, col=0)]))     # Up, then Left, 0.25 s
    assert ev.gate == "hard" and "doublestep" in ev.reason
    # left to the selector the step lands on the same panel, which is a jack that fast, and is refused too
    ev = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(9 * Q + E)]))
    assert ev.reason is not None
    # a step half a second on is a walk
    ok = run.evaluate(Proposal("P03_density", None, "step", slots=[Slot(10 * Q, col=0)]))
    assert ok.reason is None


def density_bar(sets=()):
    """Bar 4 holds a hold on the left for most of the bar and one step under it, on beat 3. Every
    16th of the song has a sound, so the density pass has all of them to choose from."""
    rows = walk(16) + [(4 * BAR, [("L", "hold", 3 * Q + E)]), (4 * BAR + 2 * Q, "R")] + walk(12, start=5 * BAR)
    ch = chart_of(sorted(rows), slot="hard", meter=6)
    run = make_run(ch, empty_map(ch, onsets=onsets_on(ch, range(0, 8 * BAR, S))), sets=list(sets))
    cue = make_cue(run, "energy_level", 4 * BAR, 5 * BAR, band=[6, 9], bar=4, section=0, direction="thicken", energy=0.9)
    return run, P["P03_density"].propose(run, cue)


def test_the_density_pass_writes_no_quick_taps_under_a_hold():
    _, props = density_bar()
    assert props
    lo, hi = 4 * BAR, 4 * BAR + 3 * Q + E
    for prop in props:
        under = sorted([s.tick for s in prop.slots if lo < s.tick < hi] + [4 * BAR + 2 * Q])
        assert all(b - a >= 48 for a, b in zip(under, under[1:])), [t - lo for t in under]
    # v0.2 took the four strongest sounds wherever they were: 16ths under the hold
    _, old = density_bar(["pass.P03_density.under_hold_min_ticks=0"])
    assert [s.tick - lo for s in old[0].slots] == [12, 24, 36, 48]


def test_the_density_pass_writes_nothing_before_the_base_charts_first_note():
    ch = late_chart([], start_bar=4, bars=12)
    m = empty_map(ch, onsets=onsets_on(ch, range(0, 16 * BAR, E)))
    run = make_run(ch, m)
    assert run.base_first_tick == 4 * BAR
    cue = make_cue(run, "energy_level", 3 * BAR, 4 * BAR, band=[4, 8], bar=3, section=0, direction="thicken", energy=0.9)
    assert P["P03_density"].propose(run, cue) == []
    # a bar that straddles the first note is thickened from the first note on
    ch2 = chart_of([(4 * BAR + 2 * Q, "L")] + walk(44, start=5 * BAR), slot="hard")
    run2 = make_run(ch2, empty_map(ch2, onsets=onsets_on(ch2, range(0, 16 * BAR, E))))
    cue2 = make_cue(run2, "energy_level", 4 * BAR, 5 * BAR, band=[4, 8], bar=4, section=0, direction="thicken", energy=0.9)
    props = P["P03_density"].propose(run2, cue2)
    assert props and all(s.tick > 4 * BAR + 2 * Q for p in props for s in p.slots)
    # the old behaviour is one switch away
    lead = make_run(ch, m, sets=["pass.P03_density.lead_in=true"])
    cue3 = make_cue(lead, "energy_level", 3 * BAR, 4 * BAR, band=[4, 8], bar=3, section=0, direction="thicken", energy=0.9)
    assert all(s.tick < 4 * BAR for p in P["P03_density"].propose(lead, cue3) for s in p.slots)
    assert P["P03_density"].propose(lead, cue3)


@pytest.mark.parametrize("profile", [None, "ddr", "itg_tech", "itg_stamina", "keyboard"])
def test_no_pass_writes_before_the_base_charts_first_note(profile):
    """Not the density pass alone: on the benchmark songs the consistency pass, the holds pass, the
    repeats pass and the accents pass all wrote into the measure before a chart began."""
    ch = chart_of(walk(44, start=4 * BAR), slot="hard")
    run = make_run(ch, profile=profile, sets=["gate.density.state=off", "limits.edit_budget=1.0", "gate.budget.state=off"])
    first = run.chart.rows()[0].notes[0].id
    for prop in (Proposal("P04_consistency", None, "consistency", slots=[Slot(3 * BAR + k * Q) for k in range(4)]),
                 Proposal("P05_holds", None, "hold", slots=[Slot(3 * BAR, type="hold", length_ticks=2 * Q)]),
                 Proposal("P08_repeats", None, "jack", slots=[Slot(4 * BAR - Q)]),
                 Proposal("P07_accents", None, "jump", slots=[Slot(4 * BAR - 2 * Q, n=2)]),
                 Proposal("P09_feel", None, "syncopation", slots=[Slot(4 * BAR - E, note_ids=(first,))])):   # a move
        ev = run.evaluate(prop)
        assert ev.gate == "hazard" and "before the base chart's first note" in ev.reason, (prop.pass_id, ev.gate, ev.reason)
    # on the first note and after it, as before
    ok = run.evaluate(Proposal("P04_consistency", None, "consistency", slots=[Slot(4 * BAR + E)]))
    assert ok.gates.get("hazard") == "pass"
    assert "no_lead_in" in run.cfg["gates"]["hazard"]["always"]


def test_the_holds_pass_offers_a_hold_that_ends_before_a_quick_pair():
    """A sustain over a bar whose last two steps are 0.25 s apart on different panels. The full
    hold would make the free foot hop, so it is refused; a hold that lets go first is not."""
    rows = walk(16) + [(4 * BAR, "L"), (4 * BAR + 2 * Q, "U"), (4 * BAR + 2 * Q + E, "R")] + walk(12, start=5 * BAR)
    ch = chart_of(sorted(rows), slot="hard")
    m = empty_map(ch, onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    m["sustains"] = [{"start_tick": 4 * BAR, "end_tick": 5 * BAR - E, "layer": "mid", "pitch": None, "strength": 0.9,
                      "confidence": 0.8, "backend": "dsp"}]
    run = make_run(ch, m, sets=["gate.density.state=off", "limits.edit_budget=1.0"])
    cue = [c for c in run.cues if c["type"] == "sustain"][0]
    props = P["P05_holds"].propose(run, cue)
    got = {p.slots[0].length_ticks: run.evaluate(p, cue) for p in props}
    full = max(got)
    assert got[full].gate == "hard" and "doublestep" in got[full].reason
    short = [n for n in got if n < 2 * Q + E and got[n].reason is None]
    assert short, {n: e.reason for n, e in got.items()}


# ------------------------------------------------------------------------------------------------
# 3 (footing half). A tap on a panel of the jump just landed
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("panel,foot", [("R", "R"), ("L", "L")])
def test_a_tap_on_the_jump_just_landed_is_a_hard_fault(panel, foot):
    an = read([(0, "L"), (Q, "R"), (2 * Q, "LR"), (2 * Q + E, panel), (3 * Q, "D"), (4 * Q, "U")])    # 0.25 s after
    assert faults(an) == [(2 * Q + E, "jump_jack")]
    assert [e.foot for e in an.events if e.kind == "jump_jack"] == [foot]


def test_the_play_test_stumble_is_one():
    """Mirror V18-Master, Challenge, 124 s: Down, a Left+Right jump, then Right 0.245 s later."""
    an = read([(11904, "L"), (11940, "D"), (11952, "LR"), (11976, "R"), (12048, "DU")], bpm=122)
    assert faults(an) == [(11976, "jump_jack")]


def test_a_slower_tap_or_one_on_another_panel_is_not():
    assert read([(0, "L"), (Q, "R"), (2 * Q, "LR"), (3 * Q, "R"), (4 * Q, "L")]).events == []                # 0.5 s
    assert read([(0, "L"), (Q, "R"), (2 * Q, "LR"), (2 * Q + E, "R"), (3 * Q, "L")], bpm=100).events == []   # 0.30 s
    assert read([(0, "L"), (Q, "R"), (2 * Q, "LR"), (2 * Q + E, "U"), (3 * Q, "L")]).faults == []            # a third panel
    cfg = config.resolve()
    assert cfg["footing"]["costs"]["jump_jack_min_s"] == 0.28 and "jump_jack" in cfg["footing"]["hard_faults"]
    assert read([(0, "L"), (Q, "R"), (2 * Q, "LR"), (2 * Q + E, "R"), (3 * Q, "L")], profile="keyboard").faults == []


def test_no_edit_may_write_one():
    ch = chart_of(walk(8, pattern="LRLR") + [(8 * Q + E, "R")] + walk(8, start=9 * Q, pattern="LRLR"), slot="hard")
    run = make_run(ch, sets=FREE)
    ev = run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(8 * Q, n=2, cols=(0, 3))], margin=False))
    assert ev.gate == "hard" and "jump_jack" in ev.reason


@pytest.mark.parametrize("slot", ["hard", "challenge"])
def test_the_repair_pass_takes_one_out_of_a_base_chart(slot):
    rows = walk(16) + [(4 * BAR, "D"), (4 * BAR + Q, "LR"), (4 * BAR + Q + E, "R"), (4 * BAR + 2 * Q + E, "U")] \
        + walk(12, start=5 * BAR)
    ch = chart_of(sorted(rows), slot=slot)
    m = empty_map(ch, sections=sections(8, 8), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    run = make_run(ch, m)
    assert "jump_jack" in [f.kind for f in run.analysis.faults]
    out = run.run()
    assert "jump_jack" not in [f.kind for f in out.analysis.faults]
    fixed = [e for e in out.edits if e["accepted"] and e["pass"] == "P00_flow_repair"]
    assert fixed and len(out.chart.step_notes) == len(ch.step_notes)          # re-panelled, not removed
    before = bible_metrics(ch, run.model, run.cfg, analysis=run.base_analysis)
    after = bible_metrics(out.chart, out.model, out.cfg, analysis=out.analysis)
    assert (before["jump_jacks"], after["jump_jacks"]) == (1, 0)
    # the old count leaves the two new kinds out, so v0.2 and v0.2.1 can be compared
    assert before["hard_faults"] == before["hard_faults_old"] + 1


def test_the_repair_moves_a_hold_that_starts_on_the_jump_just_landed():
    """Left+Right, then a hold on Right an 8th later with a step under it. Sixteen of the 803
    stumbles on the held-out songs were this shape and stayed in: the repair could re-panel taps
    only, and here the stumble is a hold's head. The hold moves whole: same start, same length."""
    rows = walk(16) + [(4 * BAR, "D"), (4 * BAR + Q, "LR"), (4 * BAR + Q + E, [("R", "hold", 2 * Q)]),
                       (4 * BAR + 2 * Q + E, "U")] + walk(12, start=5 * BAR)
    ch = chart_of(sorted(rows, key=lambda r: r[0]), slot="hard")
    m = empty_map(ch, sections=sections(8, 8), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    run = make_run(ch, m)
    assert [(f.tick, f.kind) for f in run.analysis.faults] == [(4 * BAR + Q + E, "jump_jack")]
    out = run.run()
    assert out.analysis.faults == []
    holds = [(n.tick, n.length_ticks) for n in out.chart.notes if n.type == "hold"]
    assert holds == [(4 * BAR + Q + E, 2 * Q)]
    moved = [n for n in out.chart.notes if n.type == "hold"][0]
    assert moved.column != 3 and len(out.chart.step_notes) == len(ch.step_notes)
    # a hold near a fault that is not on its head stays where it is
    far = walk(16) + [(4 * BAR, "D"), (4 * BAR + Q, "LR"), (4 * BAR + Q + E, "R"), (4 * BAR + 2 * Q + E, [("U", "hold", 2 * Q)])] \
        + walk(12, start=5 * BAR + Q)
    ch2 = chart_of(sorted(far, key=lambda r: r[0]), slot="hard")
    out2 = make_run(ch2, empty_map(ch2, sections=sections(8, 8), onsets=onsets_on(ch2, [r.tick for r in ch2.rows()]))).run()
    assert "jump_jack" not in [f.kind for f in out2.analysis.faults]
    assert [(n.tick, n.column, n.length_ticks) for n in out2.chart.notes if n.type == "hold"] == [(4 * BAR + 2 * Q + E, 2, 2 * Q)]


# ------------------------------------------------------------------------------------------------
# 2. Jacks nobody asked for
# ------------------------------------------------------------------------------------------------
def xyx(tail: bool, bpm=150.0):
    """... Left, Down, Left in 8ths (Left to Left is 0.4 s at 150 BPM). With `tail` the stream runs
    on, so the feet have no room to change; without it a rest follows."""
    rows = walk(8) + [(8 * Q, "L"), (8 * Q + E, "D"), (9 * Q, "L")]
    rows += [(9 * Q + E, "R")] + walk(8, start=10 * Q) if tail else walk(8, start=12 * Q, pattern="RLDU")
    ch = chart_of(rows, slot="hard", bpm=bpm)
    run = make_run(ch, sets=FREE)
    return run, run.chart.notes_in(8 * Q + E, 8 * Q + E + 1)[0].id


def test_taking_y_out_of_x_y_x_gives_a_neighbour_another_panel():
    run, y = xyx(tail=False)
    ev = run.evaluate(Proposal("P02_layer", None, "layer", removes=[y]))
    assert ev.reason is None
    assert ev.sol.reselected and any(o["op"] == "set_column" for o in ev.sol.ops)
    assert quick_jacks(ev.sol.events_after, 0.45) == []


def test_and_where_no_panel_clears_it_the_removal_is_refused():
    run, y = xyx(tail=True)                                  # in a stream the foot that repeats has nowhere to go
    ev = run.evaluate(Proposal("P02_layer", None, "layer", removes=[y]))
    assert ev.gate == "hazard" and "quick jack" in ev.reason
    run, y = xyx(tail=False)                                 # ... and so is one that may not touch its neighbours
    ev = run.evaluate(Proposal("P02_layer", None, "layer", removes=[y], margin=False))
    assert ev.gate == "hazard" and "quick jack" in ev.reason


def test_a_slow_x_x_is_left_alone():
    run, y = xyx(tail=True, bpm=100.0)                       # Left to Left is 0.6 s
    ev = run.evaluate(Proposal("P02_layer", None, "layer", removes=[y], margin=False))
    assert ev.reason is None and quick_jacks(ev.sol.events_after, 0.45) == []
    assert [e.kind for e in ev.sol.events_after].count("jack") == 1


def test_the_layer_pass_itself_does_not_merge_x_y_x():
    """Through the pass: the Down between two Lefts has no sound behind it. The pass may move it or
    take it out; what is left holds no quick jack."""
    rows = walk(16) + [(16 * Q, "L"), (16 * Q + E, "D"), (17 * Q, "L"), (17 * Q + E, "R")] + walk(8, start=18 * Q)
    ch = chart_of(rows, slot="hard", bpm=150)
    heard = [r.tick for r in ch.rows() if r.tick != 16 * Q + E]
    run = make_run(ch, empty_map(ch, onsets=onsets_on(ch, heard)), sets=FREE)
    cue = [c for c in run.cues if c["type"] == "overstep"]
    assert len(cue) == 1 and cue[0]["start_tick"] == 16 * Q + E
    evs = [run.evaluate(p, cue[0]) for p in P["P02_layer"].propose(run, cue[0])]
    removal = [e for e in evs if e.sol is not None and e.sol.n_removed]
    assert removal and all(e.gate == "hazard" and "quick jack" in e.reason for e in removal)
    before = len(quick_jacks(run.base_analysis.events, 0.45))
    out = run.run()
    assert len(quick_jacks(out.analysis.events, 0.45)) <= before


@pytest.mark.parametrize("pass_id", ["P04_consistency", "P12_motifs", "P10_fills", "P05_holds", "P00_flow_repair"])
def test_no_pass_adds_a_jack_faster_than_028(pass_id):
    run = make_run(chart_of(walk(16, pattern="LRLR"), slot="hard"), sets=FREE)
    ev = run.evaluate(Proposal(pass_id, None, "consistency", slots=[Slot(4 * Q + E, col=0)], margin=False))   # Left, Left, 0.25 s
    assert ev.gate == "hazard" and "0.28" in ev.reason


def test_between_028_and_045_a_jack_needs_a_repeated_sound():
    ch = chart_of(walk(16, pattern="LRLR"), slot="hard", bpm=80)            # 8ths are 0.375 s apart
    run = make_run(ch, sets=FREE)
    jack = [Slot(4 * Q + E, col=0)]
    ev = run.evaluate(Proposal("P12_motifs", None, "consistency", slots=jack, margin=False))
    assert ev.gate == "hazard" and "nothing in the music asks for" in ev.reason
    cue = make_cue(run, "repeat_hit", 4 * Q, 4 * Q + E + 1, ticks=[4 * Q, 4 * Q + E], step=E)
    asked = run.evaluate(Proposal("P08_repeats", cue["id"], "jack", slots=jack, margin=False), cue)
    assert asked.gates.get("hazard") == "pass"
    # the repeats pass without a repeated sound is as un-asked as any other
    plain = run.evaluate(Proposal("P08_repeats", None, "jack", slots=jack, margin=False))
    assert plain.gate == "hazard"


def test_the_jack_rule_is_for_feet():
    run = make_run(chart_of(walk(16, pattern="LRLR"), slot="hard"), profile="keyboard", sets=FREE)
    ev = run.evaluate(Proposal("P12_motifs", None, "consistency", slots=[Slot(4 * Q + E, col=0)], margin=False))
    assert ev.gates.get("hazard") == "pass"


def test_the_repeats_pass_writes_no_jack_under_028():
    """The same sound twice, an 8th apart: at 120 BPM that is 0.25 s and the pass leaves it; at
    100 BPM it is 0.30 s and the pass offers the jack."""
    def offers(bpm):
        rows = walk(8, pattern="LRLR") + [(8 * Q, "U"), (8 * Q + E, "D")] + walk(8, start=10 * Q, pattern="LRLR")
        run = make_run(chart_of(rows, slot="hard", bpm=bpm), sets=FREE)
        cue = make_cue(run, "repeat_hit", 8 * Q, 8 * Q + E + 1, ticks=[8 * Q, 8 * Q + E], step=E)
        return P["P08_repeats"].propose(run, cue), cue
    props, cue = offers(120)
    assert props == [] and cue["reason"]
    props, _ = offers(100)
    assert props
    assert config.resolve()["passes"]["P08_repeats"]["min_jack_s"] == 0.28


@pytest.mark.parametrize("profile", PAD)
def test_pad_profiles_budget_one_written_jack_a_section(profile):
    assert config.resolve(profile=profile)["budgets"]["jack"] == {"per_section": 1, "per_100_notes": 2}


def test_the_guard_is_in_every_edits_hazard_list():
    haz = config.resolve()["gates"]["hazard"]
    assert "no_fatigue_jack" in haz["always"] and haz["jack_min_s"] == 0.28 and haz["jack_uncued_s"] == 0.45


# One step added between Right (192) and Down (240), 8ths at 150 BPM. The cheapest way to play it
# is Right again, 0.2 s after the first: the jack the guard refuses.
STEER_ROWS = [(0, "R"), (24, "L"), (48, "U"), (96, "R"), (144, "L"), (192, "R"), (240, "D"), (288, "R"), (336, "D"),
              (384, "R"), (408, "D"), (432, "U"), (480, "L"), (528, "R"), (576, "D"), (624, "R"), (672, "L"),
              (696, "D"), (720, "U")]


def test_the_selector_looks_for_a_way_round_a_jack_the_guard_would_refuse():
    def add(sets):
        run = make_run(chart_of(STEER_ROWS, slot="hard", bpm=150), sets=FREE + list(sets))
        return run.evaluate(Proposal("P04_consistency", None, "consistency", slots=[Slot(216)], margin=False))
    old = add(["selector.jack_steer=0"])
    assert old.gate == "hazard" and "0.28" in old.reason and old.sol.ops[0]["column"] == 3
    new = add([])
    assert new.reason is None and new.sol.ops[0]["column"] != 3
    assert [e for e in new.sol.events_after if e.kind in REPEAT_KINDS and e.dt_s < 0.45] == []
    # the steer picked the panel; it is not movement cost, and the gates are shown the real one
    assert new.sol.cost_after - new.sol.cost_before < 8.0
    assert config.resolve()["selector"]["jack_steer"] == 8.0


def test_one_panel_twice_with_the_other_foot_is_the_same_double_tap():
    """Down added an 8th before a Down, 0.2 s apart. To keep the feet alternating the model reads
    the second as the other foot's (a switch with no mine to mark it). On the pad it is one panel
    twice in a hurry all the same, and the guard refuses it like a jack."""
    rows = walk(4) + [(456, "R"), (480, "L"), (504, "D"), (528, "R"), (576, "D"), (624, "R")] + walk(4, start=672)
    run = make_run(chart_of(rows, slot="hard", bpm=150), sets=FREE)
    ev = run.evaluate(Proposal("P04_consistency", None, "consistency", slots=[Slot(552, col=1)], margin=False))
    assert [e.kind for e in ev.sol.events_after if e.tick == 576] == ["footswitch"]
    assert ev.gate == "hazard" and "0.28" in ev.reason


def test_the_metrics_count_a_repeat_off_the_notes():
    ch = chart_of([(0, "L"), (E, "L"),                         # 0.25 s: fast
                   (Q, "R"), (2 * Q, "R"),                     # 0.5 s: neither
                   (3 * Q, "U"), (3 * Q + S, "MU"), (3 * Q + E, "U"),      # a mine between: a marked switch
                   (4 * Q, "LR"), (4 * Q + E, "R")])           # after a jump: counted as a jump-into-jack instead
    run = make_run(ch)
    got = bible_metrics(ch, run.model, run.cfg)
    assert (got["fast_repeats"], got["quick_repeats"], got["jump_jacks"]) == (1, 1, 1)
    slow = chart_of([(0, "L"), (E, "L"), (Q, "R")], bpm=80)    # 0.375 s: quick, not fast
    got = bible_metrics(slow, run.model, run.cfg)
    assert (got["fast_repeats"], got["quick_repeats"]) == (0, 1)


@pytest.mark.parametrize("profile", ["itg_stamina", "itg_tech"])
def test_a_written_stream_has_no_jacks_in_it(profile):
    """A stream written between the 8ths of a bar used to keep their panels, and wherever the feet
    came out wrong it repeated one: four 16th jacks in this bar. The 8ths go along as soft pins now."""
    ch, m = stream_song()
    out = make_run(ch, m, profile=profile).run()
    assert out.stats["passes"]["P11_streams"]["accepted"] >= 1
    assert quick_jacks(out.analysis.events, 0.28) == []


# ---- the layer pass and a sung lead ---------------------------------------------------------- #
def sung_step(confidence=None, sets=()):
    """Quarters on the drums and one step a 16th off them. With `confidence`, a sung note starts
    under that step."""
    ch = chart_of(walk(16) + [(16 * Q + S, "L")] + walk(8, start=17 * Q), slot="hard")
    m = empty_map(ch, onsets=onsets_on(ch, range(0, 25 * Q, Q)))
    if confidence is not None:
        t = 16 * Q + S
        m["notes"] = [{"start_s": float(ch.grid.time(t)), "end_s": float(ch.grid.time(t + Q)), "start_tick": t,
                       "end_tick": t + Q, "pitch": 60, "confidence": confidence, "layer": "lead", "backend": "dsp"}]
    return make_run(ch, m, sets=list(sets))


def test_a_step_on_a_sung_note_is_not_a_step_on_no_sound():
    def oversteps(run):
        return [c["start_tick"] for c in run.cues if c["type"] == "overstep"]
    assert oversteps(sung_step()) == [16 * Q + S]
    assert oversteps(sung_step(0.8)) == []
    assert oversteps(sung_step(0.3)) == [16 * Q + S]                       # too faint a reading to go by
    assert oversteps(sung_step(0.8, ["cues.overstep_spare_pitched=false"])) == [16 * Q + S]
    out = sung_step(0.8).run()
    assert [r.tick for r in out.cm.rows if r.tick == 16 * Q + S]           # the step is still there


def offbeat_chart(sets=()):
    """32 bars of quarters the drums play, with two off-beat 8ths in every other bar that no sound
    is behind: 32 of 160 steps."""
    rows = []
    for bar in range(32):
        rows += [(bar * BAR + k * Q, "LDUR"[(bar + k) % 4]) for k in range(4)]
        if bar % 2 == 1:
            rows += [(bar * BAR + Q + E, "LDUR"[(bar + 2) % 4]), (bar * BAR + 3 * Q + E, "LDUR"[(bar + 1) % 4])]
    ch = chart_of(sorted(rows), slot="hard")
    m = empty_map(ch, sections=sections(32, 8, energies=[0.5]), onsets=onsets_on(ch, range(0, 32 * BAR, Q)))
    m["energy"]["per_beat"] = [0.5] * 128
    return make_run(ch, m, sets=list(sets))


def layer_removed(out) -> int:
    return sum(1 for e in out.edits if e["accepted"] and e["pass"] == "P02_layer" for o in e["ops"] if o["op"] == "remove")


def test_the_layer_pass_takes_out_five_percent_of_a_chart_at_most():
    run = offbeat_chart()
    assert len([c for c in run.cues if c["type"] == "overstep"]) == 32
    out = run.run()
    assert 0 < layer_removed(out) <= 0.05 * 160
    assert any("as much of this chart as it may" in (c["reason"] or "") for c in out.cues if c["type"] == "overstep")
    free = offbeat_chart(["pass.P02_layer.max_chart_share=1.0"]).run()
    assert layer_removed(free) > 0.05 * 160
    assert config.resolve()["passes"]["P02_layer"]["max_chart_share"] == 0.05


# ------------------------------------------------------------------------------------------------
# 3. The last measures
# ------------------------------------------------------------------------------------------------
def outro(stumble=(72, 84, 96), slot="challenge", energy=0.15, fills=(), extra=(), sets=()):
    """Ten bars of quarters, then a fading end: two half notes, the `stumble` (offsets into the last
    bar; Right-Down-Right), and a last step. 122 BPM, like the song it was found in."""
    last = 11 * BAR
    rows = walk(40) + [(10 * BAR, "L"), (10 * BAR + 2 * Q, "D")]
    rows += [(last + t, "RDR"[i % 3]) for i, t in enumerate(stumble)] + [(last + 144, "L")] + list(extra)
    ch = chart_of(sorted(rows), slot=slot, bpm=122)
    m = empty_map(ch, sections=sections(12, 4, energies=[0.6, 0.8, energy]),
                  onsets=onsets_on(ch, [r.tick for r in ch.rows()]))          # every step has a sound, as in the song
    m["energy"]["per_beat"] = [0.6] * 16 + [0.8] * 16 + [energy] * 16
    m["fills"] = list(fills)
    return make_run(ch, m, bible=load_bible(), sets=list(sets))


def stumbles(run) -> list:
    return [[t - 11 * BAR for t in c["data"]["ticks"]] for c in run.cues if c["type"] == "outro_stumble"]


def last_bar(out) -> list:
    return [r.tick - 11 * BAR for r in out.cm.rows if r.tick >= 11 * BAR]


@pytest.mark.parametrize("slot", ["medium", "hard", "challenge"])
def test_a_stumble_in_the_last_measures_is_cleaned_up(slot):
    run = outro(slot=slot)
    assert stumbles(run) == [[72, 84, 96]]
    cue = [c for c in run.cues if c["type"] == "outro_stumble"][0]
    assert cue["pass"] == "P01_rests" and cue["status"] == "unmet"
    out = run.run()
    assert last_bar(out) == [72, 96, 144]                     # the 16th between two 8ths is gone
    took = [e for e in out.edits if e["accepted"] and e["pass"] == "P01_rests"]
    assert len(took) == 1 and "stumble" in took[0]["note"]
    # Right, Down, Right without the Down would be Right, Right, 0.25 s apart: one of them moved
    assert quick_jacks([e for e in out.analysis.events if e.tick >= 11 * BAR], 0.45) == []
    assert [c["status"] for c in out.cues if c["type"] == "outro_stumble"] == ["applied"]


def test_two_quick_notes_are_a_stumble_too_and_the_first_stays():
    run = outro(stumble=(36, 72, 84))
    assert stumbles(run) == [[72, 84]]
    assert last_bar(run.run()) == [36, 72, 144]


def test_a_drum_fill_under_it_keeps_it():
    fill = {"start_tick": 11 * BAR + 48, "end_tick": 11 * BAR + 96, "target_tick": 11 * BAR + 96, "confidence": 0.8,
            "strength": 0.8, "backend": "dsp", "slots": [11 * BAR + 72, 11 * BAR + 84, 11 * BAR + 96]}
    run = outro(fills=[fill])
    assert stumbles(run) == [] and last_bar(run.run()) == [72, 84, 96, 144]


def test_a_loud_ending_keeps_it():
    run = outro(energy=0.8)
    assert stumbles(run) == [] and last_bar(run.run()) == [72, 84, 96, 144]


def test_a_longer_run_or_slower_notes_are_not_a_stumble():
    assert stumbles(outro(stumble=(60, 72, 84, 96))) == []     # four 16ths: a phrase
    assert stumbles(outro(stumble=(48, 72, 96))) == []         # 8ths
    assert stumbles(outro(stumble=(), extra=[(4 * BAR + 12, "U")])) == []       # the same thing in bar 4: not the ending


def test_the_outro_clean_up_can_be_switched_off():
    out = outro(sets=["pass.P01_rests.clear_outro_stumbles=false"]).run()
    assert last_bar(out) == [72, 84, 96, 144]


def test_the_rule_is_in_the_bible():
    bible = load_bible()
    rule = bible.tolerance("outro_stumble")
    assert rule["measures"] == 2 and rule["max_gap_ticks"] == 12 and (rule["min_rows"], rule["max_rows"]) == (2, 3)
    assert "outro_stumble" in bible.cue_types and "rest" in bible.trigger_table("sm_casual")["outro_stumble"]


# ------------------------------------------------------------------------------------------------
# 4. The promoted settings
# ------------------------------------------------------------------------------------------------
def test_the_floors_and_distance_weight_of_the_least_editing_run_are_the_default():
    cfg = config.resolve()
    assert cfg["weights"]["distance"] == 1.5 and cfg["weights"]["coverage"] == 1.3
    assert cfg["cues"]["strength_floor"] == {"beginner": 0.95, "easy": 0.85, "medium": 0.70, "hard": 0.55,
                                             "challenge": 0.40}
    for profile in ("ddr", "keyboard"):
        assert config.resolve(profile=profile)["weights"]["distance"] == 1.5
    for profile in ("itg_tech", "itg_stamina"):            # v0.3: the owner's call, see test_v03.py
        assert config.resolve(profile=profile)["weights"]["distance"] == 0.4


def test_a_rule_is_not_under_the_strength_floor():
    """The outro stumble and the false start are rules about the chart, not sounds of some
    strength: the higher floors do not switch them off at the low difficulties."""
    cfg = config.resolve()
    assert {"intro_island", "outro_stumble"} <= set(cfg["cues"]["no_strength_floor"])
    assert "tech_spot" in config.resolve(profile="itg_tech")["cues"]["no_strength_floor"]
    assert "tech_spot" not in cfg["cues"]["no_strength_floor"]


def test_itg_tech_takes_the_human_median_jump_budget():
    view = config.BibleView(load_bible(), config.resolve(profile="itg_tech"))
    want = {"beginner": 4, "easy": 5, "medium": 7, "hard": 7.5, "challenge": 8}
    assert {s: view.for_slot(s).budget("jump", "itg_tech")["per_100_notes"] for s in SLOTS} == want


def test_itg_tech_hears_tech_cues_from_033():
    floors = config.resolve(profile="itg_tech")["gates"]["confidence"]["dsp_floors"]
    assert floors == {"tech_spot": 0.33, "drum_roll": 0.38}
    assert config.resolve(profile="itg_stamina")["gates"]["confidence"]["dsp_floors"]["tech_spot"] == 0.38
    assert config.resolve()["gates"]["confidence"]["dsp_floors"] == {}


def one_hit_charted(slot="hard"):
    """The tech song of v0.2 (the same snare twice, an 8th apart, in bars 2, 4 and 6), with only
    the first of each pair charted: the commonest case in the benchmark songs."""
    ch0, m = tech_song(slot)
    gone = {bar * BAR + Q + E for bar in (2, 4, 6)}
    ch = chart_of([(r.tick, "LDUR"[r.cols[0]]) for r in ch0.rows() if r.tick not in gone], slot=slot)
    return ch, m


def test_the_tech_pass_writes_the_missing_step():
    ch, m = one_hit_charted()
    out = make_run(ch, m, profile="itg_tech").run()
    assert out.stats["passes"]["P15_tech"]["accepted"] >= 1
    assert any(e.kind.endswith("switch_marked") for e in out.analysis.events)
    assert len(out.chart.step_notes) > len(ch.step_notes)
    # without the switch the pass has nothing to work with here (v0.2)
    old = make_run(ch, m, profile="itg_tech", sets=["pass.P15_tech.allow_add=false"]).run()
    assert old.stats["passes"]["P15_tech"]["proposed"] == 0
    # and the pass stays off where it was off
    plain = make_run(ch, m).run()
    assert "P15_tech" not in plain.stats["passes"] or plain.stats["passes"]["P15_tech"]["accepted"] == 0


def test_itg_tech_takes_a_switch_whose_hits_are_015_s_apart():
    """On the benchmark songs nine tech spots in ten are 8ths at 168 to 196 BPM, 0.15 to 0.18 s
    apart; the pass's general minimum of 0.18 s kept it from ever seeing them."""
    assert config.resolve(profile="itg_tech")["passes"]["P15_tech"]["min_gap_s"] == 0.15
    assert config.resolve()["passes"]["P15_tech"]["min_gap_s"] == 0.18

    def offers(sets=()):
        ch0, m = tech_song()
        ch = chart_of([(r.tick, "LDUR"[r.cols[0]]) for r in ch0.rows()], slot="hard", bpm=180)      # 8ths: 0.167 s
        m = dict(m, onsets=onsets_on(ch, [r.tick for r in ch.rows()]),
                 drums=[dict(d, time_s=float(ch.grid.time(d["tick"]))) for d in m["drums"]])
        run = make_run(ch, m, profile="itg_tech", sets=list(sets))
        spots = [c for c in run.cues if c["type"] == "tech_spot"]
        return spots, [P["P15_tech"].propose(run, c) for c in spots]
    spots, props = offers()
    assert spots and all(props)
    _, old = offers(["pass.P15_tech.min_gap_s=0.18"])
    assert not any(old)


def test_itg_stamina_may_raise_the_meter_by_two_and_a_half():
    assert config.resolve(profile="itg_stamina")["limits"]["meter_ceiling_plus"] == 2.5
    assert config.resolve(profile="itg_tech")["limits"]["meter_ceiling_plus"] == 1.0
    assert config.resolve()["limits"]["meter_ceiling_plus"] == 1.0


def test_the_dsp_backend_is_still_the_default():
    cfg = config.resolve()
    assert cfg["backends"].get("notes", "off") in ("off", "dsp")


# ------------------------------------------------------------------------------------------------
# 5. What the loop needed
# ------------------------------------------------------------------------------------------------
def jump_jack_song(sets=()):
    rows = walk(16) + [(4 * BAR, "D"), (4 * BAR + Q, "LR"), (4 * BAR + Q + E, "R"), (4 * BAR + 2 * Q + E, "U")] \
        + walk(12, start=5 * BAR)
    ch = chart_of(sorted(rows), slot="hard")
    m = empty_map(ch, sections=sections(8, 8), onsets=onsets_on(ch, [r.tick for r in ch.rows()]))
    return make_run(ch, m, sets=list(sets))


RULE_OFF = ["pass.P00_flow_repair.always_fix_hard_faults=false", "pass.P19_final_flow.always_fix_hard_faults=false"]


def test_a_repair_that_removes_a_hard_fault_is_not_traded_against_the_score():
    """With the distance weight raised to keep the polisher's hands off what needs no change, a
    repair that re-panels a note or two could cost more score than it earned, and a hard fault
    v0.2 cleared stayed in. A weight of 50 makes any edit a loss here."""
    costly = ["weights.distance=50"]
    run = jump_jack_song(costly)
    before = run.score
    out = run.run()
    assert out.analysis.faults == [] and out.score < before
    kept = [e for e in out.edits if e["accepted"] and e["pass"] == "P00_flow_repair"]
    assert len(kept) == 1
    # without the rule the fault stays, as it would have
    old = jump_jack_song(costly + RULE_OFF).run()
    assert [f.kind for f in old.analysis.faults] == ["jump_jack"]
    refused = [e for e in old.edits if e["pass"] == "P00_flow_repair"]
    assert refused and all("score did not rise" in e["reject_reason"] for e in refused)


def test_the_rule_is_for_hard_faults_only():
    """A repair that takes no hard fault out still has to earn its place."""
    run = make_run(chart_of(walk(16, pattern="LRLR"), slot="hard"), sets=FREE + ["weights.distance=50"])
    ids = [n.id for n in run.chart.notes_in(4 * Q, 6 * Q)]
    ev = run.evaluate(Proposal("P00_flow_repair", None, "anti_doublestep", margin=False,
                               slots=[Slot(run.chart.by_id(i).tick, note_ids=(i,), col=2) for i in ids]))
    assert not P["P00_flow_repair"].accepts(run, ev)


@pytest.mark.parametrize("local,whole,kept", [
    ((1, 0), (1, 0), True),        # both counts see the fault go
    ((0, 0), (1, 0), True),        # the window reads the spot another way; the whole chart sees it go
    ((1, 0), None, True),          # the whole chart was not read: the window's count stands
    ((1, 0), (3, 3), True),        # the window's fault went and the chart is no worse
    ((1, 0), (3, 4), False),       # ... but not when the chart read whole has one more
    ((0, 1), (2, 1), False),       # nor when the window gains one
    ((0, 0), (2, 2), False),       # nothing went: the score decides, and here it says no
])
def test_the_rule_counts_the_whole_charts_hard_faults_too(local, whole, kept):
    """On the human charts 20 hard faults stayed in where v0.2 left 8: each was a fault of the
    chart read whole that its own window read as no fault, so the rule never saw it go and the
    distance weight refused the repair."""
    run = make_run(chart_of(walk(8), slot="easy"))
    f = SimpleNamespace(kind="footswitch", tick=0)
    ev = SimpleNamespace(sol=SimpleNamespace(faults_before=[f] * local[0], faults_after=[f] * local[1]),
                         chart_faults=whole, delta=-0.01, prop=SimpleNamespace(data={}))
    assert P["P00_flow_repair"].accepts(run, ev) is kept
    assert bool(ev.prop.data.get("rule")) is kept
    assert P["P19_final_flow"].accepts(run, ev) is kept


def test_a_repair_is_judged_with_the_whole_chart_read():
    run = jump_jack_song([])
    f = run.analysis.faults[0]
    ri = run.chart.row_index_at(f.tick)
    from polisher.passes.cleanup import repair_slots
    ev = run.evaluate(Proposal("P00_flow_repair", None, "anti_doublestep", slots=repair_slots(run, ri, 1), margin=False),
                      need_analysis=P["P00_flow_repair"].needs_analysis)
    assert P["P00_flow_repair"].needs_analysis and P["P19_final_flow"].needs_analysis
    assert ev.chart_faults == (1, 0)


def faults_of(*pairs):
    return SimpleNamespace(faults=[SimpleNamespace(kind=k, tick=t) for k, t in pairs])


@pytest.mark.parametrize("base,now,problems", [
    # the same awkward spot read another way, a few rows off: not a new fault
    ([("spin", 8976)], [("doublestep", 8904)], []),
    # the same kind somewhere else: it moved (as before)
    ([("spin", 1000)], [("spin", 1200)], []),
    # fewer faults is never a problem
    ([("spin", 1000), ("jump_jack", 2000)], [], []),
    # a new fault with nothing gone near it
    ([], [("doublestep", 100)], ["1 new doublestep"]),
    ([("spin", 1000)], [("doublestep", 5000)], ["1 new doublestep"]),
    # one vanished fault excuses one new one, not two
    ([("spin", 8976)], [("doublestep", 8904), ("doublestep", 100)], ["1 new doublestep"]),
    ([("spin", 1000), ("spin", 1100)], [("spin", 1000), ("doublestep", 1050), ("doublestep", 1090)], ["1 new doublestep"]),
])
def test_the_final_check_counts_a_fault_read_another_way_once(base, now, problems):
    run = make_run(chart_of(walk(16)))
    run.base_analysis, run.analysis = faults_of(*base), faults_of(*now)
    assert run.hard_problems() == problems
    surplus = run._surplus_faults()
    assert sum(n for n, _ in surplus.values()) == len(problems)
    assert len(now) - sum(n for n, _ in surplus.values()) <= len(base)          # never more hard faults than the base had


def test_the_final_check_points_at_the_fault_that_is_new():
    run = make_run(chart_of(walk(16)))
    run.base_analysis = faults_of(("spin", 8976))
    run.analysis = faults_of(("doublestep", 8904), ("doublestep", 100))
    assert run._new_fault_ticks() == {100}
