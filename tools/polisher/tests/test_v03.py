"""v0.3 (the pad play test of the v0.2.1 packs, Dec 2026): regression tests.

v0.2.1 stopped the polisher from adding bad pad patterns. v0.3 takes out the ones the base chart
brings with it:

  1  a jump jack reads both ways: a single step and, under 0.28 s later, a jump that lands on its
     panel is the same hard fault as a jump and then a step on one of its panels; the repair may
     move the step, a hold that starts on it, or the one panel of the jump
  2  one panel twice in a hurry (under 0.28 s) is a chart problem the repair pass re-panels, three
     in a row always, a pair unless the song repeats a drum hit there and the detector is sure
  3  a stray note value (a 12th or 24th outside any triplet figure, a 16th flam alone in a sparse
     passage) is moved onto the grid where the song has a sound, or taken out; no edit makes one
  4  more jumps than the profile's budget for the difficulty: the weakest go back to single steps
  5  the consistency and motif passes copy nothing into the last two measures of a fading chart,
     and the consistency pass leaves two occurrences alone that already step alike
  +  the ITG profiles' distance weight of 0.4
"""
from __future__ import annotations

import pytest

from helpers import E, Q, S, chart_of, empty_map, make_cue, make_run, onsets_on, sections, walk
from polisher import __version__, config, passes
from polisher.bible import load_bible
from polisher.chartmap import SongIndex, fast_jack_runs, stray_snaps
from polisher.cues import CHART_DERIVED, CUE_PASS, PROBLEM_TYPES, jump_budget, jumps_to_demote, stray_rule
from polisher.footmodel import analyze, make_model
from polisher.metrics import bible_metrics
from polisher.model import LONG_TYPES, TPM, snap_of
from polisher.passes.base import writes_into_outro
from polisher.passes.cleanup import repair_slots
from polisher.selector import Proposal, Slot
from test_v02 import drum

BAR = TPM
P = passes.build()
PAD = ("sm_casual", "ddr", "itg_tech", "itg_stamina")
FAST = 155.0            # the tempo of the play-test song: an 8th is 0.19 s, a 16th 0.10 s, a quarter 0.39 s
T12 = Q // 3            # a 12th: one triplet step


def read(rows, profile=None, bpm=FAST, slot="challenge", sets=()):
    cfg = config.resolve(profile=profile, sets=list(sets))
    ch = chart_of(rows, slot=slot, bpm=bpm)
    return analyze(ch, make_model(cfg["footing"]), cfg["ambiguity"])


def faults(an) -> list:
    return [(f.tick, f.kind) for f in an.faults]


def song(ch, onsets=None, energy=0.6, n_bars=None, bars_each=8, repeats=None, **fields):
    """A plain song map for a hand-written chart: a sound under every step (or `onsets`), one energy."""
    n_bars = n_bars or max(1, -(-ch.n_ticks // BAR))
    m = empty_map(ch, sections=sections(n_bars, bars_each, energies=[energy], repeats=repeats),
                  onsets=onsets_on(ch, sorted({r.tick for r in ch.rows()}) if onsets is None else onsets))
    m["energy"]["per_beat"] = [energy] * (4 * n_bars)
    m.update(fields)
    return m


def real_run(ch, m=None, profile=None, sets=()):
    return make_run(ch, m if m is not None else song(ch), profile=profile, bible=load_bible(), sets=list(sets))


def measured(run, chart=None, analysis=None) -> dict:
    chart = run.chart if chart is None else chart
    return bible_metrics(chart, run.model, run.cfg, bible=run.bible, songmap=run.songmap,
                         analysis=run.analysis if analysis is None and chart is run.chart else analysis)


def cues_of(run, ctype) -> list:
    return [c for c in run.cues if c["type"] == ctype]


def test_this_is_v03():
    bible = load_bible()
    assert __version__ == "0.3.2" and bible.version == "0.3.0"     # 0.3.1 and 0.3.2 changed no rule data
    assert len(bible.cue_types) == 36
    for ctype, pid in (("fast_jack", "P00_flow_repair"), ("stray_snap", "P02_layer"), ("jump_excess", "P07_accents")):
        assert CUE_PASS[ctype] == pid and ctype in CHART_DERIVED and ctype in PROBLEM_TYPES
        assert ctype in bible.cue_types and bible.tolerance(ctype)
        assert ctype in config.resolve()["cues"]["no_strength_floor"]


# ------------------------------------------------------------------------------------------------
# 1. A jump jack reads both ways
# ------------------------------------------------------------------------------------------------
LEAD = [(0, "L"), (E, "R")]                    # two steps so the feet are placed


@pytest.mark.parametrize("profile", PAD)
@pytest.mark.parametrize("tap, jump", [("D", "DU"), ("U", "DU"), ("L", "LR"), ("R", "LR"), ("L", "LD"), ("R", "UR")])
def test_a_step_and_then_a_jump_on_its_panel_is_a_hard_fault(profile, tap, jump):
    an = read(LEAD + [(2 * E, tap), (3 * E, jump), (3 * E + 2 * Q, "L")], profile=profile)
    assert (3 * E, "jump_jack") in faults(an)


def test_the_play_test_figure_has_two():
    """Phonk #2, Challenge, ticks 7488..7584: Down, Down, Down+Up, Right, Left+Right at 0.19 s a step."""
    an = read(LEAD + [(48, "D"), (72, "D"), (96, "DU"), (120, "R"), (144, "LR"), (192, "U")])
    assert [f for f in faults(an) if f[1] == "jump_jack"] == [(96, "jump_jack"), (144, "jump_jack")]


def test_a_slower_step_or_one_on_another_panel_is_not():
    assert faults(read(LEAD + [(2 * E, "D"), (2 * E + Q, "DU")])) == []            # a quarter apart: 0.39 s
    assert faults(read(LEAD + [(2 * E, "D"), (3 * E, "LR")])) == []                # the jump is somewhere else
    assert faults(read(LEAD + [(2 * E, "D"), (3 * E, "DU")], bpm=100.0)) == []     # an 8th at 100 BPM is 0.30 s


def test_the_older_half_still_holds():
    assert (3 * E, "jump_jack") in faults(read(LEAD + [(2 * E, "DU"), (3 * E, "D")]))


def test_the_line_is_the_one_setting_for_both_directions():
    rows = LEAD + [(2 * E, "D"), (3 * E, "DU")]
    assert faults(read(rows, sets=["footing.costs.jump_jack_min_s=0.15"])) == []
    assert config.resolve()["footing"]["costs"]["jump_jack_min_s"] == 0.28


def test_hands_on_a_keyboard_have_no_jump_jack():
    assert "jump_jack" not in [k for _, k in faults(read(LEAD + [(2 * E, "D"), (3 * E, "DU")], profile="keyboard"))]


def test_the_metrics_count_both_off_the_notes():
    ch = chart_of(LEAD + [(48, "D"), (72, "D"), (96, "DU"), (120, "R"), (144, "LR"), (168, "L"), (240, "U")],
                  slot="challenge", bpm=FAST)
    run = real_run(ch)
    got = measured(run)
    assert (got["pre_jump_jacks"], got["post_jump_jacks"], got["fast_repeats"]) == (2, 1, 1)
    assert got["jump_jacks"] == 3 and got["hard_faults"] >= 3


def pre_jack_chart(slot="challenge", hold=False):
    """A walk, then Down and an 8th later Down+Up (the Down a short hold when `hold`), then a walk."""
    down = [("D", "hold", S)] if hold else "D"
    rows = walk(16, pattern="LURD") + [(4 * BAR, "L"), (4 * BAR + E, "R"), (4 * BAR + 2 * E, down),
                                       (4 * BAR + 3 * E, "DU"), (4 * BAR + 2 * Q + E, "L")] + walk(12, start=5 * BAR)
    return chart_of(sorted(rows, key=lambda r: r[0]), slot=slot, bpm=FAST)


@pytest.mark.parametrize("profile", PAD)
@pytest.mark.parametrize("slot", ["medium", "hard", "challenge"])
def test_the_repair_pass_takes_one_out_of_a_base_chart(profile, slot):
    ch = pre_jack_chart(slot)
    run = real_run(ch, profile=profile)
    assert (4 * BAR + 3 * E, "jump_jack") in faults(run.analysis)
    out = run.run()
    assert "jump_jack" not in [f.kind for f in out.analysis.faults]
    assert measured(out)["pre_jump_jacks"] == 0
    fixed = [e for e in out.edits if e["accepted"] and e["pass"] == "P00_flow_repair"]
    assert fixed and all(o["op"] == "set_column" for e in fixed for o in e["ops"])      # re-panelled, nothing removed


def test_the_repair_may_move_the_jumps_panel():
    """With the single step out of reach of the selector, the jump gives up the shared panel."""
    ch = pre_jack_chart()
    run = real_run(ch)
    tick = 4 * BAR + 3 * E
    ri = run.chart.row_index_at(tick)
    slots = repair_slots(run, ri, 1, "jump_jack")
    jump_ids = {n.id for n in run.cm.rows[ri].notes}
    assert jump_ids <= {i for s in slots for i in s.note_ids}                  # both notes of the jump are on offer
    only_jump = [s for s in slots if set(s.note_ids) & jump_ids]
    ev = run.evaluate(Proposal("P00_flow_repair", None, "anti_doublestep", slots=only_jump, margin=False),
                      need_analysis=True)
    assert ev.reason is None and ev.sol.faults_before and not ev.sol.faults_after
    assert ev.ops and all(o["op"] == "set_column" and o["note_id"] in jump_ids for o in ev.ops)
    assert all(o["column"] != 1 for o in ev.ops)                               # the jump is off the Down panel
    assert 1 not in {n.column for n in run.cm.rows[ri].notes} - {1} | {o["column"] for o in ev.ops}
    assert P["P00_flow_repair"].accepts(run, ev) and ev.prop.data["rule"]
    # any other fault gets the plain steps only, as before
    assert not any(set(s.note_ids) & jump_ids for s in repair_slots(run, ri, 1, "doublestep"))


def test_the_repair_moves_a_hold_that_starts_on_the_step_whole():
    ch = pre_jack_chart(hold=True)
    run = real_run(ch)
    tick = 4 * BAR + 2 * E
    head = [n for n in run.chart.notes if n.tick == tick][0]
    assert head.type in LONG_TYPES
    ri = run.chart.row_index_at(4 * BAR + 3 * E)
    assert head.id in {i for s in repair_slots(run, ri, 1, "jump_jack") for i in s.note_ids}
    out = run.run()
    assert "jump_jack" not in [f.kind for f in out.analysis.faults]
    now = out.chart.by_id(head.id)
    assert (now.tick, now.type, now.length_ticks) == (tick, head.type, S)      # same start, same length


def test_no_edit_may_write_one():
    ch = chart_of(walk(8, pattern="LRLR") + [(8 * Q, "L"), (8 * Q + E, "R")] + walk(8, start=10 * Q, pattern="LRLR"),
                  slot="hard", bpm=FAST)
    run = make_run(ch, sets=["limits.edit_budget=1.0", "gate.density.state=off", "gate.budget.state=off"])
    ev = run.evaluate(Proposal("P07_accents", None, "jump", slots=[Slot(8 * Q + E, col=0)], margin=False))
    assert ev.gate == "hard" and "jump_jack" in ev.reason


# ------------------------------------------------------------------------------------------------
# 2. One panel twice in a hurry
# ------------------------------------------------------------------------------------------------
def jack_chart(figure, slot="challenge", bpm=FAST, step=E):
    """Two bars of walking, the figure (panels, `step` apart) from bar 2, then four bars of walking."""
    rows = walk(8, pattern="LURD") + [(2 * BAR + i * step, c) for i, c in enumerate(figure)] + walk(16, start=4 * BAR)
    return chart_of(rows, slot=slot, bpm=bpm)


def test_the_runs_are_read_off_the_notes():
    rows = chart_of([(0, "L"), (E, "L"), (2 * E, "L"), (3 * E, "R"), (4 * E, "R"), (4 * E + Q, "R"), (6 * E + Q, "DU")],
                    bpm=FAST).rows()
    assert fast_jack_runs(rows, 0.28) == [[0, 1, 2], [3, 4]]                   # the quarter after is no part of it
    assert fast_jack_runs(rows, 0.15) == []


def test_a_mine_between_the_two_marks_a_switch():
    rows = chart_of([(0, "L"), (S, "ML"), (E, "L"), (2 * E, "R")], bpm=FAST).rows()
    assert fast_jack_runs(rows, 0.28) == []


@pytest.mark.parametrize("profile, cued", [("sm_casual", True), ("ddr", True), ("itg_stamina", True),
                                           ("itg_tech", False), ("keyboard", False)])
def test_a_quick_pair_is_a_chart_problem_where_the_owner_asked_for_it(profile, cued):
    run = real_run(jack_chart("LRDDUR"), profile=profile)
    got = cues_of(run, "fast_jack")
    assert bool(got) == cued
    if cued:
        (cue,) = got
        assert cue["data"]["ticks"] == [2 * BAR + 2 * E, 2 * BAR + 3 * E] and cue["data"]["panel"] == 1
        assert cue["pass"] == "P00_flow_repair" and cue["status"] == "unmet" and cue["candidates"] == ["anti_long_jack"]


def test_a_slow_pair_is_not():
    assert cues_of(real_run(jack_chart("LRDDUR", bpm=100.0)), "fast_jack") == []        # 0.30 s apart


@pytest.mark.parametrize("profile", ["sm_casual", "ddr", "itg_stamina"])
def test_the_pair_is_re_panelled(profile):
    run = real_run(jack_chart("LRDDUR"), profile=profile)
    before = measured(run)
    out = run.run()
    after = measured(out)
    assert (before["fast_repeats"], after["fast_repeats"]) == (1, 0)
    assert after["notes"] == before["notes"] and after["hard_faults"] <= before["hard_faults"]
    took = [e for e in out.edits if e["accepted"] and e["pass"] == "P00_flow_repair"]
    assert took and all(o["op"] == "set_column" for e in took for o in e["ops"])          # panels only
    assert [c["status"] for c in cues_of(out, "fast_jack")] == ["applied"]


def test_the_play_test_jackhammer_goes():
    """Phonk #2, Challenge, ticks 1968..2016: Down, Down, Down at 155 BPM, 0.19 s a step."""
    rows = walk(40, pattern="LURD") + [(1920, "LR"), (1968, "D"), (1992, "D"), (2016, "D"), (2040, "U"), (2064, "R")] \
        + walk(16, start=11 * BAR)
    run = real_run(chart_of(rows, slot="challenge", bpm=FAST))
    (cue,) = cues_of(run, "fast_jack")
    assert cue["data"]["ticks"] == [1968, 1992, 2016]
    before = measured(run)
    out = run.run()
    after = measured(out)
    assert (before["triple_jacks"], after["triple_jacks"]) == (1, 0)
    assert (before["fast_repeats"], after["fast_repeats"]) == (2, 0)
    assert after["notes"] == before["notes"] and after["hard_faults"] <= before["hard_faults"]
    took = [e for e in out.edits if e["accepted"] and e["pass"] == "P00_flow_repair" and "jackhammer" in (e["note"] or "")]
    assert took


def test_a_pair_in_a_run_of_steps_is_re_panelled_with_what_follows():
    """Trouble, Challenge: ... Left, Right, Right, Up, Down, Up ... at 0.27 s a step. The second
    Right decides which foot takes everything after it, so the steps after it may follow."""
    rows = walk(8, pattern="ULUL") + [(2 * BAR + i * E, c) for i, c in enumerate("LRRUDUDL")] + walk(16, start=4 * BAR)
    run = real_run(chart_of(rows, slot="challenge", bpm=110.0))
    before = measured(run)
    out = run.run()
    after = measured(out)
    assert (before["fast_repeats"], after["fast_repeats"]) == (1, 0)
    assert after["hard_faults"] <= before["hard_faults"] and after["notes"] == before["notes"]


def with_drums(ch, ticks, confidence):
    m = song(ch)
    m["drums"] = [drum(ch, t, confidence=confidence) for t in ticks]
    return m


def test_a_pair_the_song_repeats_a_drum_hit_on_is_left_alone():
    ch = jack_chart("LRDDUR")
    pair = [2 * BAR + 2 * E, 2 * BAR + 3 * E]
    sure = real_run(ch, with_drums(ch, pair, 0.9))
    assert cues_of(sure, "fast_jack") == []
    assert measured(sure.run())["fast_repeats"] == 1
    unsure = real_run(jack_chart("LRDDUR"), with_drums(ch, pair, 0.6))
    assert len(cues_of(unsure, "fast_jack")) == 1                              # under the Bible's 0.7
    assert load_bible().tolerance("fast_jack")["cue_confidence"] == 0.7


def test_three_in_a_row_go_whatever_the_drums_do():
    ch = jack_chart("LRDDDUR")
    run = real_run(ch, with_drums(ch, [2 * BAR + k * E for k in (2, 3, 4)], 0.9))
    assert [c["data"]["ticks"] for c in cues_of(run, "fast_jack")] == [[2 * BAR + k * E for k in (2, 3, 4)]]
    assert measured(run.run())["triple_jacks"] == 0


def test_a_re_panelling_that_leaves_as_many_quick_repeats_is_not_kept():
    run = real_run(jack_chart("LRDDUR"))
    (cue,) = cues_of(run, "fast_jack")
    row = run.cm.rows[run.chart.row_index_at(2 * BAR + 3 * E)]
    # the second Down onto Up, where the next step is: Up, Up is the same thing one row on
    same = Proposal("P00_flow_repair", cue["id"], "anti_long_jack", margin=False,
                    slots=[Slot(row.tick, note_ids=(row.notes[0].id,), col=2)])
    ev = run.evaluate(same, cue, need_analysis=True)
    assert ev.reason is None and not P["P00_flow_repair"].accepts(run, ev)
    off = real_run(jack_chart("LRDDUR"), sets=["pass.P00_flow_repair.always_fix_fast_jacks=false"])
    assert config.resolve()["passes"]["P00_flow_repair"]["always_fix_fast_jacks"] is True
    assert cues_of(off, "fast_jack")                                           # still listed, and then up to the score


# ------------------------------------------------------------------------------------------------
# 3. Stray note values
# ------------------------------------------------------------------------------------------------
RULE = {"snaps": [12, 24], "min_figure": 3, "flam_s": 0.13, "sparse_gap_s": 0.28, "flam_keep_strength": 0.5,
        "swing_min": 0.35, "swing_confidence": 0.5}


def strays(rows, bpm=FAST, feel=None, drums=(), onsets=()):
    ch = chart_of(rows, slot="challenge", bpm=bpm)
    m = empty_map(ch, onsets=onsets_on(ch, list(onsets), strength=0.9))
    m["feel"] = [dict(start_tick=0, end_tick=64 * BAR, section="S0", backend="dsp", syncopation=0.0, **feel)] if feel else []
    m["drums"] = [drum(ch, t, strength=0.9) for t in drums]
    return [(s["tick"], s["kind"]) for s in stray_snaps(ch.rows(), SongIndex(m, ch.grid, ch.n_ticks), RULE)]


SWUNG = {"grid": "triplet", "swing": 0.6, "confidence": 0.7}


def test_a_twelfth_alone_is_a_stray():
    assert strays([(0, "L"), (Q, "R"), (2 * Q + 2 * T12, "L"), (4 * Q, "R")]) == [(2 * Q + 2 * T12, "off_grid")]
    assert strays([(0, "L"), (Q + Q // 6, "R"), (3 * Q, "L")]) == [(Q + Q // 6, "off_grid")]            # a 24th


def test_a_triplet_figure_is_not():
    assert strays([(0, "L"), (T12, "D"), (2 * T12, "U"), (Q, "R"), (2 * Q, "L")]) == []
    assert strays([(0, "L"), (T12, "D"), (Q, "R")]) == [(T12, "off_grid")]                              # two are no figure
    assert strays([(k * Q // 6, "LDUR"[k % 4]) for k in range(6)]) == []                                 # a run of 24ths


def test_a_swung_pair_is_left_alone_where_the_song_swings():
    pair = [(0, "L"), (2 * T12, "R"), (Q, "L"), (Q + 2 * T12, "D"), (2 * Q, "U"), (4 * Q, "R")]
    assert strays(pair, feel=SWUNG) == []
    assert [k for _, k in strays(pair)] == ["off_grid", "off_grid"]                                      # no feel: straight
    assert len(strays(pair, feel=dict(SWUNG, swing=0.2))) == 2                                           # barely swung
    assert len(strays(pair, feel=dict(SWUNG, confidence=0.3))) == 2                                      # not sure of it
    assert len(strays(pair, feel=dict(SWUNG, grid="straight"))) == 2
    # the same pair in a measure that also holds 16ths: a mix
    assert len(strays(pair + [(2 * Q + S, "L")], feel=SWUNG)) == 2
    # a swung step with no step on the beat before or after it is alone, swing or no swing
    assert strays([(0, "L"), (2 * Q + 2 * T12, "R"), (5 * Q, "L")], feel=SWUNG) == [(2 * Q + 2 * T12, "off_grid")]


def test_the_swing_line_is_the_cue_sheets_own():
    rule = stray_rule(config.resolve(), load_bible())
    assert rule["swing_min"] == config.resolve()["cues"]["swing_min"] == 0.35
    assert rule["swing_confidence"] == config.resolve()["gates"]["confidence"]["floor"]
    assert (rule["snaps"], rule["min_figure"], rule["flam_s"], rule["sparse_gap_s"]) == ([12, 24], 3, 0.13, 0.28)
    assert (rule["flam_keep_strength"], rule["flam_drums"]) == (0.5, "both")
    assert stray_rule(config.resolve(sets=["cues.stray_snaps=off"]), load_bible()) == {}
    assert stray_rule(config.resolve(sets=["cues.stray_snaps=off"]), load_bible(), measure=True)


def test_a_flam_alone_in_a_sparse_passage_is_a_stray():
    """Phonk #2, ticks 1344 -> 1356: a 16th 0.10 s after a quarter, 0.39 s of nothing before the
    pair and 0.29 s after it."""
    flam = [(0, "L"), (Q, "R"), (Q + S, "L"), (Q + S + 3 * S, "D"), (4 * Q, "U")]
    assert strays(flam) == [(Q + S, "flam")]
    assert strays([(0, "L"), (Q - S, "R"), (Q, "L"), (3 * Q, "D")]) == [(Q - S, "flam")]                 # the 16th first
    assert strays(flam, bpm=100.0) == []                                       # a 16th at 100 BPM is 0.15 s
    assert strays([(0, "L"), (Q, "R"), (Q + S, "L"), (Q + 2 * S, "D"), (4 * Q, "U")]) == []               # a run goes on
    assert strays(flam, drums=[Q, Q + S]) == []                                # the drums play it: a hit on both steps
    # one loud hit on the 16th is not a flam (Phonk #2: a snare at 0.72 on 1356, a hat at 0.26 on 1344)
    assert strays(flam, drums=[Q + S]) == strays(flam, onsets=[Q + S]) == [(Q + S, "flam")]
    assert strays(flam, drums=[Q]) == [(Q + S, "flam")]
    assert load_bible().tolerance("stray_snap")["flam_drums"] == "both"
    RULE["flam_drums"] = "sixteenth"                                           # the wider reading, one setting away
    try:
        assert strays(flam, drums=[Q + S]) == strays(flam, onsets=[Q + S]) == []
    finally:
        del RULE["flam_drums"]
    gallop = [(0, "L"), (Q, "R"), (Q + S, "L"), (2 * Q, "R"), (2 * Q + S, "L"), (4 * Q, "U")]
    assert strays(gallop, bpm=110.0) == []                                     # the figure comes round again


def sparse_chart(notes, bpm=FAST, slot="challenge"):
    """Four bars of 8ths, a sparse passage from bar 4 (`notes`: tick offsets into it), four more bars."""
    rows = walk(16, step=E, pattern="LURD")[:32] + [(4 * BAR + t, "LRUD"[i % 4]) for i, t in enumerate(notes)] \
        + walk(16, start=8 * BAR, step=E, pattern="LURD")[:32]
    return chart_of(rows, slot=slot, bpm=bpm)


def test_the_play_test_passage_is_cleaned_up():
    """Phonk #2, Challenge, ticks 5504..6112: 12ths with 0.4 to 3.7 s around them, two 16ths among
    them. Every 12th has a sound on it; the 16th four ticks away is the same sound to the ear."""
    offs = [32, 128, 252, 300, 496, 544, 592, 640]         # 12th, 12th, 16th, 16th, then four 12ths a beat apart
    ch = sparse_chart(offs)
    run = real_run(ch)
    assert [c["start_tick"] - 4 * BAR for c in cues_of(run, "stray_snap")] == [32, 128, 496, 544, 592, 640]
    before = measured(run)
    out = run.run()
    after = measured(out)
    assert (before["stray_snaps"], after["stray_snaps"]) == (6, 0)
    left = [r.tick - 4 * BAR for r in out.cm.rows if 4 * BAR <= r.tick < 8 * BAR]
    assert all(snap_of(t) in (4, 8, 16) for t in left)
    assert {252, 300} <= set(left)                                             # the two 16ths were no part of it
    moved = [e for e in out.edits if e["accepted"] and e["pass"] == "P02_layer" and "stray 12th" in (e["note"] or "")]
    assert len(moved) == 6 and all(o["op"] == "move" for e in moved for o in e["ops"])
    for e in moved:                                                            # each within reach of where it was
        assert all(abs(o["tick"] - t0) <= 24 for o in e["ops"] for t0 in [min(offs, key=lambda x: abs(4 * BAR + x - o["tick"])) + 4 * BAR])
    assert after["notes"] == before["notes"]


def test_a_stray_step_under_a_hold_is_cleaned_up_too():
    """Stick Around For Me and Tired, Challenge: 12ths tapped while another panel is held."""
    rows = walk(16, step=E, pattern="LURD")[:32] + [(4 * BAR, [("L", "hold", 3 * Q)]), (4 * BAR + Q + 2 * T12, "R"),
                                                    (4 * BAR + 2 * Q + 2 * T12, "U")] + walk(16, start=8 * BAR, step=E, pattern="LURD")[:32]
    ch = chart_of(sorted(rows, key=lambda r: r[0]), slot="challenge", bpm=FAST)
    run = real_run(ch)
    assert [c["start_tick"] - 4 * BAR for c in cues_of(run, "stray_snap")] == [Q + 2 * T12, 2 * Q + 2 * T12]
    before = measured(run)
    out = run.run()
    after = measured(out)
    assert (before["stray_snaps"], after["stray_snaps"]) == (2, 0)
    assert after["hard_faults"] <= before["hard_faults"] and after["hold_hops"] == 0
    assert [n for n in out.chart.notes if n.tick == 4 * BAR and n.type in LONG_TYPES]          # the hold is as it was
    under = [r.tick - 4 * BAR for r in out.cm.rows if 4 * BAR < r.tick < 4 * BAR + 3 * Q]
    assert under and all(snap_of(t) in (4, 8, 16) for t in under)


def test_with_no_sound_on_the_grid_within_reach_it_goes():
    ch = sparse_chart([32, 128], bpm=100.0)                # at 100 BPM four ticks are 0.05 s: another sound
    run = real_run(ch)
    out = run.run()
    assert [r.tick for r in out.cm.rows if 4 * BAR <= r.tick < 8 * BAR] == []
    gone = [e for e in out.edits if e["accepted"] and e["pass"] == "P02_layer"]
    assert len(gone) == 2 and all(o["op"] == "remove" for e in gone for o in e["ops"])
    assert all("so it goes" in e["note"] for e in gone)


def test_the_clean_up_is_a_rule_and_can_be_switched_off():
    off = real_run(sparse_chart([32, 128]), sets=["pass.P02_layer.clean_stray_snaps=false"]).run()
    assert measured(off)["stray_snaps"] == 2
    none = real_run(sparse_chart([32, 128]), sets=["cues.stray_snaps=off"])
    assert cues_of(none, "stray_snap") == [] and measured(none.run())["stray_snaps"] == 2
    kept = [e for e in real_run(sparse_chart([32, 128])).run().edits if e["accepted"] and e["pass"] == "P02_layer"]
    assert kept and all(e["bible_id"] == "simplify" for e in kept)


def test_no_edit_may_leave_a_stray_twelfth():
    ch = sparse_chart([0, 96, 192])
    run = real_run(ch, sets=["limits.edit_budget=1.0", "gate.density.state=off"])
    note = [n for n in run.chart.notes if n.tick == 4 * BAR + 96][0]
    ev = run.evaluate(Proposal("P09_feel", None, "syncopation", margin=False,
                               slots=[Slot(4 * BAR + 96 + 2 * T12, note_ids=(note.id,), keep=note.column)]))
    assert ev.gate == "hazard" and "12th" in ev.reason


def test_no_edit_may_leave_a_flam():
    """What v0.2.1 did at ticks 1344 -> 1356: a step an 8th after a quarter was moved up against it,
    onto the loudest hit of the bar. The song there: a quiet hat on the beat, a snare and an accent a
    16th later. Loud or not, the step on the beat is already there, and the two are a flam."""
    ch = sparse_chart([0, 96, 96 + E, 96 + E + 3 * S + Q, 480])
    m = song(ch)
    m["onsets"] += onsets_on(ch, [4 * BAR + 96 + S], strength=1.0)
    m["drums"] = [drum(ch, 4 * BAR + 96, "hat", 0.26, 0.41), drum(ch, 4 * BAR + 96 + S, "snare", 0.72, 0.69)]
    m["accents"] = [{"tick": 4 * BAR + 96 + S, "kind": "hit", "strength": 0.82, "confidence": 0.67, "backend": "dsp"}]
    run = real_run(ch, m, sets=["limits.edit_budget=1.0", "gate.density.state=off"])
    note = [n for n in run.chart.notes if n.tick == 4 * BAR + 96 + E][0]
    ev = run.evaluate(Proposal("P09_feel", None, "syncopation", margin=False,
                               slots=[Slot(4 * BAR + 96 + S, note_ids=(note.id,), keep=note.column)]))
    assert ev.gate == "hazard" and "flam" in ev.reason
    assert "snap_consistency" in config.resolve()["gates"]["hazard"]["always"]


# ------------------------------------------------------------------------------------------------
# 4. More jumps than the budget
# ------------------------------------------------------------------------------------------------
def jumpy_chart(n_jumps=12, bars=24, slot="challenge", bpm=120.0, on=None):
    """`bars` bars of quarter notes; `n_jumps` of them are jumps (`on`: their row numbers)."""
    rows = walk(4 * bars, pattern="LDUR")
    on = list(on) if on is not None else [8 * k + 4 for k in range(n_jumps)]
    shapes = ["LR", "DU", "LR", "DU"]
    for k, i in enumerate(on):
        rows[i] = (rows[i][0], shapes[k % 4])
    return chart_of(rows, slot=slot, bpm=bpm), [rows[i][0] for i in on]


def rate(m) -> float:
    return 100.0 * m["jumps"] / m["notes"]


def test_how_many_have_to_go():
    assert jumps_to_demote(12, 108, 8.5) == 4              # 8 of 104 notes is 7.7; 9 of 105 would be 8.6
    assert jumps_to_demote(8, 104, 8.5) == 0
    assert jumps_to_demote(3, 3, 0.0) == 3


@pytest.mark.parametrize("profile, cap", [("sm_casual", 8.0), ("ddr", 8.0), ("itg_tech", 8.0), ("itg_stamina", 4.0)])
def test_a_chart_over_its_jump_budget_is_thinned_to_just_over_it(profile, cap):
    assert jump_budget(config.resolve(profile=profile), load_bible_view(profile), profile, "challenge") == (cap, cap + 1.0, cap + 0.5)
    ch, _ = jumpy_chart()
    run = real_run(ch, profile=profile)
    before = measured(run)
    assert round(rate(before), 1) == 11.1 and cues_of(run, "jump_excess")
    out = run.run()
    after = measured(out)
    assert rate(after) <= cap + 0.5 + 1e-9                                      # down to the target ...
    assert rate(after) > cap - 1.5                                             # ... and not far under the budget
    assert after["hard_faults"] <= before["hard_faults"] and after["fast_repeats"] == 0
    took = [e for e in out.edits if e["accepted"] and e["pass"] == "P07_accents" and "single step" in (e["note"] or "")]
    assert took and all(e["bible_id"] == "anti_excess" for e in took)
    # one note of the jump goes; the other stays on one of the jump's own two panels
    for e in took:
        kinds = sorted(o["op"] for o in e["ops"])
        assert kinds in (["remove"], ["remove", "set_column"])


def load_bible_view(profile):
    cfg = config.resolve(profile=profile)
    return config.BibleView(load_bible(), cfg).for_slot("challenge")


def test_the_default_distance_weight_does_not_stop_it():
    assert config.resolve()["weights"]["distance"] == 1.5
    assert config.resolve()["passes"]["P07_accents"]["always_thin_excess_jumps"] is True
    ch, _ = jumpy_chart()
    off = real_run(ch, sets=["pass.P07_accents.always_thin_excess_jumps=false"]).run()
    assert round(rate(measured(off)), 1) == 11.1


def test_a_chart_a_little_over_is_left_alone():
    ch, _ = jumpy_chart(n_jumps=9)                         # 9 of 105 notes: 8.6, under the budget plus one
    run = real_run(ch)
    assert cues_of(run, "jump_excess") == []
    assert measured(run.run())["jumps"] == 9


def test_keyboard_has_no_jump_budget_to_keep():
    ch, _ = jumpy_chart()
    assert cues_of(real_run(ch, profile="keyboard"), "jump_excess") == []


def test_the_weakest_jumps_go_first():
    """Half the jumps sit on a downbeat with a crash on it; the others on a weak sound off the
    downbeat. The second half goes."""
    strong = [16 * k for k in range(6)]                    # rows on the downbeat of every fourth bar
    weak = [16 * k + 6 for k in range(6)]
    ch, _ = jumpy_chart(on=strong + weak)
    rows = ch.rows()
    loud = {rows[i].tick for i in strong}
    m = song(ch, onsets=[])
    m["onsets"] = onsets_on(ch, sorted(loud), strength=0.95) + onsets_on(ch, [r.tick for r in rows if r.tick not in loud], strength=0.3)
    m["accents"] = [{"tick": t, "kind": "crash", "strength": 0.9, "confidence": 0.9, "backend": "dsp"} for t in sorted(loud)]
    run = real_run(ch, m)
    cues = cues_of(run, "jump_excess")
    need = cues[0]["data"]["needed"]
    assert need == 4
    first = sorted(cues, key=lambda c: -c["raw"])[:need]
    assert {c["start_tick"] for c in first} <= {rows[i].tick for i in weak}
    out = run.run()
    still = {r.tick for r in out.cm.rows if len(r.cols) >= 2}
    assert loud <= still                                                       # every jump on a crash is still a jump


def test_a_jump_caught_in_a_jump_jack_goes_before_the_others():
    ch, ticks = jumpy_chart()
    run = real_run(ch)
    cm = run.cm

    class Stuck:                                           # the analysis, with one jump jack the repair could not fix
        events = list(run.analysis.events) + [type("E", (), {"kind": "jump_jack", "row": run.chart.row_index_at(ticks[7]),
                                                             "tick": ticks[7], "dt_s": 0.2})()]
    cm.analysis = Stuck
    cues = run.builder._jump_excess(cm)
    top = max(cues, key=lambda c: c["raw"])
    assert top["start_tick"] == ticks[7] and top["data"]["in_fault"]


def test_a_jump_with_a_hold_is_not_offered():
    ch, ticks = jumpy_chart()
    head = [n for n in ch.notes if n.tick == ticks[0]][0]
    ch.apply([{"op": "retype", "note_id": head.id, "type": "hold", "length_ticks": Q // 2}])
    run = real_run(ch)
    assert ticks[0] not in {c["start_tick"] for c in cues_of(run, "jump_excess")}


# ------------------------------------------------------------------------------------------------
# 5. The last two measures, and sections that already step alike
# ------------------------------------------------------------------------------------------------
def ending(energy_end=0.2, alike=False):
    """Two occurrences of one four-bar section. The first has 8ths in its last two bars; the repeat,
    which ends the chart, has quarters there (and the music fades: `energy_end`). The song plays the
    8ths both times. With `alike`, the two differ by a single 8th."""
    first = walk(8) + walk(8, start=2 * BAR, step=E, pattern="LDUR")
    second = walk(8, start=4 * BAR) + walk(8, start=6 * BAR)
    if alike:
        first = walk(16, pattern="LRLR")
        second = walk(16, start=4 * BAR, pattern="LRLR") + [(7 * BAR + 3 * Q + E, "L")]
    ch = chart_of(sorted(first + second), slot="hard")
    sound = [t for t in range(0, 8 * BAR, E)]
    m = empty_map(ch, sections=sections(8, 4, energies=[0.7, energy_end], repeats={"S1": "S0"}), onsets=onsets_on(ch, sound))
    m["energy"]["per_beat"] = [0.7] * 16 + [0.7] * 8 + [energy_end] * 8
    return ch, m


FREE = ["limits.edit_budget=1.0", "gate.density.state=off", "pass.P04_consistency.leave_alone_similarity=0"]


def copied_in(run, pid, zone) -> list:
    """Ticks in the zone where an accepted edit of the pass put a step that was not there."""
    return sorted(o["tick"] for e in run.edits if e["accepted"] and e["pass"] == pid
                  for o in e["ops"] if o["op"] in ("add", "move") and o["tick"] >= zone)


def test_the_consistency_pass_copies_nothing_into_a_fading_ending():
    """Blind pair 07, Hard, ticks 9096..9156: P04 copied an earlier section's rhythm into the
    closing bar, and P01 then had a stumble to clear there."""
    ch, m = ending()
    run = make_run(ch, m, bible=load_bible(), sets=FREE)
    zone = run.base_last_tick - 2 * BAR
    cues = [c for c in cues_of(run, "section_repeat") if c["status"] == "unmet" and c["data"]["bar"] >= 2]
    assert cues
    for cue in cues:
        props = P["P04_consistency"].propose(run, cue)
        assert all(not writes_into_outro(run, p.slots) for p in props)
        assert all(s.tick < zone for p in props for s in p.slots)              # the other direction is still on offer
    out = run.run()
    assert copied_in(out, "P04_consistency", zone) == []
    # with the freeze off, the pass does write there: the test bites
    loose = make_run(*ending(), bible=load_bible(), sets=FREE + ["pass.P04_consistency.outro_freeze=false"])
    wrote = [p for c in cues_of(loose, "section_repeat") if c["status"] == "unmet" and c["data"]["bar"] >= 2
             for p in P["P04_consistency"].propose(loose, c) if any(s.tick >= zone for s in p.slots)]
    assert wrote


def test_a_loud_ending_is_not_frozen():
    ch, m = ending(energy_end=0.8)
    run = make_run(ch, m, bible=load_bible(), sets=FREE)
    zone = run.base_last_tick - 2 * BAR
    props = [p for c in cues_of(run, "section_repeat") if c["status"] == "unmet" and c["data"]["bar"] >= 2
             for p in P["P04_consistency"].propose(run, c)]
    assert any(s.tick >= zone for p in props for s in p.slots)


def test_what_counts_as_writing_into_the_ending():
    ch, m = ending()
    run = make_run(ch, m, bible=load_bible(), sets=FREE)
    last = run.base_last_tick                              # the last quarter of bar 7
    zone = last - 2 * BAR
    assert zone == 6 * BAR - Q
    there = [n for n in run.chart.notes if n.tick == 6 * BAR + Q][0]
    early = [n for n in run.chart.notes if n.tick == BAR][0]
    assert writes_into_outro(run, [Slot(6 * BAR + E)])                         # a new step
    assert writes_into_outro(run, [Slot(6 * BAR + E, note_ids=(early.id,))])   # a step moved in
    assert not writes_into_outro(run, [Slot(6 * BAR + Q, note_ids=(there.id,))])   # a step that is there, re-panelled
    assert not writes_into_outro(run, [Slot(zone - E)])                        # before the last two measures
    assert not writes_into_outro(run, [Slot(zone + E)])                        # inside them, but the music is still loud there
    rule = load_bible().tolerance("outro_stumble")
    assert (rule["measures"], rule["max_energy"]) == (2, 0.5)                  # the stretch and the line are the outro rule's
    # no energy curve for the song: nothing is frozen
    bare = make_run(ch.copy(), empty_map(ch), bible=load_bible())
    assert not writes_into_outro(bare, [Slot(6 * BAR + E)])


def test_the_motif_pass_copies_nothing_into_a_fading_ending():
    ch, m = ending()
    run = make_run(ch, m, bible=load_bible(), sets=FREE)
    zone = run.base_last_tick - 2 * BAR
    cue = make_cue(run, "motif", 6 * BAR, 8 * BAR, motif="M0", reference=2 * BAR, length=2 * BAR, index=1, signature="x")
    props = P["P12_motifs"].propose(run, cue)
    assert all(not writes_into_outro(run, p.slots) for p in props)
    assert "last measures" in (cue.get("reason") or "")
    loose = make_run(*ending(), bible=load_bible(), sets=FREE + ["pass.P12_motifs.outro_freeze=false"])
    cue2 = make_cue(loose, "motif", 6 * BAR, 8 * BAR, motif="M0", reference=2 * BAR, length=2 * BAR, index=1, signature="x")
    assert any(s.tick >= zone and not s.note_ids for p in P["P12_motifs"].propose(loose, cue2) for s in p.slots)


def test_two_occurrences_that_already_step_alike_are_left_alone():
    """Blind pair 12, Hard: no hard fault in the base chart, and P04 still rewrote six windows."""
    ch, m = ending(alike=True)
    run = make_run(ch, m, bible=load_bible())
    assert run.base_similarity[(0, 1)] >= 0.82 and not run.base_fault_sections
    cues = [c for c in cues_of(run, "section_repeat") if c["status"] == "unmet"]
    assert cues
    for cue in cues:
        assert P["P04_consistency"].propose(run, cue) == []
        assert "already step alike" in cue["reason"]
    out = run.run()
    assert [e for e in out.edits if e["accepted"] and e["pass"] == "P04_consistency"] == []
    cfg = config.resolve()["passes"]["P04_consistency"]
    assert (cfg["leave_alone_similarity"], cfg["leave_alone_needs_clean"], cfg["outro_freeze"]) == (0.82, True, True)
    # the guard off: the pass reconciles the bar as before
    loose = make_run(*ending(alike=True), bible=load_bible(), sets=["pass.P04_consistency.leave_alone_similarity=0"])
    assert any(P["P04_consistency"].propose(loose, c) for c in cues_of(loose, "section_repeat") if c["status"] == "unmet")


def test_sections_that_differ_more_are_still_reconciled():
    ch, m = ending(energy_end=0.8)
    run = make_run(ch, m, bible=load_bible())
    assert run.base_similarity[(0, 1)] < 0.82
    assert any(P["P04_consistency"].propose(run, c) for c in cues_of(run, "section_repeat") if c["status"] == "unmet")


def test_a_hard_fault_in_either_section_lifts_the_guard():
    ch, m = ending(alike=True)
    run = make_run(ch, m, bible=load_bible())
    run.base_fault_sections = {1}
    assert any(P["P04_consistency"].propose(run, c) for c in cues_of(run, "section_repeat") if c["status"] == "unmet")
    by_likeness = make_run(*ending(alike=True), bible=load_bible(), sets=["pass.P04_consistency.leave_alone_needs_clean=false"])
    by_likeness.base_fault_sections = {1}
    assert not any(P["P04_consistency"].propose(by_likeness, c) for c in cues_of(by_likeness, "section_repeat")
                   if c["status"] == "unmet")


# ------------------------------------------------------------------------------------------------
# The ITG profiles' distance weight
# ------------------------------------------------------------------------------------------------
def test_the_itg_profiles_weigh_distance_at_04():
    for profile in ("itg_tech", "itg_stamina"):
        assert config.resolve(profile=profile)["weights"]["distance"] == 0.4
    for profile in (None, "sm_casual", "ddr", "keyboard"):
        assert config.resolve(profile=profile)["weights"]["distance"] == 1.5


def test_the_lead_in_rule_is_still_every_pad_edits():
    for profile in PAD + ("keyboard",):
        assert "no_lead_in" in config.resolve(profile=profile)["gates"]["hazard"]["always"]
