"""Each pass, on a small chart with a hand-made cue: the proposed edit has the expected shape
(design: Correctness tests / Each pass)."""
from __future__ import annotations

from helpers import E, Q, S, chart_of, cols_at, empty_map, make_cue, make_run, onsets_on, sections, walk
from polisher import passes
from polisher.model import HOLD, MINE, ROLL, TPM
from stub_bible import StubBible

P = passes.build()


def best(run, pid, cue):
    """Evaluate the pass's candidates for `cue` and apply the best one that passes every gate."""
    props = P[pid].propose(run, cue)
    evs = [run.evaluate(p, cue, need_analysis=P[pid].needs_analysis) for p in props]
    good = [e for e in evs if e.reason is None and P[pid].accepts(run, e)]
    assert good, [(e.gate, e.reason, round(e.delta, 4)) for e in evs] or "no proposals"
    top = max(good, key=lambda e: e.delta)
    run.record(top, True)
    run.commit(top)
    return top


def test_every_pass_is_registered_in_run_order():
    from polisher.config import PASS_IDS
    assert tuple(P) == PASS_IDS and all(P[i].id == i for i in P)


def test_p00_repairs_a_fault_by_repaneling_only():
    # at Beginner a crossover is denied: L D R D L forces one
    bible = StubBible(deny=[("crossover", "beginner")])
    rows = walk(8, pattern="LRLR") + [(8 * Q, "L"), (9 * Q, "D"), (10 * Q, "R"), (11 * Q, "D"), (12 * Q, "L")] \
        + walk(8, start=13 * Q, pattern="RLRL")
    run = make_run(chart_of(rows, slot="beginner"), bible=bible)
    faults = [c for c in run.cues if c["type"] == "flow_fault"]
    assert faults, "the base chart should have a fault to repair"
    n0 = len(run.chart.notes)
    ev = best(run, "P00_flow_repair", faults[0])
    assert {o["op"] for o in ev.ops} == {"set_column"}
    assert len(run.chart.notes) == n0 and len(run.analysis.faults) < len(run.base_analysis.faults)


def test_p01_clears_a_silence():
    ch = chart_of(walk(48))
    m = empty_map(ch, silences=[{"start_tick": 8 * Q, "end_tick": 12 * Q, "kind": "silence", "confidence": 1.0,
                                 "backend": "dsp"}])
    run = make_run(ch, m)
    cue = [c for c in run.cues if c["type"] == "silence"][0]
    assert cue["status"] == "unmet"
    ev = best(run, "P01_rests", cue)
    assert {o["op"] for o in ev.ops} == {"remove"} and len(ev.ops) == 4
    assert not run.chart.notes_in(8 * Q, 12 * Q)


def test_p01_thins_a_dropout_to_the_beat():
    ch = chart_of(walk(8) + walk(4, start=8 * Q, step=E, pattern="LRLR") + walk(8, start=12 * Q), slot="hard")
    run = make_run(ch)
    cue = make_cue(run, "dropout", 8 * Q, 12 * Q)
    props = P["P01_rests"].propose(run, cue)
    assert len(props) == 1 and len(props[0].removes) == 4
    assert all(run.chart.by_id(i).tick % Q == E for i in props[0].removes)


def test_p02_removes_or_moves_a_step_with_no_sound():
    ch = chart_of(walk(16) + [(16 * Q + S, "L")] + walk(8, start=17 * Q), slot="hard")
    heard = [t for t in range(0, 25 * Q, Q)]
    run = make_run(ch, empty_map(ch, onsets=onsets_on(ch, heard)))
    cue = [c for c in run.cues if c["type"] == "overstep"]
    assert len(cue) == 1 and cue[0]["start_tick"] == 16 * Q + S
    ev = best(run, "P02_layer", cue[0])
    assert ev.ops[0]["op"] in ("remove", "move")
    assert cols_at(run.chart, 16 * Q + S) == ""


def test_p02_keeps_the_pulse_at_low_difficulty():
    ch = chart_of(walk(24), slot="easy")
    heard = [t for t in range(0, 24 * Q, Q) if t != 10 * Q]
    run = make_run(ch, empty_map(ch, onsets=onsets_on(ch, heard)))
    cue = [c for c in run.cues if c["type"] == "overstep"][0]
    assert P["P02_layer"].propose(run, cue) == [] and "pulse" in cue["reason"]


def test_p03_adds_steps_on_the_strongest_unused_sounds():
    ch = chart_of(walk(32), slot="hard", meter=4)
    run = make_run(ch, empty_map(ch, onsets=onsets_on(ch, range(0, 32 * Q, E))))
    cue = make_cue(run, "energy_level", 4 * TPM, 5 * TPM, band=[6, 9], bar=4, section=0, direction="thicken", energy=0.9)
    ev = best(run, "P03_density", cue)
    adds = [o for o in ev.ops if o["op"] == "add"]
    assert len(adds) == 2 and all(o["tick"] % Q == E for o in adds)


def test_p03_thins_the_weakest_steps_first():
    ch = chart_of(walk(8) + walk(4, start=8 * Q, step=E, pattern="LDUR") + walk(8, start=12 * Q), slot="hard")
    run = make_run(ch, empty_map(ch, onsets=onsets_on(ch, range(0, 20 * Q, Q))))
    cue = make_cue(run, "energy_level", 2 * TPM, 3 * TPM, band=[2, 6], bar=2, section=0, direction="thin", energy=0.1)
    props = P["P03_density"].propose(run, cue)
    assert props and all(run.chart.by_id(i).tick % Q == E for i in props[0].removes)


def test_p03_clears_the_beat_before_a_drop():
    ch = chart_of(walk(8) + [(8 * Q - E, "U")] + walk(8, start=8 * Q), slot="hard")
    run = make_run(ch)
    cue = make_cue(run, "drop", 7 * Q, 8 * Q + 1, tick=8 * Q, resolves="drop")
    props = P["P03_density"].propose(run, cue)
    assert len(props) == 1 and [run.chart.by_id(i).tick for i in props[0].removes] == [8 * Q - E]


def test_p04_gives_a_repeat_the_same_rhythm():
    first = walk(4) + [(4 * Q + E, "U")] + walk(4, start=5 * Q)[:3]          # bar 1 has an 8th pickup
    second = walk(8, start=4 * TPM)                                           # the repeat does not
    ch = chart_of(first + second, slot="hard")
    m = empty_map(ch, sections=sections(8, 4, repeats={"S1": "S0"}), onsets=onsets_on(ch, [n.tick for n in ch.notes][:9]))
    # v0.3 leaves two occurrences that already step this alike alone (test_v03.py); that guard is off here
    run = make_run(ch, m, sets=["passes.P04_consistency.leave_alone_similarity=0"])
    cues = [c for c in run.cues if c["type"] == "section_repeat" and c["status"] == "unmet"]
    assert cues
    best(run, "P04_consistency", cues[0])
    assert run.cm.section_signature(0)[cues[0]["data"]["bar"]] == run.cm.section_signature(1)[cues[0]["data"]["bar"]]


def test_p05_turns_the_step_at_a_sustain_into_a_hold():
    ch = chart_of(walk(8) + [(8 * Q, "L")] + walk(8, start=12 * Q), slot="medium")
    run = make_run(ch)
    cue = make_cue(run, "sustain", 8 * Q, 11 * Q, **{"as": "hold", "beats": 3.0, "rail": False})
    ev = best(run, "P05_holds", cue)
    holds = [n for n in run.chart.notes if n.type == HOLD]
    assert len(holds) == 1 and holds[0].tick == 8 * Q and holds[0].length_ticks >= 2 * Q
    assert any(o["op"] == "retype" for o in ev.ops) and cue["status"] == "unmet"


def test_p05_adds_a_hold_where_the_chart_is_silent():
    ch = chart_of(walk(8) + walk(8, start=16 * Q), slot="medium")
    run = make_run(ch)
    cue = make_cue(run, "sustain", 9 * Q, 13 * Q, **{"as": "hold", "beats": 4.0, "rail": False})
    ev = best(run, "P05_holds", cue)
    assert [o["op"] for o in ev.ops] == ["add"] and ev.ops[0]["type"] == HOLD


def test_p06_places_a_roll_and_takes_out_what_it_covers():
    ch = chart_of(walk(8) + walk(1, start=8 * Q, step=S, pattern="LRLR") + walk(8, start=10 * Q), slot="challenge")
    run = make_run(ch, profile="itg_tech")
    cue = make_cue(run, "drum_roll", 8 * Q, 9 * Q + E, **{"as": "roll", "target": 10 * Q})
    props = P["P06_rolls"].propose(run, cue)
    assert len(props) == 1 and props[0].slots[0].type == ROLL and len(props[0].removes) == 3


def test_p07_makes_a_jump_on_an_accent_with_a_legal_shape():
    ch = chart_of(walk(32, pattern="LRLR"), slot="beginner")
    run = make_run(ch)
    cue = make_cue(run, "crash", 16 * Q)
    best(run, "P07_accents", cue)
    assert cols_at(run.chart, 16 * Q) == "LR"


def test_p07_leaves_an_accent_off_the_grid_alone():
    run = make_run(chart_of(walk(32), slot="easy"))
    cue = make_cue(run, "accent", 16 * Q + S)
    assert P["P07_accents"].propose(run, cue) == [] and "grid" in cue["reason"]


def test_p07_keyboard_writes_a_chord():
    run = make_run(chart_of(walk(32), slot="hard"), profile="keyboard")
    cue = make_cue(run, "crash", 16 * Q)
    best(run, "P07_accents", cue)
    assert len(cols_at(run.chart, 16 * Q)) == 3


def test_p08_puts_a_repeated_sound_on_one_panel():
    ch = chart_of(walk(8, pattern="LRLR") + [(8 * Q, "U"), (9 * Q, "D")] + walk(8, start=10 * Q, pattern="LRLR"), slot="medium")
    run = make_run(ch, sets=["gate.budget.state=off"])     # 18 notes: one jack is already over 2 per 100
    cue = make_cue(run, "repeat_hit", 8 * Q, 9 * Q + 1, ticks=[8 * Q, 9 * Q], step=Q)
    props = P["P08_repeats"].propose(run, cue)
    assert props and all(len(p.slots) == 1 for p in props[:2])
    best(run, "P08_repeats", cue)
    assert cols_at(run.chart, 8 * Q) == cols_at(run.chart, 9 * Q)


def test_p09_moves_a_stray_step_onto_an_offbeat_accent():
    ch = chart_of(walk(8) + [(8 * Q + S, "U")] + walk(8, start=9 * Q), slot="hard")
    run = make_run(ch, empty_map(ch, onsets=onsets_on(ch, list(range(0, 17 * Q, Q)) + [8 * Q + E])))
    cue = make_cue(run, "syncopation", 8 * Q + E)
    ev = best(run, "P09_feel", cue)
    assert [o["op"] for o in ev.ops] == ["move"] and cols_at(run.chart, 8 * Q + E) != ""


def test_p09_swings_straight_eighths():
    ch = chart_of(walk(8, step=E, pattern="LRLR"), slot="hard")
    run = make_run(ch)
    cue = make_cue(run, "swing", 0, 8 * Q)
    props = P["P09_feel"].propose(run, cue)
    assert len(props) == 1 and all(s.tick % Q == 2 * Q // 3 for s in props[0].slots)


def test_p10_writes_a_run_into_a_fill():
    ch = chart_of(walk(15) + walk(8, start=16 * Q), slot="hard")
    run = make_run(ch)
    slots = [15 * Q + k * S for k in range(4)]
    cue = make_cue(run, "fill", 15 * Q, 16 * Q + 1, slots=slots, rate=16, target=16 * Q, step=S)
    props = P["P10_fills"].propose(run, cue)
    assert props[0].bible_id in ("triple", "staircase") and len(props[0].slots) == 4
    pinned = [p for p in props if p.bible_id == "staircase" and all(s.col is not None for s in p.slots)]
    assert pinned and [s.col for s in pinned[0].slots] == [0, 1, 2, 3]


def test_p11_fills_a_bar_of_driving_percussion():
    ch = chart_of(walk(16, step=E, pattern="LDUR"), slot="challenge")
    run = make_run(ch, profile="itg_stamina")
    cue = make_cue(run, "drive", 4 * Q, 8 * Q, slots=16, bar=1)
    props = P["P11_streams"].propose(run, cue)
    new = [s for s in props[0].slots if not s.note_ids]
    kept = [s for s in props[0].slots if s.note_ids]
    assert len(props) == 1 and len(new) == 8 and all(s.tick % E == S for s in new)
    # the eight steps already in the bar go along as soft pins, so the feet can come out alternating
    assert len(kept) == 8 and all(s.keep is not None and s.tick % E == 0 for s in kept)
    easy = make_run(chart_of(walk(16, step=E, pattern="LDUR"), slot="easy"), profile="itg_stamina")
    cue2 = make_cue(easy, "drive", 4 * Q, 8 * Q, slots=16, bar=1)
    assert P["P11_streams"].propose(easy, cue2) == []


def test_p12_gives_a_motif_the_same_phrase():
    ref = [(0, "L"), (Q, "D"), (2 * Q, "U"), (3 * Q, "R")]
    other = [(8 * Q, "R"), (9 * Q, "L"), (10 * Q, "R"), (11 * Q, "L")]
    ch = chart_of(ref + walk(4, start=4 * Q, pattern="LRLR") + other + walk(8, start=12 * Q, pattern="RLRL"), slot="medium")
    run = make_run(ch)
    cue = make_cue(run, "motif", 8 * Q, 12 * Q, motif="M0", reference=0, length=4 * Q, index=1)
    best(run, "P12_motifs", cue)
    assert "".join(cols_at(run.chart, 8 * Q + k * Q) for k in range(4)) in ("LDUR", "RDUL")


def test_p13_leans_a_rising_line_to_the_right():
    ch = chart_of(walk(8, pattern="LRLR") + [(8 * Q, "R"), (9 * Q, "U"), (10 * Q, "D"), (11 * Q, "L")]
                  + walk(8, start=12 * Q, pattern="RLRL"), slot="medium")
    run = make_run(ch)
    cue = make_cue(run, "contour", 8 * Q, 11 * Q, direction=1, ticks=[8 * Q, 9 * Q, 10 * Q, 11 * Q])
    props = P["P13_contour"].propose(run, cue)
    assert len(props) == 1 and props[0].slots[0].x_target == -1.0 and props[0].slots[-1].x_target == 1.0
    best(run, "P13_contour", cue)
    assert cols_at(run.chart, 8 * Q) == "L" and cols_at(run.chart, 11 * Q) == "R"


def test_p14_turns_the_body_at_a_section_start_and_mirrors_an_answer():
    ch = chart_of(walk(8, pattern="LURU") + walk(8, start=8 * Q, pattern="LURU") + walk(8, start=16 * Q, pattern="LURU"),
                  slot="hard")
    run = make_run(ch, profile="ddr")
    cue = make_cue(run, "section_start", 8 * Q, 8 * Q + TPM, label="B")
    props = P["P14_bodyflow"].propose(run, cue)
    assert props and all(s.facing is not None for s in props[0].slots)
    call = make_cue(run, "call_response", 16 * Q, 20 * Q, call=8 * Q, length=4 * Q)
    props = P["P14_bodyflow"].propose(run, call)
    assert len(props) == 1 and [s.col for s in props[0].slots] == [3, 0]    # L answers as R, R as L; U stays


def test_p14_light_strength_skips_plain_phrases():
    run = make_run(chart_of(walk(16), slot="hard"))                           # sm_casual: light
    cue = make_cue(run, "phrase", 8 * Q, 12 * Q)
    assert P["P14_bodyflow"].propose(run, cue) == [] and "light" in cue["reason"]


def test_p15_writes_a_marked_footswitch():
    ch = chart_of(walk(8, pattern="LRLR") + [(8 * Q, "U"), (8 * Q + E, "R")] + walk(8, start=9 * Q, pattern="LRLR"), slot="challenge")
    run = make_run(ch, profile="itg_tech", bible=StubBible(marked_only=("footswitch", "sideswitch")))
    cue = make_cue(run, "tech_spot", 8 * Q, 8 * Q + E + 1, ticks=[8 * Q, 8 * Q + E], kind="footswitch")
    ev = best(run, "P15_tech", cue)
    assert any(o["op"] == "add" and o["type"] == MINE for o in ev.ops)
    assert cols_at(run.chart, 8 * Q) == cols_at(run.chart, 8 * Q + E)
    assert any(e.kind.endswith("switch_marked") for e in run.analysis.events)


def test_p16_places_a_mine_after_a_cut_off():
    ch = chart_of(walk(8, pattern="LRLR") + walk(8, start=12 * Q, pattern="LRLR"), slot="hard")
    run = make_run(ch, profile="keyboard")
    cue = make_cue(run, "cutoff", 7 * Q)
    ev = best(run, "P16_mines", cue)
    assert ev.ops == [{"op": "add", "tick": 7 * Q + E, "column": 3, "type": MINE, "length_ticks": 0, "note_id": ev.ops[0]["note_id"]}]


def test_p17_breaks_up_a_repeated_figure():
    ch = chart_of(walk(16, pattern="LDUR"), slot="medium")
    run = make_run(ch)
    cues = [c for c in run.cues if c["type"] == "blandness"]
    assert cues and cues[0]["status"] == "unmet"
    props = P["P17_variety"].propose(run, cues[0])
    assert props and all(s.note_ids and s.col is not None for s in props[0].slots)


def test_p18_removes_what_the_slot_does_not_allow():
    ch = chart_of(walk(8, pattern="LRLR") + [(8 * Q, "LD"), (10 * Q, "R"), (10 * Q + S, "U")] + walk(8, start=11 * Q, pattern="LRLR"),
                  slot="beginner")
    run = make_run(ch)
    props = P["P18_difficulty"].sweep(run, 0)
    notes = sorted(p.note for p in props)
    assert len(props) == 2 and "16th" in notes[0] and "jump shape" in notes[1]
    run.run()
    assert cols_at(run.chart, 10 * Q + S) == "" and cols_at(run.chart, 8 * Q) in ("LR", "DU")


def test_p19_sweeps_what_is_left():
    bible = StubBible(deny=[("crossover", "beginner")])
    rows = walk(8, pattern="LRLR") + [(8 * Q, "L"), (9 * Q, "D"), (10 * Q, "R"), (11 * Q, "D"), (12 * Q, "L")] \
        + walk(8, start=13 * Q, pattern="RLRL")
    run = make_run(chart_of(rows, slot="beginner"), bible=bible, sets=["pass.P00_flow_repair.state=off"])
    assert run.base_analysis.faults
    run.run()
    assert run.analysis.faults == [] and any(e["pass"] == "P19_final_flow" and e["accepted"] for e in run.edits)


def test_a_staccato_hit_is_a_cue_only_for_a_profile_that_asks_for_it():
    """Design: `staccato` cues come from the onsets detector and feed P16_mines."""
    chart = chart_of(walk(32))
    m = empty_map(chart)
    m["onsets"] = onsets_on(chart, [n.tick for n in chart.notes], strength=0.3)
    loud = 8 * Q                                             # one loud hit, then a beat with nothing near as loud
    m["onsets"] = [o for o in m["onsets"] if not loud <= o["tick"] <= loud + Q]
    m["onsets"] += onsets_on(chart, [loud], strength=0.95) + onsets_on(chart, [loud + 12], strength=0.1)
    m["onsets"].sort(key=lambda o: o["tick"])
    kb = make_run(chart, m, profile="keyboard")
    hits = [c for c in kb.cues if c["type"] == "staccato"]
    assert [c["start_tick"] for c in hits] == [loud] and hits[0]["pass"] == "P16_mines"
    assert hits[0]["candidates"] == ["mine"] and hits[0]["status"] == "unmet"
    ev = best(kb, "P16_mines", hits[0])
    assert ev is not None and [op["type"] for op in ev.ops if op["op"] == "add"] == ["mine"]
    assert not [c for c in make_run(chart, m).cues if c["type"] == "staccato"]       # the default profile: none
    m["sustains"] = [{"start_tick": loud, "end_tick": loud + 4 * Q, "layer": "mid", "pitch": None, "strength": 0.8,
                      "confidence": 0.8, "backend": "dsp"}]
    assert not [c for c in make_run(chart, m, profile="keyboard").cues if c["type"] == "staccato"]   # it rings on
