"""The pattern detectors (FR-22, FR-24): every Step Bible ID has one, each finds its golden
positive and passes its near-miss under every footing model the case names, the thresholds come
from the Bible data, and the whole set is fast and repeatable."""
from __future__ import annotations

import copy
import time

import pytest
import yaml

import golden_patterns as G
from polisher import config, footmodel, patterns
from polisher.bible import BIBLE_PATH, Bible, load_bible
from polisher.model import TPB, Chart
from polisher.patterns import DETECTORS, Instance, PatternContext, PatternError, context_for, detect, detect_all

NEEDS_SONG_MAP = ("simplify", "consistency", "variation", "layer", "accent", "pitch", "anti_overstep",
                  "anti_layer_hop", "anti_gimmick", "anti_same_thrice", "anti_fake_difficulty", "anti_dump")
FOOTING_ONLY = ("candle", "crossover", "crossover_sweep", "spin", "doublestep", "footswitch", "sideswitch",
                "kickswitch", "bracket", "sway", "reversal", "mirrored_flow", "rail_tricky", "anti_doublestep",
                "anti_ambiguity", "anti_candle_stream")


@pytest.fixture(scope="module")
def bible() -> Bible:
    return load_bible()


def patched(changes: dict) -> Bible:
    """The shipped Bible with {bible id: {detect key: value}} laid over it (None removes a key)."""
    out = load_bible()
    for bible_id, over in changes.items():
        block = out.entries[bible_id]["detect"]
        for key, value in over.items():
            if value is None:
                block.pop(key, None)
            else:
                block[key] = value
    return out


def chart_of(rows, slot: str = "hard", timing: dict | None = None) -> Chart:
    chart = Chart.from_rows(list(rows), slot=slot)
    if timing is not None:
        chart.timing = timing
    return chart


def context(rows, bible, model=G.ALT, **kw) -> PatternContext:
    slot = kw.pop("slot", "hard")
    timing = kw.pop("timing", None)
    return context_for(chart_of(rows, slot, timing), bible, model, **kw)


def case_context(case: G.Case, bible, model: str) -> PatternContext:
    return context(case.rows, patched(case.patch) if case.patch else bible, model, slot=case.slot, timing=case.timing,
                   songmap=case.songmap, profile=case.profile, footing_overrides=case.footing)


def busy_rows(n_notes: int = 2000, seed: int = 7) -> list:
    """A long, legal, repeatable chart with a bit of everything: 16ths, 24ths, jumps, holds, mines."""
    state = seed

    def rnd(k: int) -> int:
        nonlocal state
        state = (state * 1103515245 + 12345) % (1 << 31)
        return (state >> 8) % k

    rows, tick, notes, held, held_end = [], 0, 0, None, -1
    while notes < n_notes:
        roll = rnd(100)
        holding = tick <= held_end
        free = [c for c in "LDUR" if not (holding and c == held)]
        if roll < 8 and not holding:
            a = rnd(4)
            b = (a + 1 + rnd(3)) % 4
            rows.append((tick, "".join("LDUR"[c] for c in sorted((a, b)))))
            notes += 2
        elif roll < 11 and not holding:
            held, length = "LDUR"[rnd(4)], TPB * (1 + rnd(3))
            held_end = tick + length
            rows.append((tick, [(held, "hold", length)]))
            notes += 1
        elif roll < 13:
            rows.append((tick, free[rnd(len(free))]))
            rows.append((tick + 6, "M" + free[rnd(len(free))]))
            notes += 1
        else:
            rows.append((tick, free[rnd(len(free))]))
            notes += 1
        tick += (12, 12, 12, 24, 24, 48, 8, 96)[rnd(8)]
    return rows


def shape(found) -> list:
    return [(x.id, x.start_tick, x.end_tick, tuple(x.rows), tuple(x.notes), repr(sorted(x.info.items()))) for x in found]


# ---- coverage ------------------------------------------------------------------------------------
def test_every_bible_id_has_a_detector(bible):
    assert set(DETECTORS) == set(bible.ids)
    assert len(DETECTORS) == 65
    assert {bible.detect(i)["kind"] for i in bible.ids} <= set(patterns.KINDS)


def test_every_bible_id_has_a_positive_and_a_near_miss(bible):
    positives = {c.id for c in G.CASES if c.kind == "positive"}
    near_misses = {c.id for c in G.CASES if c.kind == "near_miss"}
    assert positives == near_misses == set(bible.ids) - G.ALWAYS_EMPTY
    for case in G.CASES:
        counts = case.expected().values()
        assert set(case.expected()) <= set(G.MODELS)
        if case.kind == "positive":
            assert max(counts) >= 1, case.name
        else:
            assert min(counts) == 0, case.name


def test_footing_dependent_ids_are_tested_under_both_pad_models():
    for bible_id in FOOTING_ONLY:
        for kind in ("positive", "near_miss"):
            models = set()
            for case in G.CASES:
                if case.id == bible_id and case.kind == kind:
                    models |= set(case.expected())
            assert {G.ALT, G.FF} <= models, (bible_id, kind)
    for bible_id in ("hand", "quad", "jumpstream", "handstream", "chordjack"):
        assert any(G.HANDS in c.expected() for c in G.CASES if c.id == bible_id and c.kind == "positive")


# ---- the golden snippets -------------------------------------------------------------------------
GOLDEN = [(case, model) for case in G.CASES for model in case.expected()]


@pytest.mark.parametrize("case, model", GOLDEN, ids=[f"{c.id}-{c.kind}-{m}-{c.name[:44]}" for c, m in GOLDEN])
def test_golden(bible, case, model):
    ctx = case_context(case, bible, model)
    found = detect(case.id, ctx)
    told = [(x.start_tick, x.end_tick, x.rows, x.info) for x in found]
    assert len(found) == case.expected()[model], f"{case.id} / {case.name} / {model}: {told}"
    wanted = dict(case.info.get("*", {}), **case.info.get(model, {})) if found else {}
    for key, value in wanted.items():
        assert found[0].info.get(key) == value, f"{case.id} / {case.name} / {model}: info[{key!r}] in {found[0].info}"
    note_ids = {n.id for n in ctx.chart.notes}
    for x in found:
        assert isinstance(x, Instance) and x.id == case.id
        assert 0 <= x.start_tick <= x.end_tick
        assert x.rows == sorted(set(x.rows)) and all(0 <= i < ctx.n for i in x.rows)
        assert set(x.notes) <= note_ids
        assert isinstance(x.info, dict)
    assert [x.start_tick for x in found] == sorted(x.start_tick for x in found)


def test_the_same_arrows_read_differently_under_each_footing(bible):
    rows = G.seq("L D R")
    alternating, forward, hands = (context(rows, bible, m) for m in G.MODELS)
    assert [len(detect("half_staircase", c)) for c in (alternating, forward, hands)] == [1, 1, 1]
    assert [len(detect("crossover", c)) for c in (alternating, forward, hands)] == [1, 0, 0]
    assert detect("half_staircase", alternating)[0].info["feet"] == "LRL"
    assert detect("half_staircase", forward)[0].info["feet"] == "LLR"
    assert detect("doublestep", forward) == []                      # one foot twice is normal stepping here
    spin = G.seq("L D R U L")
    assert [len(detect("spin", context(spin, bible, m))) for m in G.MODELS] == [1, 0, 0]
    assert [len(detect("candle", context(spin, bible, m))) for m in G.MODELS] == [1, 0, 0]


def test_attack_is_always_empty(bible):
    for model in G.MODELS:
        ctx = context(busy_rows(300), bible, model, timing={"bpms": [[0, 120.0], [8, 90.0]], "stops": [[4, 0.5]]},
                      songmap=G.smap())
        assert detect("attack", ctx) == []


# ---- what an instance says -----------------------------------------------------------------------
def test_instance_span_and_members(bible):
    ctx = context(G.seq("L D U R", start=96), bible)
    stairs = detect("staircase", ctx)[0]
    assert (stairs.start_tick, stairs.end_tick, stairs.rows) == (96, 168, [0, 1, 2, 3])
    assert stairs.notes == [n.id for n in ctx.chart.notes]
    assert stairs.info["panels"] == "LDUR" and stairs.info["feet"] == "LRLR" and stairs.info["snap"] == 8

    ctx = context([(0, "R"), (48, G.hold("L", 96)), (72, "R"), (96, "R")], bible)
    held = detect("hold", ctx)[0]
    assert (held.start_tick, held.end_tick, held.rows) == (48, 144, [1])
    assert held.info["length_beats"] == 2.0 and held.info["taps_under"] == 2

    ctx = context(G.FOOTSWITCH, bible)
    switch = detect("footswitch", ctx)[0]
    assert (switch.start_tick, switch.end_tick, switch.rows) == (24, 48, [1, 2])
    assert switch.info["panels"] == "DD" and switch.info["feet"] in ("RL", "LR") and switch.info["marked"] is True
    mine = detect("mine", ctx)[0]
    assert (mine.start_tick, mine.rows, mine.info["signal"]) == (36, [], True)
    assert mine.notes == [n.id for n in ctx.chart.notes if n.type == "mine"]


def test_snap_is_the_speed_the_limits_are_compared_with(bible):
    ctx = context(G.run_of(16, G.S), bible)
    assert detect("stream", ctx)[0].info["snap"] == 16
    assert [x.info["snap"] for x in detect("step", ctx)][:4] == [4, 16, 8, 16]
    assert detect("burst", context(G.run_of(4, G.T), bible))[0].info["snap"] == 24
    assert detect("crossover", context(G.seq("L D R", G.S), bible))[0].info["snap"] == 16
    assert detect("crossover", context(G.seq("L D R", G.Q), bible))[0].info["snap"] == 4
    for bible_id, rows, snap, verdict in (("stream", G.run_of(16, G.S), 16, "deny"), ("stream", G.run_of(8, G.E), 8, "allow")):
        found = detect(bible_id, context(rows, bible))[0]
        assert found.info["snap"] == snap
        assert bible.verdict(bible_id, "sm_casual", "medium", snap=found.info["snap"]) == verdict


def test_jump_shapes_are_spelled_like_the_bible(bible):
    names = [detect("jump", context(G.seq(shape_), bible))[0].info["panels"] for shape_ in ("LR", "DU", "LD", "LU", "DR", "UR")]
    assert names == ["L+R", "U+D", "L+D", "L+U", "D+R", "U+R"] == bible.template("jump")["shapes"]
    corners = [detect("jump", context(G.seq(s), bible))[0].info["corner"] for s in ("LR", "DU", "LD", "UR")]
    assert corners == [False, False, True, True]


def test_unresolved_crossover_is_told_apart(bible):
    clean = detect("crossover", context(G.seq("L D R D L"), bible))[0]
    assert clean.info["resolved"] is True and clean.info["unresolved_by"] == []
    stuck = detect("crossover", context(G.seq("L R D L R"), bible))[0]
    assert stuck.info["resolved"] is False and stuck.info["unresolved_by"] == ["facing_away"]


# ---- thresholds live in the Bible data (FR-24) ---------------------------------------------------
def test_counting_thresholds_come_from_the_data(bible):
    mini = G.seq("L R L R", G.S)
    assert detect("drill", context(mini, bible)) == []
    assert len(detect("drill", context(mini, patched({"drill": {"min_notes": 4}})))) == 1

    two_beats = [(0, G.hold("L", 96))]
    assert len(detect("hold", context(two_beats, bible))) == 1
    longer = patched({"hold": {"min_length_beats": 4}, "hold_fake": {"max_length_beats": 4}})
    assert detect("hold", context(two_beats, longer)) == []
    assert len(detect("hold_fake", context(two_beats, longer))) == 1

    measure = G.run_of(16, G.S)
    assert len(detect("stream", context(measure, bible))) == 1
    assert detect("stream", context(measure, patched({"stream": {"min_measures": 2}}))) == []

    gap = [(0, "L"), (144, "R")]
    assert detect("rest", context(gap, bible)) == []
    assert len(detect("rest", context(gap, patched({"rest": {"min_beats": 3}})))) == 1

    slow = G.seq("L L", G.Q)
    assert detect("jack", context(slow, bible)) == []
    assert len(detect("jack", context(slow, patched({"jack": {"min_snap": 4}})))) == 1

    assert len(detect("staircase", context(G.seq("L U D R"), bible))) == 1
    assert detect("staircase", context(G.seq("L U D R"), patched({"staircase": {"variants": ["LDUR"]}}))) == []


def test_a_missing_threshold_is_an_error_that_names_it():
    for bible_id, key, rows in (("jack", "min_snap", G.seq("L L")), ("stream", "snaps", G.run_of(16, G.S)),
                                ("rest", "min_beats", [(0, "L"), (192, "R")]), ("spin", "min_turn_deg", G.seq("L D R U L"))):
        with pytest.raises(PatternError) as err:
            detect(bible_id, context(rows, patched({bible_id: {key: None}})))
        assert bible_id in str(err.value) and key in str(err.value)


def test_a_bible_without_detect_data_is_an_error_that_names_the_entry(bible):
    class Bare:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def detect(self, bible_id):
            return None

    ctx = context(G.seq("L L"), Bare(bible))
    with pytest.raises(PatternError, match="'jack' has no detect block"):
        detect("jack", ctx)
    assert detect("attack", ctx) == [] and detect_all(ctx, []) == {}


def test_a_new_entry_of_a_known_kind_needs_no_code():
    data = yaml.safe_load(BIBLE_PATH.read_text(encoding="utf-8"))
    entry = copy.deepcopy(next(e for e in data["entries"] if e["id"] == "staircase"))
    entry.update(id="zigzag", names=["zigzag"], detect={"kind": "sequence", "variants": ["LRLR"], "min_snap": 8})
    odd = copy.deepcopy(entry)
    odd.update(id="mystery", names=["mystery"], detect={"kind": "tea_leaves"})
    data["entries"] += [entry, odd]
    bible = Bible(data)
    ctx = context(G.seq("L R L R"), bible)
    assert [x.rows for x in detect("zigzag", ctx)] == [[0, 1, 2, 3]]
    assert detect_all(ctx, ["zigzag"])["zigzag"][0].id == "zigzag"
    with pytest.raises(PatternError, match="mystery"):
        detect("mystery", ctx)


def test_limits_and_budgets_follow_the_profile_and_slot(bible):
    five = G.seq("L L L L L")
    assert len(detect("anti_long_jack", context(five, bible, slot="hard"))) == 1               # cap 3
    assert len(detect("anti_long_jack", context(five, bible, slot="challenge"))) == 1          # cap 4
    assert len(detect("anti_long_jack", context(five, bible, slot="edit"))) == 1
    assert detect("anti_long_jack", context(five, bible, G.HANDS, slot="hard")) == []         # keyboard: cap 8
    assert detect("anti_long_jack", context(five, bible, G.HANDS, slot="challenge")) == []    # keyboard: no cap
    three = G.seq("L L L")
    assert detect("anti_long_jack", context(three, bible, profile="sm_casual")) == []
    assert len(detect("anti_long_jack", context(three, bible, profile="itg_stamina"))) == 1    # cap 2

    jumps = tuple((i * G.Q, "LR" if i % 8 == 0 else "LDUR"[i % 4]) for i in range(56))        # 7 jumps, 63 notes
    assert detect("anti_excess", context(jumps, bible, profile="ddr")) == []                   # 15 per 100
    found = detect("anti_excess", context(jumps, bible, profile="itg_stamina"))                # 4 per 100
    assert len(found) == 1 and found[0].info["pattern"] == "jump" and found[0].info["count"] == 7


def test_works_through_a_view_that_overrides_the_bible(bible):
    """The run hands the detectors a view of the Bible with its own budgets laid on top."""
    class View:
        def __init__(self, inner, budgets):
            self._inner, self._budgets = inner, budgets

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def budget(self, bible_id, profile):
            return dict(self._inner.budget(bible_id, profile), **self._budgets.get(bible_id, {}))

    jumps = tuple((i * G.Q, "LR" if i % 8 == 0 else "LDUR"[i % 4]) for i in range(56))
    assert detect("anti_excess", context(jumps, bible, profile="ddr")) == []
    strict = View(bible, {"jump": {"per_100_notes": 2}})
    assert len(detect("anti_excess", context(jumps, strict, profile="ddr"))) == 1
    assert set(detect_all(context(jumps, strict))) == set(bible.ids)


# ---- song map ------------------------------------------------------------------------------------
def test_song_map_detectors_are_empty_without_a_song_map(bible):
    rows = busy_rows(400)
    for model in G.MODELS:
        ctx = context(rows, bible, model, timing={"bpms": [[0, 120.0]], "stops": [[4, 0.5]]})
        found = detect_all(ctx)
        for bible_id in NEEDS_SONG_MAP:
            assert found[bible_id] == [], (bible_id, model)
        assert found["step"] and found["jump"] and found["hold"] and found["mine"] and found["gimmick"]


def test_chart_only_measurements_without_a_song_map(bible):
    """Rests, density waves, spikes and off-beat steps are read from the chart alone."""
    assert len(detect("rest", context([(0, "L"), (192, "R")], bible))) == 1
    assert len(detect("waves", context(G.WAVE, bible))) == 1
    assert len(detect("anti_spike", context(G.SPIKE, bible))) == 1
    assert len(detect("syncopation", context(G.SYNCOPATED, bible))) == 1
    assert len(detect("anti_no_rest", context(G.run_of(67, G.Q), bible))) == 1


def test_an_empty_song_map_is_not_a_song_map_with_sounds(bible):
    ctx = context(G.seq("L D U R", G.Q), bible, songmap=G.smap())
    for bible_id in ("simplify", "layer", "anti_overstep", "anti_fake_difficulty", "anti_dump", "anti_layer_hop"):
        assert detect(bible_id, ctx) == [], bible_id


def test_weak_and_unsure_onsets_do_not_count(bible):
    rows = G.seq("L D U", G.Q)
    strong = G.smap(onsets=G.onsets([0, 48, 96]))
    weak = G.smap(onsets=G.onsets([0, 48]) + G.onsets([96], strength=0.05))
    late = G.smap(onsets=G.onsets([0, 48]) + [dict(G.onsets([96])[0], time_s=G.time_of(96) + 0.08)])
    assert detect("anti_overstep", context(rows, bible, songmap=strong)) == []
    assert [x.rows for x in detect("anti_overstep", context(rows, bible, songmap=weak))] == [[2]]
    assert [x.rows for x in detect("anti_overstep", context(rows, bible, songmap=late))] == [[2]]


# ---- detect_all, order, speed --------------------------------------------------------------------
def test_detect_all_covers_the_bible_in_order(bible):
    ctx = context(busy_rows(300), bible)
    everything = detect_all(ctx)
    assert list(everything) == bible.ids
    for bible_id, found in everything.items():
        assert isinstance(found, list)
        assert all(x.id == bible_id for x in found)
        assert found is detect(bible_id, ctx)                       # counted once per context
    some = detect_all(ctx, ["jump", "crossover", "hold"])
    assert list(some) == ["jump", "crossover", "hold"]
    assert some["jump"] == everything["jump"]
    with pytest.raises(KeyError):
        detect_all(ctx, ["no_such_pattern"])


@pytest.mark.parametrize("model", G.MODELS)
def test_results_are_ordered_by_tick_and_repeatable(bible, model):
    rows = busy_rows(600)
    first = detect_all(context(rows, bible, model))
    again = detect_all(context(rows, bible, model))
    assert sum(len(v) for v in first.values()) > 300
    for bible_id in bible.ids:
        ticks = [x.start_tick for x in first[bible_id]]
        assert ticks == sorted(ticks), bible_id
        assert shape(first[bible_id]) == shape(again[bible_id]), bible_id


@pytest.mark.parametrize("model", G.MODELS)
def test_every_detector_runs_on_an_empty_chart(bible, model):
    for songmap in (None, G.smap()):
        found = detect_all(context([], bible, model, songmap=songmap))
        assert list(found) == bible.ids and all(v == [] for v in found.values())


@pytest.mark.parametrize("model", G.MODELS)
def test_two_thousand_notes_in_well_under_half_a_second(bible, model):
    chart = chart_of(busy_rows(2000))
    assert sum(1 for n in chart.notes if n.type != "mine") >= 2000
    analysis = footmodel.analyze(chart, footmodel.make_model(config.footing_block(model)), config.defaults()["ambiguity"])
    best = float("inf")
    for _ in range(3):
        ctx = PatternContext(chart, analysis, bible, None, "sm_casual")
        started = time.perf_counter()
        found = detect_all(ctx)
        best = min(best, time.perf_counter() - started)
    assert len(found) == 65
    assert best < 0.25, f"detect_all took {best:.3f} s"


def test_a_footing_from_another_chart_is_refused(bible):
    other = context(G.seq("L D U R"), bible)
    with pytest.raises(ValueError, match="analyse the chart again"):
        PatternContext(chart_of(G.seq("L D U")), other.analysis, bible)


def test_context_for_picks_the_profile_from_the_footing(bible):
    assert context(G.seq("L"), bible, G.ALT).profile == "sm_casual"
    assert context(G.seq("L"), bible, G.HANDS).profile == "keyboard"
    assert context(G.seq("L"), bible, G.FF, profile="ddr").profile == "ddr"
    assert context(G.seq("L"), bible, G.HANDS).facing == []
