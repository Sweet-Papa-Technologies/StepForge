"""The Step Bible data file and its loader (FR-23, FR-24, FR-25): the shipped file is sound and
matches the document, broken files are refused with a message that names the entry, and the
lookups the passes and gates rely on answer what the document says."""
from __future__ import annotations

import copy
import json

import pytest
import yaml

from polisher import bible as bible_mod
from polisher.bible import BIBLE_PATH, DOC_PATH, Bible, BibleError, check_bible, document_ids, load_bible, validate

PROFILES = ("ddr", "itg_tech", "itg_stamina", "sm_casual", "keyboard")
PADS = PROFILES[:4]
SLOTS = ("beginner", "easy", "medium", "hard", "challenge")
PASS_OF = {            # the pattern -> pass map the passes are built on
    "step": "P03_density", "waves": "P03_density", "rest": "P01_rests", "layer": "P02_layer",
    "consistency": "P04_consistency", "hold": "P05_holds", "rail": "P05_holds", "roll": "P06_rolls",
    "accent": "P07_accents", "jump": "P07_accents", "jump_neutral": "P07_accents", "pendulum": "P07_accents",
    "jump_cross": "P07_accents", "jump_diagonal": "P07_accents", "hand": "P07_accents",
    "jack": "P08_repeats", "drill": "P08_repeats", "gallop": "P08_repeats", "chordjack": "P08_repeats",
    "syncopation": "P09_feel", "swing": "P09_feel",
    "burst": "P10_fills", "staircase": "P10_fills", "triple": "P10_fills",
    "stream": "P11_streams", "jumpstream": "P11_streams", "handstream": "P11_streams",
    "variation": "P12_motifs", "pitch": "P13_contour",
    "sway": "P14_bodyflow", "reversal": "P14_bodyflow", "mirrored_flow": "P14_bodyflow",
    "crossover": "P14_bodyflow", "crossover_sweep": "P14_bodyflow", "spin": "P14_bodyflow",
    "half_staircase": "P14_bodyflow",
    "footswitch": "P15_tech", "sideswitch": "P15_tech", "bracket": "P15_tech", "doublestep": "P15_tech",
    "mine": "P16_mines", "simplify": "P18_difficulty",
}
NEVER_CREATED = {"gimmick", "lift", "fake", "attack", "quad", "candle", "kickswitch", "rail_tricky", "hold_fake"}

needs_document = pytest.mark.skipif(not DOC_PATH.is_file(), reason="the Step Bible document is not in this checkout")


@pytest.fixture(scope="module")
def bible() -> Bible:
    return load_bible()


@pytest.fixture()
def raw() -> dict:
    """The shipped file as plain data, free to break."""
    return yaml.safe_load(BIBLE_PATH.read_text(encoding="utf-8"))


def entry_of(data: dict, bible_id: str) -> dict:
    return next(e for e in data["entries"] if e["id"] == bible_id)


def write(tmp_path, data: dict, name: str = "broken.json"):
    path = tmp_path / name
    if name.endswith(".json"):
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# ---- the shipped file ----------------------------------------------------------------------------
def test_shipped_file_validates(bible, raw):
    assert validate(raw) == []
    assert bible.version == "0.3.0"
    assert bible.source_document == "docs/v4/Step Bible.md"
    assert len(bible.ids) == len(set(bible.ids)) == 65
    assert len([i for i in bible.ids if i.startswith("anti_")]) == 14 == len(bible.ids_in("anti"))


@needs_document
def test_check_bible_finds_nothing_wrong():
    notes = []
    assert check_bible(notes=notes) == []
    assert notes == []


@needs_document
def test_every_document_id_has_an_entry_and_the_reverse(bible):
    assert document_ids() == set(bible.ids)


def test_document_ids_reads_id_lines_and_the_anti_pattern_table(tmp_path):
    doc = tmp_path / "bible.md"
    doc.write_text("\n".join([
        "### Step", "**ID:** `step`", "",
        "### Jump family", "- **ID:** `jump`, `jump_neutral` and `pendulum`", "",
        "A stray `code_word` in prose is not an ID.", "",
        "| ID | Anti-pattern | Who objects | Basis |", "|---|---|---|---|",
        "| `anti_dump` | Dump | SM | thin |", "| `anti_spike` | Spike | all | sourced |", "",
        "| Slot | Rule |", "|---|---|", "| `easy` | no 16ths |",
    ]), encoding="utf-8")
    assert document_ids(doc) == {"step", "jump", "jump_neutral", "pendulum", "anti_dump", "anti_spike"}


def test_loads_the_same_from_yaml_and_json(tmp_path, raw, bible):
    as_json = load_bible(write(tmp_path, raw, "copy.json"))
    as_yaml = load_bible(write(tmp_path, raw, "copy.yaml"))
    assert as_json.entries == as_yaml.entries == bible.entries
    assert as_json.limit("step", "max_share", "sm_casual", "easy") == {8: 0.25}
    assert as_json.tolerances == bible.tolerances


def test_each_load_is_a_separate_copy():
    a, b = load_bible(), load_bible()
    a.entries["hold"]["audiences"]["ddr"]["hard"] = "deny"
    a.entries["hold"]["detect"]["min_length_beats"] = 99
    assert b.rule("hold", "ddr", "hard") == "allow"
    assert load_bible().detect("hold")["min_length_beats"] == 0.5


def test_command_line_check_passes(capsys):
    assert bible_mod.main([]) == 0
    assert "OK" in capsys.readouterr().out


# ---- broken files are refused, and the message names the entry -----------------------------------
def _drop_field(d):
    del entry_of(d, "jack")["hazards"]


def _bad_rule(d):
    entry_of(d, "spin")["audiences"]["ddr"]["hard"] = "sometimes"


def _unknown_hazard(d):
    entry_of(d, "hold")["hazards"].append("no_such_hazard")


def _unknown_trigger(d):
    entry_of(d, "jump")["triggers"] = ["crash", "boom"]


def _missing_slot(d):
    del entry_of(d, "mine")["audiences"]["keyboard"]["easy"]


def _missing_profile(d):
    del entry_of(d, "roll")["audiences"]["sm_casual"]


def _bad_family(d):
    entry_of(d, "swing")["family"] = "groove"


def _bad_op(d):
    entry_of(d, "stream")["generate"]["op"] = "sprinkle"


def _add_without_pass(d):
    del entry_of(d, "burst")["generate"]["pass"]


def _bad_variant(d):
    entry_of(d, "staircase")["generate"]["template"]["variants"] = ["LDUR", "LXUR"]


def _bad_shape(d):
    entry_of(d, "jump")["generate"]["template"]["shapes"] = ["L+R", "L+L"]


def _bad_budget(d):
    entry_of(d, "crossover")["budget"]["ddr"]["per_section"] = "a few"


def _unknown_field(d):
    entry_of(d, "rest")["mood"] = "calm"


def _no_detect_kind(d):
    del entry_of(d, "gallop")["detect"]["kind"]


def _unknown_source_form(d):
    entry_of(d, "pitch")["sources"] = ["Cosmovibe: Pitch Relevance"]


def _anti_family_without_prefix(d):
    entry_of(d, "rest")["family"] = "anti"


def _detect_points_nowhere(d):
    entry_of(d, "anti_long_jack")["detect"]["of"] = "jackhammer"


def _limit_for_unknown_slot(d):
    entry_of(d, "step")["limits"]["max_snap"]["expert"] = 32


BROKEN = [
    (_drop_field, ("entry 'jack'", "hazards")),
    (_bad_rule, ("entry 'spin'", "audiences.ddr.hard", "sometimes")),
    (_unknown_hazard, ("entry 'hold'", "hazards", "no_such_hazard")),
    (_unknown_trigger, ("entry 'jump'", "triggers", "boom")),
    (_missing_slot, ("entry 'mine'", "audiences.keyboard", "easy")),
    (_missing_profile, ("entry 'roll'", "audiences", "sm_casual")),
    (_bad_family, ("entry 'swing'", "family", "groove")),
    (_bad_op, ("entry 'stream'", "generate", "sprinkle")),
    (_add_without_pass, ("entry 'burst'", "generate", "pass")),
    (_bad_variant, ("entry 'staircase'", "generate.template", "LXUR")),
    (_bad_shape, ("entry 'jump'", "generate.template.shapes", "L+L")),
    (_bad_budget, ("entry 'crossover'", "budget", "per_section")),
    (_unknown_field, ("entry 'rest'", "mood")),
    (_no_detect_kind, ("entry 'gallop'", "detect", "kind")),
    (_unknown_source_form, ("entry 'pitch'", "sources")),
    (_anti_family_without_prefix, ("entry 'rest'", "anti")),
    (_detect_points_nowhere, ("entry 'anti_long_jack'", "jackhammer")),
    (_limit_for_unknown_slot, ("entry 'step'", "max_snap", "expert")),
]


@pytest.mark.parametrize("break_it, said", BROKEN, ids=[b[0].__name__.lstrip("_") for b in BROKEN])
@pytest.mark.parametrize("name", ["broken.json", "broken.yaml"])
def test_broken_file_is_refused_naming_the_entry(tmp_path, raw, break_it, said, name):
    break_it(raw)
    path = write(tmp_path, raw, name)
    with pytest.raises(BibleError) as err:
        load_bible(path)
    text = "\n".join(err.value.problems)
    for fragment in said:
        assert fragment in text, f"{fragment!r} not in: {text}"
    assert name in str(err.value) and "invalid Step Bible data" in str(err.value)
    assert check_bible(path) != []


def test_first_problem_is_in_the_message(tmp_path, raw):
    _bad_rule(raw)
    with pytest.raises(BibleError) as err:
        load_bible(write(tmp_path, raw))
    assert "entry 'spin'" in str(err.value)


def test_several_problems_are_all_listed(raw):
    _drop_field(raw)
    _unknown_hazard(raw)
    _unknown_trigger(raw)
    problems = validate(raw)
    assert len(problems) >= 3
    assert {"jack", "hold", "jump"} <= {p.split("'")[1] for p in problems if p.startswith("entry '")}
    with pytest.raises(BibleError) as err:
        Bible(raw)
    assert "more)" in str(err.value)


def test_top_level_faults_are_refused(tmp_path, raw):
    for change, said in (
        (lambda d: d.pop("version"), "version"),
        (lambda d: d.__setitem__("version", "one"), "version"),
        (lambda d: d["tolerances"].pop("sustain"), "sustain"),
        (lambda d: d.pop("trigger_overrides"), "trigger_overrides"),
        (lambda d: d.__setitem__("extras", {}), "extras"),
        (lambda d: d["trigger_overrides"].__setitem__("ddr", {"crash": ["no_such_pattern"]}), "no_such_pattern"),
        (lambda d: d["trigger_overrides"].__setitem__("ddr", {"thunder": ["jump"]}), "thunder"),
        (lambda d: d["entries"].append(copy.deepcopy(d["entries"][0])), "step"),
    ):
        data = copy.deepcopy(raw)
        change(data)
        problems = validate(data)
        assert problems and any(said in p for p in problems), (said, problems)
        with pytest.raises(BibleError):
            load_bible(write(tmp_path, data))


def test_a_file_that_is_not_a_bible_is_refused(tmp_path):
    for text in ("[]", "{}", '{"entries": 3}', "just words"):
        path = tmp_path / "nonsense.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(BibleError):
            load_bible(path)
    assert check_bible(tmp_path / "not_there.yaml")


# ---- the file against the document ---------------------------------------------------------------
@needs_document
def test_removed_entry_is_reported(tmp_path, raw):
    raw["entries"] = [e for e in raw["entries"] if e["id"] != "gallop"]
    problems = check_bible(write(tmp_path, raw, "short.yaml"))
    assert len(problems) == 1
    assert "'gallop'" in problems[0] and "Step Bible.md" in problems[0] and "no entry" in problems[0]


@needs_document
def test_extra_entry_is_reported(tmp_path, raw):
    extra = copy.deepcopy(entry_of(raw, "triple"))
    extra["id"] = "made_up"
    raw["entries"].append(extra)
    problems = check_bible(write(tmp_path, raw, "long.yaml"))
    assert len(problems) == 1
    assert "'made_up'" in problems[0] and "not in Step Bible.md" in problems[0]


def test_missing_document_skips_the_comparison_with_a_note(tmp_path, raw):
    raw["entries"] = [e for e in raw["entries"] if e["id"] != "gallop"]
    notes = []
    assert check_bible(write(tmp_path, raw, "short.yaml"), tmp_path / "no_document.md", notes) == []
    assert len(notes) == 1 and "skipped" in notes[0]


# ---- audience rules ------------------------------------------------------------------------------
def test_rules_the_document_states(bible):
    assert bible.rule("spin", "ddr", "challenge") == "allow"
    assert bible.rule("spin", "ddr", "hard") == "deny"
    assert bible.rule("spin", "sm_casual", "hard") == "deny"
    assert bible.rule("footswitch", "itg_tech", "challenge") == "marked_only"
    assert bible.rule("footswitch", "sm_casual", "challenge") == "deny"
    assert bible.rule("hand", "keyboard", "hard") == "allow"
    assert bible.rule("hand", "ddr", "challenge") == "deny"
    assert bible.rule("roll", "itg_stamina", "hard") == "allow"
    assert bible.rule("roll", "ddr", "challenge") == "deny"
    assert bible.rule("crossover", "ddr", "easy") == "deny"
    assert bible.rule("crossover", "itg_tech", "easy") == "allow"
    assert bible.rule("mine", "itg_tech", "beginner") == "deny"
    assert bible.rule("gimmick", "itg_stamina", "challenge") == "deny"
    assert bible.rule("bracket", "itg_tech", "hard") == "marked_only"


def test_doublestep_is_never_plainly_allowed_and_holds_always_are(bible):
    for profile in PROFILES:
        for slot in SLOTS + ("edit",):
            assert bible.rule("doublestep", profile, slot) != "allow"
            assert bible.rule("hold", profile, slot) == "allow"
            assert bible.rule("step", profile, slot) == "allow"
    assert bible.rule("doublestep", "itg_tech", "challenge") == "marked_only"


def test_keyboard_has_no_foot_patterns_and_pads_no_hand_patterns(bible):
    for bible_id in bible.ids_in("flow") + ["candle", "rail_tricky"]:
        assert not bible.allowed_anywhere(bible_id, "keyboard"), bible_id
    for bible_id in ("hand", "quad", "jumpstream", "handstream", "chordjack"):
        assert bible.allowed_anywhere(bible_id, "keyboard"), bible_id
        for profile in PADS:
            assert not bible.allowed_anywhere(bible_id, profile), (bible_id, profile)


def test_edit_is_ruled_like_challenge(bible):
    for bible_id in bible.ids:
        for profile in PROFILES:
            assert bible.rule(bible_id, profile, "edit") == bible.rule(bible_id, profile, "challenge")
    assert bible.rule("spin", "ddr", "Challenge") == "allow"
    assert bible.limit("jack", "max_length", "itg_stamina", "edit") == 2


def test_rules_never_loosen_down_the_slots(bible):
    """Nothing is allowed at an easier slot and denied at a harder one."""
    rank = {"deny": 0, "marked_only": 1, "allow": 2}
    for bible_id in bible.ids:
        if bible.family(bible_id) == "anti":
            continue
        for profile in PROFILES:
            levels = [rank[bible.rule(bible_id, profile, s)] for s in SLOTS]
            assert levels == sorted(levels), (bible_id, profile, levels)


def test_unknown_names_are_errors(bible):
    with pytest.raises(KeyError, match="no_such_pattern"):
        bible.rule("no_such_pattern", "ddr", "hard")
    with pytest.raises(KeyError, match="pump"):
        bible.rule("hold", "pump", "hard")
    with pytest.raises(KeyError):
        bible.budget("hold", "pump")
    with pytest.raises(KeyError):
        bible.trigger_table("pump")


# ---- limits, budgets, hazards --------------------------------------------------------------------
def test_limits(bible):
    assert [bible.limit("step", "max_snap", "sm_casual", s) for s in SLOTS] == [4, 8, 16, 16, 192]
    assert bible.limit("step", "max_share", "ddr", "easy") == {8: 0.25}
    assert bible.limit("step", "max_share", "ddr", "medium") == {16: 0.1}
    assert bible.limit("step", "max_share", "ddr", "hard") is None
    assert bible.limit("step", "max_share", "ddr", "hard", {}) == {}
    assert bible.limit("jack", "max_length", "sm_casual", "hard") == 3
    assert bible.limit("jack", "max_length", "itg_stamina", "challenge") == 2
    assert bible.limit("jack", "max_length", "keyboard", "challenge", "none") == "none"
    assert bible.limit("jump", "shapes", "ddr", "easy") == ["L+R", "U+D"]
    assert bible.limit("jump", "shapes", "ddr", "hard") is None
    assert bible.limit("hold", "max_snap", "ddr", "hard", 7) == 7
    assert bible.limit("crossover", "max_snap", "sm_casual", "hard") == 8
    assert bible.limit("crossover", "max_snap", "itg_tech", "hard") == 16


def test_verdict_applies_speed_and_length_limits(bible):
    assert bible.verdict("stream", "sm_casual", "medium", snap=8) == "allow"
    assert bible.verdict("stream", "sm_casual", "medium", snap=16) == "deny"
    assert bible.verdict("stream", "itg_stamina", "medium", snap=16) == "allow"
    assert bible.verdict("stream", "sm_casual", "easy", snap=8) == "deny"
    assert bible.verdict("jack", "sm_casual", "hard", length=3) == "allow"
    assert bible.verdict("jack", "sm_casual", "hard", length=4) == "deny"
    assert bible.verdict("footswitch", "itg_tech", "hard") == "marked_only"
    assert bible.verdict("hold", "ddr", "beginner", snap=192, length=99) == "allow"


def test_budgets(bible):
    assert bible.budget("jump", "itg_stamina") == {"per_section": None, "per_100_notes": 4, "provisional": True}
    assert bible.budget("jump", "ddr")["per_100_notes"] == 15
    assert bible.budget("jump", "keyboard")["per_100_notes"] is None
    assert bible.budget("spin", "ddr") == {"per_section": 1, "per_100_notes": None, "per_song": 2, "provisional": True}
    assert bible.budget("hold", "sm_casual") == {"per_section": None, "per_100_notes": None, "provisional": True}
    assert bible.budget("step", "ddr")["provisional"] is False
    assert bible.budget("crossover", "itg_stamina")["per_section"] < bible.budget("crossover", "itg_tech")["per_section"]
    assert bible.budget("mine", "itg_tech")["per_100_notes"] > bible.budget("mine", "ddr")["per_100_notes"]
    mine = bible.budget("jack", "ddr")
    mine["per_section"] = 99
    assert bible.budget("jack", "ddr")["per_section"] == 2


def test_every_budget_number_is_marked_provisional(bible):
    """The document sourced almost no numbers: whatever the file sets must say so."""
    for bible_id in bible.ids:
        for profile in PROFILES:
            budget = bible.budget(bible_id, profile)
            assert set(budget) <= {"per_section", "per_100_notes", "per_song", "provisional"}
            if budget["per_section"] is not None or budget["per_100_notes"] is not None:
                assert budget["provisional"] is True, (bible_id, profile)
    assert all(bible.budget(i, "ddr") == {"per_section": None, "per_100_notes": None, "provisional": False}
               for i in bible.ids_in("anti"))


def test_hazards(bible):
    assert bible.hazards("hold") == ["free_foot_taps_only", "no_crossover_on_exit", "balance_hold_foot"]
    assert "resolve_crossover" in bible.hazards("crossover")
    assert bible.hazards("mine") == ["mine_spacing"]
    assert bible.hazards("anti_dump") == []
    known = set(bible.hazard_names)
    assert len(known) == 17
    used = {h for i in bible.ids for h in bible.hazards(i)}
    assert used <= known
    bible.hazards("hold").append("x")
    assert "x" not in bible.hazards("hold")


# ---- triggers and tolerances ---------------------------------------------------------------------
def test_trigger_table_is_generated_from_the_entries(bible):
    assert len(bible.cue_types) == 36
    for profile in PROFILES:
        table = bible.trigger_table(profile)
        assert set(table) == set(bible.cue_types)
        for cue, candidates in table.items():
            assert len(candidates) == len(set(candidates))
            for bible_id in candidates:
                assert bible.allowed_anywhere(bible_id, profile), (profile, cue, bible_id)
                listed = cue in bible.entry(bible_id)["triggers"]
                overridden = any(bible_id in (bible.trigger_overrides.get(scope) or {}).get(cue, ())
                                 for scope in ("default", profile))
                assert listed or overridden, (profile, cue, bible_id)
        for bible_id in bible.ids:
            for cue in bible.entry(bible_id)["triggers"]:
                overridden = any(cue in (bible.trigger_overrides.get(scope) or {}) for scope in ("default", profile))
                if bible.allowed_anywhere(bible_id, profile) and not overridden:
                    assert bible_id in table[cue], (profile, cue, bible_id)


def test_trigger_table_contents(bible):
    ddr, tech, casual, keys = (bible.trigger_table(p) for p in ("ddr", "itg_tech", "sm_casual", "keyboard"))
    assert ddr["sustain"] == ["hold", "rail"]
    assert ddr["silence"] == ["rest"] and ddr["dropout"] == ["rest"]
    assert ddr["section_repeat"] == ["consistency"]
    assert ddr["crash"][0] == "jump" and ddr["phrase_end"] == ["jump"]
    assert ddr["drive"] == ["stream"]
    assert keys["drive"] == ["stream", "jumpstream", "handstream"]
    assert "hand" in keys["crash"] and "hand" not in ddr["crash"]
    assert tech["drum_roll"][0] == "roll" and "roll" not in ddr["drum_roll"] and "roll" not in casual["drum_roll"]
    assert "spin" in ddr["section_start"] and "spin" not in tech["section_start"]
    assert tech["tech_spot"] == ["footswitch", "sideswitch", "bracket", "doublestep"]
    assert ddr["tech_spot"] == casual["tech_spot"] == keys["tech_spot"] == []
    assert "crossover" not in keys["phrase"] and "sway" not in keys["phrase"]
    assert ddr["flow_fault"] == []
    assert casual["fade_out"][0] == "rail" and ddr["fade_out"][0] == "hold"
    for table in (ddr, tech, casual, keys):
        assert not any(i.startswith("anti_") for cands in table.values() for i in cands)
    ddr["sustain"].append("x")
    assert bible.trigger_table("ddr")["sustain"] == ["hold", "rail"]


def test_trigger_overrides_replace_a_list_for_one_profile(raw):
    raw["trigger_overrides"] = {"default": {"sustain": ["rail", "hold"]},
                                "ddr": {"crash": ["jump_neutral"], "drum_roll": ["roll", "burst"]}}
    patched = Bible(raw)
    assert patched.trigger_table("ddr")["crash"] == ["jump_neutral"]
    assert patched.trigger_table("itg_tech")["crash"][0] == "jump"
    assert patched.trigger_table("ddr")["sustain"] == patched.trigger_table("keyboard")["sustain"] == ["rail", "hold"]
    assert patched.trigger_table("ddr")["drum_roll"] == ["burst"]          # ddr denies rolls at every slot


def test_tolerances_cover_every_cue_type(bible):
    for cue in bible.cue_types:
        assert cue in bible.tolerances
        assert isinstance(bible.tolerance(cue), dict)
    align = bible.tolerance("onset_align")
    assert align["tol_s"] > 0 and 0 < align["min_strength"] < 1 and 0 < align["min_confidence"] < 1
    assert bible.tolerance("sustain")["min_cover"] == 0.6
    assert bible.tolerance("silence") == {"max_notes": 0}
    assert bible.tolerance("flow_fault") == {} == bible.tolerance("not_a_cue")
    align["tol_s"] = 9
    assert bible.tolerance("onset_align")["tol_s"] != 9


# ---- detect and generate -------------------------------------------------------------------------
def test_generate_names_the_pass_for_every_pattern(bible):
    for bible_id in bible.ids:
        generate = bible.generate(bible_id)
        family = bible.family(bible_id)
        if family == "anti" or bible_id in NEVER_CREATED:
            assert generate == {"op": "none"}, bible_id
            assert bible.entry(bible_id)["triggers"] == [], bible_id
            assert bible.template(bible_id) is None
        else:
            assert generate["pass"] == PASS_OF[bible_id], bible_id
            if family == "structure" or bible_id in ("simplify", "syncopation", "swing"):
                assert generate["op"] == "pass", bible_id
            else:
                assert generate["op"] in ("add", "retype", "set_column", "remove", "move"), bible_id
    assert set(PASS_OF) | NEVER_CREATED | set(bible.ids_in("anti")) == set(bible.ids)


def test_templates(bible):
    stairs = bible.template("staircase")
    assert stairs["kind"] == "sequence" and set(stairs["variants"]) == {"LDUR", "RUDL", "LUDR", "RDUL"}
    assert bible.template("jump") == {"kind": "rule", "rule": "jump",
                                      "shapes": ["L+R", "U+D", "L+D", "L+U", "D+R", "U+R"]}
    assert bible.template("pendulum")["variants"][0] == "L+R L L+R R"
    assert bible.template("hold") == {"kind": "rule", "rule": "hold"}
    assert bible.template("jack") == {"kind": "rule", "rule": "repeat", "n": 2}
    assert bible.template("rest") is None and bible.template("gimmick") is None


def test_detect_blocks_carry_the_counting_thresholds(bible):
    for bible_id in bible.ids:
        assert isinstance(bible.detect(bible_id)["kind"], str)
    assert bible.detect("stream")["min_measures"] == 1 and bible.detect("stream")["snaps"] == [8, 16]
    assert bible.detect("drill")["min_notes"] == 5
    assert bible.detect("jack")["min_notes"] == 2
    assert bible.detect("triple")["min_notes"] == bible.detect("triple")["max_notes"] == 3
    assert bible.detect("hold")["min_length_beats"] == bible.detect("hold_fake")["max_length_beats"]
    assert bible.detect("rail")["min_length_beats"] > bible.detect("hold")["min_length_beats"]
    assert bible.detect("anti_long_jack") == {"kind": "over_limit", "of": "jack", "limit": "max_length"}


def test_evidence_fields(bible):
    for bible_id in bible.ids:
        entry = bible.entry(bible_id)
        assert entry["confidence"] in ("well_sourced", "partly_sourced", "thin")
        assert isinstance(entry["synthesis"], bool)
        assert entry["sources"] and entry["names"], bible_id
        assert set(entry.get("wanted_by", ())) <= set(PROFILES)
    assert bible.entry("crossover")["confidence"] == "well_sourced"
    assert bible.entry("crossover_sweep")["synthesis"] is True


def test_schema_is_a_valid_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = bible_mod.load_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    for name, size in (("profile", 5), ("slot", 5), ("cue_type", 36), ("hazard", 17), ("family", 7)):
        assert len(bible_mod.vocabulary(name)) == size
