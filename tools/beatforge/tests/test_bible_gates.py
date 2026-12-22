"""bible_gates.py: the held-note and pad-flow gates of a polished chart are the
Step Bible's, as the profile it was polished to reads it. The generator's own
limits are not changed by any of this, and an unpolished chart keeps them.

The charts are hand-written note data read the way the polisher reads a
simfile; no model and no audio.
"""
from __future__ import annotations

import pytest

pytest.importorskip("yaml")
pytest.importorskip("polisher")

from polisher import config as polisher_config, simio  # noqa: E402

from beatforge import bible_gates  # noqa: E402
from beatforge.adapters.stepmania.grammar import BUDGETS  # noqa: E402

SLOTS = ("beginner", "easy", "medium", "hard", "challenge")
L, D, U, R = "1000", "0100", "0010", "0001"
SWEEP = (L, D, R, D)            # the left foot crosses to Right and comes back: a crossover each bar
WALK = (L, R, D, R, L, U)       # feet alternate and never cross


def bars(rows_per_bar: int, pattern, n: int = 8) -> str:
    cells = [pattern[i % len(pattern)] for i in range(rows_per_bar * n)]
    return "\n,\n".join("\n".join(cells[m * rows_per_bar:(m + 1) * rows_per_bar]) for m in range(n))


def held(every: int, n_bars: int = 25) -> str:
    """100 quarter-note arrows on WALK, one in `every` a short hold."""
    out = []
    for m in range(n_bars):
        rows = []
        for i in range(4):
            k = m * 4 + i
            cell = WALK[k % len(WALK)]
            head = cell.replace("1", "2") if k % every == 0 else cell
            rows += [head, cell.replace("1", "3") if head != cell else "0000"]
        out.append("\n".join(rows))
    return "\n,\n".join(out)


def charts(tmp_path, **notes):
    """{slot: polisher Chart} for note data given by difficulty name."""
    text = "#VERSION:0.83;\n#TITLE:t;\n#MUSIC:t.wav;\n#OFFSET:0.000;\n#BPMS:0.000=120.000;\n#STOPS:;\n"
    for slot, data in notes.items():
        text += ("#NOTEDATA:;\n#STEPSTYPE:dance-single;\n#DESCRIPTION:x;\n"
                 f"#DIFFICULTY:{slot.capitalize()};\n#METER:5;\n#RADARVALUES:0,0,0,0,0;\n#NOTES:\n{data}\n;\n")
    path = tmp_path / "t.ssc"
    path.write_text(text)
    return {ref.slot: ref.chart for ref in simio.load(path).dance_single()}


@pytest.fixture(scope="module")
def casual():
    return bible_gates.Rules("sm_casual")


# --------------------------------------------------------------------------- #
# Which numbers
# --------------------------------------------------------------------------- #
def test_the_generators_own_limits_are_what_they_were():
    """Flow v1.6 — Classic is judged by these, and nothing here moves them:
    held notes at most 10/10/8/6/6 per 100, no crossover at Beginner or Easy."""
    assert [BUDGETS[s].hold_share[1] for s in SLOTS] == [0.10, 0.10, 0.08, 0.06, 0.06]
    assert [BUDGETS[s].crossover for s in SLOTS] == ["none", "none", "light", "moderate", "moderate"]


def test_a_polished_chart_is_held_to_the_profiles_hold_budget(casual):
    """The casual profile's own numbers: 11, 10 and 8 at Easy, Medium and Hard."""
    assert [casual.hold_limit(s) for s in SLOTS] == [5, 11, 10, 8, 6]
    budgets = casual.cfg["budgets"]["hold"]["per_100_notes"]
    assert [budgets[s] for s in SLOTS] == [5, 11, 10, 8, 6], "read from the profile, not kept here"


def test_the_rules_are_the_runs(casual):
    """Same profile, backends and sliders as the run: the run's config digest."""
    assert casual.digest == polisher_config.digest(polisher_config.resolve(
        profile="sm_casual", sets=["backends.stems=off", "backends.notes=off"]))
    assert bible_gates.Rules("sm_casual", stems="demucs").digest != casual.digest
    assert bible_gates.Rules("ddr").digest != casual.digest
    assert casual.version and casual.profile == "sm_casual"


def test_a_slider_rule_is_part_of_the_profile():
    """Holds asked for by slider: the hold budget is the slider's, as the
    polisher itself read it for the run."""
    asked = {"charts": {s: {"style": {"hold_share": 0.02}, "options": {}, "rows": 300, "jumps": 10}
                        for s in SLOTS}}
    cfg = polisher_config.resolve(profile="sm_casual", sliders=asked,
                                  sets=["backends.stems=off", "backends.notes=off"])
    rules = bible_gates.Rules("sm_casual", asked)
    assert rules.digest == polisher_config.digest(cfg)
    told = (cfg.get("sliders") or {}).get("told") or []
    assert any("hold budget from the slider" in line for line in told), told
    assert rules.hold_limit("hard") != 8
    assert rules.hold_limit("hard") == polisher_config.by_slot(
        cfg["budgets"]["hold"]["per_100_notes"], "hard")


# --------------------------------------------------------------------------- #
# Held notes
# --------------------------------------------------------------------------- #
def test_held_notes_are_counted_per_100_arrows_against_the_difficultys_limit(casual, tmp_path):
    ten = held(10)                                  # 10 holds in 100 arrows
    got = charts(tmp_path, beginner=ten, easy=ten, medium=ten, hard=held(12), challenge=held(20))
    verdicts = {s: bible_gates.judge(casual, got[s], s)["hold_share"] for s in SLOTS}
    assert {s: (v["holds"], v["arrows"], v["limit"]) for s, v in verdicts.items()} == {
        "beginner": (10, 100, 5), "easy": (10, 100, 11), "medium": (10, 100, 10),
        "hard": (9, 100, 8), "challenge": (5, 100, 6)}
    assert {s: v["pass"] for s, v in verdicts.items()} == {
        "beginner": False, "easy": True, "medium": True, "hard": False, "challenge": True}
    # ten per 100 is over the generator's ceiling of 8 at Medium, and inside the profile's 10
    assert 10 / 100 > BUDGETS["medium"].hold_share[1]
    assert verdicts["medium"]["why"] == [] and verdicts["medium"]["rule"] == "at most 10 held notes per 100 arrows"
    assert verdicts["hard"]["why"] == ["9 held notes in 100 arrows: 8 per 100 allows 8"]
    assert verdicts["beginner"]["why"] == ["10 held notes in 100 arrows: 5 per 100 allows 5"]


def test_a_profile_with_no_hold_budget_has_no_hold_limit(casual, tmp_path, monkeypatch):
    monkeypatch.setattr(bible_gates.Rules, "hold_limit", lambda self, slot: None)
    verdict = bible_gates.judge(casual, charts(tmp_path, hard=held(2))["hard"], "hard")["hold_share"]
    assert verdict["pass"] is True and verdict["limit"] is None and verdict["holds"] == 50


# --------------------------------------------------------------------------- #
# Pad flow
# --------------------------------------------------------------------------- #
def test_a_quarter_note_crossover_is_allowed_at_easy_and_denied_at_beginner(casual, tmp_path):
    got = charts(tmp_path, beginner=bars(4, SWEEP), easy=bars(4, SWEEP))
    easy = bible_gates.judge(casual, got["easy"], "easy")["flow_ceiling"]
    assert easy["pass"] is True and easy["why"] == [] and easy["hard_faults"] == {}
    assert easy["crossovers"] == {"rule": "allow", "finest": 4, "count": 8, "too_fast": {}}
    assert easy["rule"] == "no step the profile forbids at this difficulty; crossovers no faster than quarter notes"
    # the same steps at Beginner, where the Bible denies a crossover: each is a hard fault
    beginner = bible_gates.judge(casual, got["beginner"], "beginner")["flow_ceiling"]
    assert beginner["pass"] is False and beginner["hard_faults"] == {"crossover": 8}
    assert beginner["crossovers"]["rule"] == "deny"
    assert beginner["why"] == ["8 crossovers (0:01, 0:03, 0:05 …)"]


def test_a_crossover_is_held_to_the_speed_the_bible_gives_it(casual, tmp_path):
    """Casual players: quarter notes at Easy and Medium, 8ths at Hard and Challenge."""
    got = charts(tmp_path, easy=bars(8, SWEEP), medium=bars(4, SWEEP), hard=bars(8, SWEEP),
                 challenge=bars(16, SWEEP, 4))
    flow = {s: bible_gates.judge(casual, got[s], s)["flow_ceiling"] for s in got}
    assert {s: v["pass"] for s, v in flow.items()} == {
        "easy": False, "medium": True, "hard": True, "challenge": False}
    assert flow["easy"]["crossovers"]["too_fast"] == {"8": 16} and flow["easy"]["hard_faults"] == {}
    assert flow["easy"]["why"] == [
        "16 crossovers at 8th-note speed: nothing faster than quarter notes here (0:00, 0:01, 0:02 …)"]
    assert flow["challenge"]["crossovers"]["too_fast"] == {"16": 16}
    assert "at 16th-note speed: nothing faster than 8th notes here" in flow["challenge"]["why"][0]


def test_the_speed_half_can_be_turned_off(casual, tmp_path, monkeypatch):
    monkeypatch.setattr(bible_gates, "CROSSOVER_SPEED", False)
    got = charts(tmp_path, beginner=bars(4, SWEEP), easy=bars(8, SWEEP))
    easy = bible_gates.judge(casual, got["easy"], "easy")["flow_ceiling"]
    assert easy["pass"] is True and easy["crossovers"]["too_fast"] == {} and easy["crossovers"]["finest"] is None
    assert easy["rule"] == "no step the profile forbids at this difficulty"
    assert bible_gates.judge(casual, got["beginner"], "beginner")["flow_ceiling"]["pass"] is False


def test_a_chart_with_nothing_forbidden_passes(casual, tmp_path):
    got = charts(tmp_path, hard=bars(8, WALK))
    verdict = bible_gates.judge(casual, got["hard"], "hard")
    assert verdict["flow_ceiling"]["pass"] is True and verdict["flow_ceiling"]["crossovers"]["count"] == 0
    assert verdict["hold_share"]["pass"] is True and verdict["hold_share"]["holds"] == 0


def test_a_step_the_profile_forbids_fails_the_gate_and_says_where(casual, tmp_path):
    """Round the pad, 8ths: alternating feet turn the body past sideways.
    Whatever the foot model calls each step, it is a hard fault of the run's
    own model, and the reason names the kind and where."""
    spin = (L, D, R, U, L, D, R, U)
    got = charts(tmp_path, hard=bars(8, spin))
    flow = bible_gates.judge(casual, got["hard"], "hard")["flow_ceiling"]
    assert flow["pass"] is False and flow["hard_faults"], flow
    assert sum(flow["hard_faults"].values()) >= 1
    assert all(" (" in line and line[0].isdigit() for line in flow["why"]), flow["why"]


def test_keys_have_no_crossovers_to_judge(tmp_path):
    rules = bible_gates.Rules("keyboard")
    got = charts(tmp_path, hard=bars(8, SWEEP))
    flow = bible_gates.judge(rules, got["hard"], "hard")["flow_ceiling"]
    assert "crossovers" not in flow and flow["rule"] == "no step the profile forbids at this difficulty"


# --------------------------------------------------------------------------- #
# Into the report row
# --------------------------------------------------------------------------- #
def test_the_two_gates_are_laid_over_the_engines_and_the_rest_are_kept(casual, tmp_path):
    got = charts(tmp_path, medium=held(10), beginner=held(10))
    engine = {"notes": 100, "hold_share": 0.1,
              "gates": {"onset_alignment": True, "panel_balance": False, "hold_share": False,
                        "flow_ceiling": False, "density_energy": True}}
    verdict = bible_gates.judge(casual, got["medium"], "medium")
    out = bible_gates.lay(engine, verdict, casual, polisher="0.3.2")
    assert out["gates"] == {"onset_alignment": True, "panel_balance": False, "hold_share": True,
                            "flow_ceiling": True, "density_energy": True}
    assert list(out["gates"]) == list(engine["gates"]), "the same gates, in the same order"
    rules = out["gate_rules"]
    assert (rules["rulebook"], rules["profile"], rules["polisher"]) == ("step_bible", "sm_casual", "0.3.2")
    assert rules["bible"] == casual.version
    assert rules["generator"] == {"hold_share": False, "flow_ceiling": False}
    assert rules["hold_share"] == verdict["hold_share"] and rules["flow_ceiling"] == verdict["flow_ceiling"]
    assert engine["gates"]["hold_share"] is False and "gate_rules" not in engine, "the row it was given is not touched"
    assert out["notes"] == 100 and out["hold_share"] == 0.1, "measurements stay the engine's"
    # laid again (a second refresh), what the generator said is still what it said
    again = bible_gates.lay(out, bible_gates.judge(casual, got["beginner"], "beginner"), casual)
    assert again["gate_rules"]["generator"] == {"hold_share": False, "flow_ceiling": False}
    assert again["gates"]["hold_share"] is False
