"""Configuration (design: Configuration and module switches): one resolved config per run, every
ID checked before anything runs, and a fixed order of precedence."""
from __future__ import annotations

import json

import pytest

from polisher import config
from polisher.config import ConfigError


def test_every_profile_resolves_and_differs_as_its_table_says():
    cfgs = {p: config.resolve(profile=p) for p in config.PROFILES}
    assert set(cfgs) == {"ddr", "itg_tech", "itg_stamina", "sm_casual", "keyboard"}
    assert config.resolve()["profile"] == "sm_casual"
    state = lambda p, pid: cfgs[p]["passes"][pid]["state"]
    assert state("sm_casual", "P15_tech") == "off" and state("itg_tech", "P15_tech") == "on"
    assert state("sm_casual", "P16_mines") == "off" and state("ddr", "P16_mines") == "off"
    assert state("itg_stamina", "P11_streams") == "on" and state("sm_casual", "P11_streams") == "off"
    assert state("keyboard", "P14_bodyflow") == "off"
    assert cfgs["keyboard"]["footing"]["model"] != cfgs["sm_casual"]["footing"]["model"]
    for cfg in cfgs.values():
        assert tuple(cfg["passes"]) == config.PASS_IDS
        assert all(g["state"] == "on" for g in cfg["gates"].values()) and cfg["unsafe"] is False
        for pid in ("P00_flow_repair", "P01_rests", "P02_layer", "P18_difficulty", "P19_final_flow"):
            assert cfg["passes"][pid]["state"] == "on"          # on for every profile


def test_unknown_ids_and_keys_fail_before_anything_runs():
    for bad in (["pass.P99_nope.state=off"], ["gate.nope.state=off"], ["pass.P07_accents.nope=1"],
                ["pass.P07_accents.state=sideways"], ["detector.nope.state=off"], ["nope=1"]):
        with pytest.raises(ConfigError):
            config.resolve(sets=bad)
    with pytest.raises(ConfigError):
        config.resolve(profile="nobody")
    with pytest.raises(ConfigError):
        config.resolve(preset="nope")
    from stub_bible import StubBible
    with pytest.raises(ConfigError):                         # a Bible ID is checked as soon as the Bible is in hand
        config.BibleView(StubBible(), config.resolve(config={"budgets": {"not_a_bible_id": {"per_100_notes": 3}}}))


def test_presets():
    off = config.resolve(preset="passthrough")
    assert all(p["state"] == "off" for p in off["passes"].values())
    sub = config.resolve(preset="subtractive_only")
    on = {p for p, b in sub["passes"].items() if b["state"] == "on"}
    assert "P01_rests" in on and "P07_accents" not in on and "P05_holds" not in on
    ana = config.resolve(preset="analysis_only")
    assert not any(b["state"] == "on" for b in ana["passes"].values())
    assert config.resolve(preset="dsp_full")["backends"] == {"stems": "off", "notes": "off"}


def test_precedence_defaults_then_profile_then_file_then_set(tmp_path):
    f = tmp_path / "mine.json"
    f.write_text(json.dumps({"passes": {"P14_bodyflow": {"strength": "full"}, "P16_mines": {"state": "on"}},
                             "loop": {"max_rounds": 2}}))
    base = config.resolve()
    assert base["passes"]["P14_bodyflow"]["strength"] == "light" and base["loop"]["max_rounds"] == 3
    cfg = config.resolve(config=str(f))
    assert cfg["passes"]["P14_bodyflow"]["strength"] == "full" and cfg["passes"]["P16_mines"]["state"] == "on"
    assert cfg["loop"]["max_rounds"] == 2
    cfg = config.resolve(config=str(f), sets=["loop.max_rounds=1", "pass.P16_mines.state=off"])
    assert cfg["loop"]["max_rounds"] == 1 and cfg["passes"]["P16_mines"]["state"] == "off"
    assert config.resolve(seed=7)["seed"] == 7 and base["seed"] == 1


def test_the_flow_gate_off_or_bypassed_marks_the_run_unsafe():
    assert config.resolve(sets=["gate.flow.state=off"])["unsafe"] is True
    assert config.resolve(sets=["gate.flow.state=bypass"])["unsafe"] is True
    assert config.resolve(sets=["gate.hazard.state=off"])["unsafe"] is False


def test_the_digest_names_the_config():
    a, b = config.resolve(), config.resolve()
    assert config.digest(a) == config.digest(b) and len(config.digest(a)) == 16
    assert config.digest(config.resolve(sets=["loop.max_rounds=2"])) != config.digest(a)
    assert config.digest(config.resolve(profile="ddr")) != config.digest(a)


def test_switching_the_footing_model_switches_its_costs():
    a = config.resolve()
    b = config.resolve(sets=["footing.model=facing_forward"])
    assert b["footing"]["model"] == "facing_forward" and a["footing"] != b["footing"]


def test_budgets_by_difficulty_come_out_as_one_number():
    from stub_bible import StubBible
    cfg = config.resolve(config={"budgets": {"jump": {"per_100_notes": {"easy": 3, "hard": 9}}}})
    view = config.BibleView(StubBible(), cfg)
    assert view.for_slot("easy").budget("jump", "sm_casual")["per_100_notes"] == 3
    assert view.for_slot("hard").budget("jump", "sm_casual")["per_100_notes"] == 9
    # the file's numbers lie over the profile's, difficulty by difficulty; with no difficulty in view
    # the loosest applies (the file's 9 for Hard; the profile's own top is 8, for Challenge)
    assert view.for_slot("medium").budget("jump", "sm_casual")["per_100_notes"] == 7
    assert view.budget("jump", "sm_casual")["per_100_notes"] == 9
