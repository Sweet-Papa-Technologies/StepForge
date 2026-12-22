"""v0.3.1 (Dec 2026): the Polisher works with the sliders a chart was made with.

0.3.0 knew nothing of the sliders and pulled a slider chart back to budgets of its own: on the 39
own-music songs a no-jumps chart got 1.8% of its notes back as jumps, 6% footswitches ended at
0.2%, an 8ths-only chart got 16ths back. `--sliders` (sliders.py) hands it what each difficulty
was asked for:

  1  the rules: jump and hold budgets from the slider, crossovers denied or made cheap, no jacks,
     footswitches allowed on Hard and Challenge, nothing finer than Nths
  2  each rule is one switch (`sliders.follow`), an explicit --set still wins, and a run with
     nothing asked is the 0.3.0 run to the digest
  3  `difficulty.max_snap` may tighten the Bible's finest step (it was not heard before)
  4  `cues.fast_jacks` may be given by difficulty
"""
from __future__ import annotations

import json

import pytest

from helpers import chart_of, empty_map, walk
from polisher import __version__, config, passes, pipeline, sliders
from polisher.bible import load_bible
from polisher.__main__ import main
from polisher.cues import jump_budget
from polisher.engine import Run
from test_pipeline import song  # noqa: F401 — the made-up song folder
from test_v03 import cues_of, jack_chart, real_run

#: the config digests of 0.3.0 (tag polisher-v0.3.0): a run with no sliders must keep them
DIGESTS_030 = {"ddr": "449a8325479d72c4", "itg_tech": "ba133e0e7ef6b20a", "itg_stamina": "4914de5ab54e3de3",
               "sm_casual": "ec233a23821aa48b", "keyboard": "b98b6e0938d21b22"}
SLOTS = sliders.SLOTS


def asked(top=None, options=None, **by_slot) -> dict:
    """Sliders for every difficulty: `top` on Hard and Challenge (the engine's ceilings leave the
    switches at 0 lower down), `by_slot` for one difficulty's own."""
    charts = {}
    for slot in SLOTS:
        style = dict(by_slot.get(slot) or {})
        if slot in ("hard", "challenge"):
            style = {**(top or {}), **style}
        charts[slot] = {"style": style, "options": dict(options or {}), "rows": 400, "jumps": 40}
    return {"charts": charts}


def told(cfg) -> list:
    return (cfg.get("sliders") or {}).get("told") or []


def settings(cfg) -> dict:
    """The config without the record of the sliders: what the run reads."""
    return {k: v for k, v in cfg.items() if k != "sliders"}


# ---- nothing asked is 0.3.0 ------------------------------------------------------------------- #

def test_the_version_and_the_rules_untouched():
    assert __version__ == "0.3.2" and load_bible().version == "0.3.0"


@pytest.mark.parametrize("profile", config.PROFILES)
def test_a_run_with_no_sliders_has_the_config_of_0_3_0(profile):
    assert config.digest(config.resolve(profile=profile)) == DIGESTS_030[profile]
    # the engine hands the sliders over even when every one was left to the model
    nothing = {"charts": {s: {"style": {}, "options": {}, "rows": 300, "jumps": 30} for s in SLOTS}}
    cfg = config.resolve(profile=profile, sliders=nothing)
    assert "sliders" not in cfg and config.digest(cfg) == DIGESTS_030[profile]


def test_a_slider_no_rule_reads_changes_nothing():
    only = {"charts": {"hard": {"style": {"mine_share": 0.05, "stream_share": 0.6, "nps_norm": 0.4,
                                          "jump_share": None}, "options": {"stream": True}}}}
    assert config.digest(config.resolve(sliders=only)) == DIGESTS_030["sm_casual"]


# ---- 1 the rules ------------------------------------------------------------------------------ #

def test_the_jump_budget_is_the_sliders_value_at_each_difficulty():
    cfg = config.resolve(sliders=asked({"jump_share": 0.0}, medium={"jump_share": 0.07},
                                       easy={"jump_share": 0.07}, beginner={"jump_share": 0.03}))
    bible = pipeline.load_bible_for(cfg)
    got = {s: jump_budget(cfg, bible.for_slot(s), "sm_casual", s)[0] for s in SLOTS}
    # per 100 arrows, and a jump is two arrows: 7% of the rows is 6.5 jumps in 100 arrows
    assert got == {"beginner": 2.9, "easy": 6.5, "medium": 6.5, "hard": 0.0, "challenge": 0.0}
    assert told(cfg) == ["jump budget from the slider (Hard 0, Challenge 0 per 100 arrows)"]
    stock = config.resolve()
    assert jump_budget(stock, pipeline.load_bible_for(stock).for_slot("hard"), "sm_casual", "hard")[0] == 7.5


def test_a_difficulty_the_sliders_do_not_speak_for_keeps_its_budget():
    one = {"charts": {"hard": {"style": {"jump_share": 0.12, "hold_share": 0.02}, "options": {},
                               "rows": 500, "jumps": 60}}}
    for profile in ("sm_casual", "itg_stamina", "keyboard"):        # a table, a table of the Bible's, none
        cfg, stock = config.resolve(profile=profile, sliders=one), config.resolve(profile=profile)
        bible, was = pipeline.load_bible_for(cfg), pipeline.load_bible_for(stock)
        for bid in ("jump", "hold"):
            for slot in SLOTS:
                now = bible.for_slot(slot).budget(bid, profile)["per_100_notes"]
                if slot == "hard":
                    assert now == {"jump": 10.7, "hold": 1.8}[bid]              # 12 / 1.12 and 2 / 1.12
                else:
                    assert now == was.for_slot(slot).budget(bid, profile)["per_100_notes"], (profile, bid, slot)


def test_a_hold_budget_is_counted_in_arrows():
    chart = {"style": {"hold_share": 0.05}, "options": {}}
    plan = lambda **more: sliders.plan(sliders.check({"charts": {"hard": {**chart, **more}}}), config.resolve())
    assert plan(rows=200, jumps=50)["set"] == {"budgets.hold.per_100_notes.hard": 4.0}       # 5 / 1.25
    assert plan()["set"] == {"budgets.hold.per_100_notes.hard": 4.6}                        # a typical chart
    both = sliders.plan(sliders.check({"charts": {"hard": {"style": {"hold_share": 0.05, "jump_share": 0.0},
                                                         "options": {}}}}), config.resolve())
    assert both["set"]["budgets.hold.per_100_notes.hard"] == 5.0                            # what was asked


def test_crossovers_switched_off_are_denied_everywhere():
    for sl in (asked({"crossover_share": 0.0}), asked(options={"crossovers": False})):
        cfg = config.resolve(sliders=sl)
        bible = pipeline.load_bible_for(cfg)
        assert all(bible.rule("crossover", "sm_casual", s) == "deny" for s in SLOTS)
        assert all("crossover" in config.ambiguity_for(cfg, s)["risky"] for s in SLOTS)
        assert told(cfg) == ["crossovers denied"]
    stock = config.resolve()
    assert pipeline.load_bible_for(stock).rule("crossover", "sm_casual", "hard") != "deny"
    assert "crossover" not in config.ambiguity_for(stock, "hard")["risky"]


CHEAP = "crossovers made cheap (0.5 in place of 2.2)"
FULL = "body flow at full strength (in place of light)"         # 0.3.2


def test_crossovers_turned_up_are_made_cheap_and_a_few_are_not():
    up = config.resolve(sliders=asked({"crossover_share": 0.15}))
    assert up["footing"]["costs"]["crossover"] == 0.5
    assert told(up) == [CHEAP, FULL]
    few = config.resolve(sliders=asked({"crossover_share": 0.03}))
    assert "sliders" not in few and few["footing"]["costs"]["crossover"] == 2.2
    hands = config.resolve(profile="keyboard", sliders=asked({"crossover_share": 0.15}))
    assert "sliders" not in hands                       # no crossover on a keyboard: nothing to make cheap


# ---- 0.3.2: crossovers turned up also run body flow at full strength ------------------------- #

def test_crossovers_turned_up_run_body_flow_at_full_strength():
    stock = config.resolve()
    assert stock["passes"]["P14_bodyflow"] == {"state": "on", "strength": "light", "lean_deg": 45.0,
                                               "span_beats": 2.0}          # sm_casual as shipped
    up = config.resolve(sliders=asked({"crossover_share": 0.06}))
    assert up["passes"]["P14_bodyflow"]["strength"] == "full" and up["passes"]["P14_bodyflow"]["state"] == "on"
    assert up["sliders"]["set"]["passes.P14_bodyflow.strength"] == "full"
    # nothing else about the pass moves, and the pass really is the one the run uses
    assert {k: v for k, v in up["passes"]["P14_bodyflow"].items() if k != "strength"} == \
        {k: v for k, v in stock["passes"]["P14_bodyflow"].items() if k != "strength"}
    # below 6% the slider allows crossovers, it does not ask for more: nothing is set
    assert "sliders" not in config.resolve(sliders=asked({"crossover_share": 0.059}))


def test_body_flow_is_left_alone_where_it_is_already_full_or_means_nothing():
    ddr = config.resolve(profile="ddr", sliders=asked({"crossover_share": 0.15}))
    assert told(ddr) == ["crossovers made cheap (0.5 in place of 1.5)"]            # ddr runs it full already
    assert ddr["passes"]["P14_bodyflow"]["strength"] == "full"
    hands = config.resolve(profile="keyboard", sliders=asked({"crossover_share": 0.15}))
    assert "sliders" not in hands and config.digest(hands) == DIGESTS_030["keyboard"]
    off = config.resolve(sliders=asked({"crossover_share": 0.0}))                  # switched off: denied, flow untouched
    assert off["passes"]["P14_bodyflow"]["strength"] == "light"


def test_body_flow_follows_the_crossovers_switch_and_an_explicit_setting_wins():
    quiet = config.resolve(sliders=asked({"crossover_share": 0.15}), sets=["sliders.follow.crossovers=off"])
    assert quiet["passes"]["P14_bodyflow"]["strength"] == "light" and quiet["footing"]["costs"]["crossover"] == 2.2
    mine = config.resolve(sliders=asked({"crossover_share": 0.15}), sets=["passes.P14_bodyflow.strength=light"])
    assert mine["passes"]["P14_bodyflow"]["strength"] == "light" and mine["footing"]["costs"]["crossover"] == 0.5


def test_jacks_at_zero_stop_the_repeats_pass_writing_any():
    cfg = config.resolve(sliders=asked({"jack_share": 0.0}))
    assert pipeline.load_bible_for(cfg).for_slot("hard").budget("jack", "sm_casual")["per_100_notes"] == 0
    assert told(cfg) == ["no jacks from the repeats pass"]
    assert "sliders" not in config.resolve(sliders=asked({"jack_share": 0.08}))      # no rule for more of them


def test_footswitches_asked_for_are_allowed_on_hard_and_challenge():
    cfg = config.resolve(sliders=asked({"footswitch_share": 0.06}))
    bible, stock = pipeline.load_bible_for(cfg), pipeline.load_bible_for(config.resolve())
    for slot in SLOTS:
        top = slot in ("hard", "challenge")
        assert (bible.rule("footswitch", "sm_casual", slot) == "allow") is top
        assert bible.rule("footswitch", "sm_casual", slot) == ("allow" if top else stock.rule("footswitch", "sm_casual", slot))
        assert ("footswitch" in config.ambiguity_for(cfg, slot)["risky"]) is not top
        assert cfg["cues"]["fast_jacks"][slot] == ("off" if top else "on")
    assert "crossover" not in config.ambiguity_for(cfg, "hard")["risky"]             # as the profile has it
    assert cfg["budgets"]["footswitch"] == {"per_section": 4, "per_100_notes": 6.0}
    assert cfg["footing"]["costs"]["footswitch"] == 1.0
    assert told(cfg) == ["footswitches allowed on Hard and Challenge, quick repeats on one arrow left alone there"]
    # asked for on Challenge alone: allowed there alone
    one = config.resolve(sliders=asked(challenge={"footswitch_share": 0.1}))
    assert one["cues"]["fast_jacks"] == {**{s: "on" for s in SLOTS}, "challenge": "off"}
    assert one["budgets"]["footswitch"] == {"per_section": 7, "per_100_notes": 10.0}
    # a profile that already leaves quick repeats alone keeps its one word
    assert config.resolve(profile="itg_tech", sliders=asked({"footswitch_share": 0.06}))["cues"]["fast_jacks"] == "off"


def test_footswitches_with_crossovers_off_keep_the_crossover_a_guess():
    cfg = config.resolve(sliders=asked({"footswitch_share": 0.06, "crossover_share": 0.0}))
    for slot in SLOTS:
        risky = config.ambiguity_for(cfg, slot)["risky"]
        assert "crossover" in risky and ("footswitch" in risky) is (slot not in ("hard", "challenge"))


def test_the_switches_are_read_off_the_hardest_difficulty_given():
    # Easy, Medium and Hard only (the engine's default three): Hard is the top
    three = {"charts": {s: {"style": {"crossover_share": 0.0 if s != "hard" else 0.15}, "options": {}}
                        for s in ("easy", "medium", "hard")}}
    assert told(config.resolve(sliders=three)) == [CHEAP, FULL]


def test_nothing_finer_than_8ths_reaches_every_reader_of_the_limit():
    cfg = config.resolve(sliders=asked(options={"max_subdivision": 8}))
    assert told(cfg) == ["nothing finer than 8ths"] and cfg["difficulty"]["max_snap"] == 8
    bible = pipeline.load_bible_for(cfg)
    assert [bible.limit("step", "max_snap", "sm_casual", s) for s in SLOTS] == [4, 8, 8, 8, 8]
    ch = chart_of(walk(16), slot="challenge", bpm=120.0)
    run = Run(ch, empty_map(ch), cfg, bible, passes.build(), song_hash="t")     # the run, its cue reader, the Bible
    assert run.max_snap == 8 and run.builder.max_snap == 8
    assert bible.verdict("step", "sm_casual", "challenge", snap=16) == "deny"
    assert bible.verdict("step", "sm_casual", "challenge", snap=8) != "deny"
    stock = config.resolve()
    assert Run(ch, empty_map(ch), stock, pipeline.load_bible_for(stock), passes.build(), song_hash="t").max_snap == 192


# ---- 2 switches, --set, errors ---------------------------------------------------------------- #

EVERYTHING = asked({"jump_share": 0.0, "hold_share": 0.02, "crossover_share": 0.15, "jack_share": 0.0,
                    "footswitch_share": 0.06}, options={"max_subdivision": 8})


def test_follow_off_is_the_polisher_of_0_3_0_whatever_was_asked():
    for off in (["sliders.follow=off"], ["sliders.follow=false"]):
        cfg = config.resolve(sliders=EVERYTHING, sets=off)
        assert settings(cfg) == settings(config.resolve()) and not told(cfg)
    assert settings(config.resolve(config={"sliders": {"follow": False}}, sliders=EVERYTHING)) == settings(config.resolve())


@pytest.mark.parametrize("rule,gone", [("jumps", "jump budget"), ("holds", "hold budget"),
                                       ("crossovers", ("crossovers", "body flow")),    # 0.3.2: two lines, one switch
                                       ("jacks", "no jacks"), ("footswitches", "footswitches"),
                                       ("max_snap", "nothing finer")])
def test_each_rule_is_one_switch(rule, gone):
    every = told(config.resolve(sliders=EVERYTHING))
    assert len(every) == 7
    cfg = config.resolve(sliders=EVERYTHING, sets=[f"sliders.follow.{rule}=off"])
    assert [t for t in every if not t.startswith(gone)] == told(cfg)
    assert cfg["sliders"]["follow"][rule] == "off"


def test_an_explicit_set_wins_over_a_rule_wherever_it_stands():
    for sets in (["budgets.jump.per_100_notes.hard=5", "sliders.follow.jacks=off"],
                 ["sliders.follow.jacks=off", "budgets.jump.per_100_notes.hard=5"]):
        cfg = config.resolve(sliders=EVERYTHING, sets=sets)
        assert cfg["budgets"]["jump"]["per_100_notes"]["hard"] == 5
        assert cfg["budgets"]["jump"]["per_100_notes"]["challenge"] == 0.0
        assert "no jacks from the repeats pass" not in told(cfg)


@pytest.mark.parametrize("bad,says", [
    ({"charts": {"expert": {"style": {}}}}, "unknown difficulty 'expert'"),
    ({"charts": {"hard": {"style": {"jump_share": 12}}}}, "share from 0 to 1"),
    ({"charts": {"hard": {"style": {"jump_share": "lots"}}}}, "share from 0 to 1"),
    ({"charts": {"hard": {"options": {"max_subdivision": "8ths"}}}}, "note value"),
    ({"charts": {"hard": {"style": {}, "rows": -4}}}, "expected a count"),
    ({"hard": {"style": {}}}, 'expected {"charts"'),
    ("{not json", "not JSON"),
    ("/no/such/sliders.json", "no file"),
])
def test_sliders_that_cannot_be_read_are_an_error_that_says_why(bad, says):
    with pytest.raises(config.ConfigError, match=says.replace("{", r"\{")):
        config.resolve(sliders=bad)


def test_an_unknown_rule_is_an_error_never_a_no_op():
    with pytest.raises(config.ConfigError, match="unknown rule 'jump'"):
        config.resolve(sets=["sliders.follow.jump=off"])
    with pytest.raises(config.ConfigError, match="expected on or off"):
        config.resolve(sets=["sliders.follow=maybe"])


def test_sliders_are_read_from_json_or_a_file(tmp_path):
    path = tmp_path / "sliders.json"
    path.write_text(json.dumps(EVERYTHING))
    a = config.resolve(sliders=EVERYTHING)
    assert config.digest(a) == config.digest(config.resolve(sliders=json.dumps(EVERYTHING)))
    assert config.digest(a) == config.digest(config.resolve(sliders=str(path)))
    assert a["sliders"]["asked"]["hard"]["style"]["jump_share"] == 0.0 and a["sliders"]["set"]


# ---- 3 the stricter finest step holds ---------------------------------------------------------- #

@pytest.mark.parametrize("profile", config.PROFILES)
def test_the_shipped_configs_tighten_nothing(profile):
    cfg = config.resolve(profile=profile)
    bible, raw = pipeline.load_bible_for(cfg), load_bible()
    assert all(bible.limit("step", "max_snap", profile, s) == raw.limit("step", "max_snap", profile, s) for s in SLOTS)
    assert bible.entry("step")["limits"]["max_snap"] == raw.entry("step")["limits"]["max_snap"]


def test_a_config_may_tighten_the_finest_step_and_never_loosen_it():
    limit = lambda cfg: [pipeline.load_bible_for(cfg).limit("step", "max_snap", "sm_casual", s) for s in SLOTS]
    assert limit(config.resolve()) == [4, 8, 16, 16, 192]
    assert limit(config.resolve(sets=["difficulty.max_snap=8"])) == [4, 8, 8, 8, 8]
    assert limit(config.resolve(sets=["difficulty.max_snap.challenge=16"])) == [4, 8, 16, 16, 16]
    assert limit(config.resolve(sets=["difficulty.max_snap=192"])) == [4, 8, 16, 16, 192]
    # the Bible data on disk is never touched: the next run starts from it
    assert load_bible().entry("step")["limits"]["max_snap"]["hard"] == 16


# ---- 4 quick repeats by difficulty ------------------------------------------------------------- #

def test_the_quick_repeat_rule_can_be_off_at_some_difficulties():
    table = "cues.fast_jacks={beginner: 'on', easy: 'on', medium: 'on', hard: 'off', challenge: 'off'}"
    figure = "LRDDDUR"                                          # Down three times, an 8th apart at 155 BPM
    assert cues_of(real_run(jack_chart(figure, slot="medium"), sets=[table]), "fast_jack")
    assert not cues_of(real_run(jack_chart(figure, slot="hard"), sets=[table]), "fast_jack")
    assert cues_of(real_run(jack_chart(figure, slot="hard")), "fast_jack")
    assert not cues_of(real_run(jack_chart(figure, slot="hard"), sets=["cues.fast_jacks='off'"]), "fast_jack")


# ---- the whole run ----------------------------------------------------------------------------- #

def test_a_polish_with_sliders_says_so_in_the_summary_the_log_and_the_report(song, tmp_path):  # noqa: F811
    sl = {"charts": {"easy": {"style": {"jump_share": 0.0}, "options": {"max_subdivision": 8}},
                     "hard": {"style": {"jump_share": 0.0, "jack_share": 0.0}, "options": {"max_subdivision": 8}}}}
    out = tmp_path / "out"
    assert main(["polish", str(song), "--out", str(out), "--cache", str(tmp_path / "cache"), "--quiet",
                 "--sliders", json.dumps(sl)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    said = ["jump budget from the slider (Easy 0, Hard 0 per 100 arrows)", "no jacks from the repeats pass",
            "nothing finer than 8ths"]
    assert summary["sliders"] == said and summary["polisher"] == __version__
    assert summary["config_digest"] != DIGESTS_030["sm_casual"]
    edits = json.loads((out / "edits.json").read_text())
    assert edits["config"]["sliders"]["told"] == said and edits["config"]["difficulty"]["max_snap"] == 8
    assert "sliders: jump budget from the slider" in (out / "polish.log").read_text()
    assert "nothing finer than 8ths" in (out / "report.html").read_text()
    for chart in summary["charts"]:                             # no jump added to a chart asked for none
        assert chart["metrics_after"]["jumps"] <= chart["metrics_before"]["jumps"]
    # the same folder with nothing said is the 0.3.0 run
    plain = tmp_path / "plain"
    assert main(["polish", str(song), "--out", str(plain), "--cache", str(tmp_path / "cache"), "--quiet"]) == 0
    stock = json.loads((plain / "summary.json").read_text())
    assert "sliders" not in stock and stock["config_digest"] == DIGESTS_030["sm_casual"]


def test_the_command_refuses_sliders_it_cannot_read(song, tmp_path, capsys):  # noqa: F811
    assert main(["polish", str(song), "--out", str(tmp_path / "o"), "--sliders", '{"charts": {"expert": {}}}']) == 2
    assert "unknown difficulty 'expert'" in capsys.readouterr().err
