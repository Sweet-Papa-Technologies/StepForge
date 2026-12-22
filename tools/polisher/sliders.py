"""sliders.py — the Polisher works with the sliders a chart was made with (0.3.1; body flow 0.3.2).

Flow reads the sliders (Jumps, Holds, Crossovers, Jacks, Footswitches, and the rhythm options) and
writes the chart to them. The Polisher has budgets and tastes of its own: jumps at the middle of
human charts, crossovers priced, footswitches denied, 16ths welcome from Medium up. Told nothing,
it pulls a slider chart back to those. Measured on 39 songs with 0.3.0: a no-jumps chart got 1.8%
of its notes back as jumps, 6% footswitches ended at 0.2%, an 8ths-only chart got 16ths back.

`--sliders` hands the Polisher what each difficulty was asked for, and the rules here lay the
user's numbers over the profile's. A rule only changes settings a config file could set, so a run
with sliders is an ordinary run with a config of its own; the resolved config (and its digest)
carries what was asked, what was set and the same in plain words (`sliders.told`).

  rule           when                              what the Polisher is told
  jumps, holds   the slider was set                the budget at a difficulty is the slider's value there
  crossovers     switched off, or set to 0         crossovers are denied at every difficulty
                 set to 6% or more                 a crossover is cheap (0.5), so none is stepped round,
                                                   and body flow (P14) runs at full strength (0.3.2)
  jacks          set to 0                          the repeats pass may write none
  footswitches   set above 0 on Hard or Challenge  allowed there, and a quick repeat of one arrow is
                                                   left alone there (it cannot be told from a switch)
  max_snap       "nothing finer than Nths"         `difficulty.max_snap` is N (it may tighten the
                                                   Bible's own finest step: pipeline.load_bible_for)

The budgets are set difficulty by difficulty. The other rules are read off the hardest difficulty
given, where every slider has its full range (the engine's ceilings turn most of them to 0 lower
down). Mines, streams, notes per second and level need no rule: the Polisher leaves mines where
they are and keeps a stream a stream.

Each rule is one switch: `sliders.follow.<rule>: off` in a profile or config file, or
`--set sliders.follow.<rule>=off`. `sliders.follow: off` is the Polisher of 0.3.0, sliders or not.
An explicit `--set` of anything a rule sets still wins over the rule.

The input (`--sliders`: a JSON file, or the JSON itself):

    {"charts": {"hard": {"style": {"jump_share": 0.12, "crossover_share": 0.0},
                         "options": {"max_subdivision": 8, "crossovers": false},
                         "rows": 412, "jumps": 49}}}

`style` holds the sliders as shares of the chart's rows; one left to the model is null or absent.
`rows` and `jumps` are the exported chart's own counts (optional): a Hold budget is counted per 100
arrows, and a jump is two.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .config import ConfigError

SLOTS = ("beginner", "easy", "medium", "hard", "challenge")
#: the sliders a rule reads, as the engine names them
SHARES = ("jump_share", "hold_share", "crossover_share", "jack_share", "footswitch_share")
OPTIONS = ("max_subdivision", "crossovers")
RULES = ("jumps", "holds", "crossovers", "jacks", "footswitches", "max_snap")

#: every kind of step the Polisher can treat as a guess-the-foot spot (its Beginner and Easy list)
RISKY_ALL = ("crossover", "doublestep", "doublestep_marked", "footswitch", "sideswitch", "spin",
             "facing_away", "side_leave")
#: from this share up the Crossovers slider is asking for more of them, not just allowing them
CROSSOVERS_UP_FROM = 0.06
CHEAP_CROSSOVER = 0.5
#: ... and the pass that writes turning figures runs at full strength
BODY_FLOW = "P14_bodyflow"
#: where a footswitch is allowed when it is asked for (the Bible denies it below Hard)
FOOTSWITCH_SLOTS = ("hard", "challenge")
CHEAP_FOOTSWITCH = 1.0
#: a chart's share of jump rows when nothing says (the middle of the shipped Hard budgets)
TYPICAL_JUMP_SHARE = 0.09


def read(source) -> dict | None:
    """The sliders from `source`: a mapping, the JSON itself, or the path of a JSON file."""
    if source is None:
        return None
    if isinstance(source, dict):
        return check(source)
    text = str(source).strip()
    try:
        if text.startswith("{"):
            return check(json.loads(text))
        path = Path(text)
        if not path.is_file():
            raise ConfigError(f"--sliders: no file {text!r}")
        return check(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as e:
        if isinstance(e, ConfigError):
            raise
        raise ConfigError(f"--sliders: not JSON ({e})") from None


def _count(value, where: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"{where}: expected a count, not {value!r}")
    return int(value)


def check(data) -> dict:
    """`data` in the one shape the rules read, difficulties in order. Raises ConfigError naming
    what is wrong: an unknown difficulty or a share outside 0..1 is an error, never a guess."""
    charts = data.get("charts") if isinstance(data, dict) else None
    if not isinstance(charts, dict):
        raise ConfigError('sliders: expected {"charts": {difficulty: {...}}}')
    seen = {}
    for name, chart in charts.items():
        slot = str(name).lower()
        if slot not in SLOTS:
            raise ConfigError(f"sliders.charts: unknown difficulty {name!r} (one of {', '.join(SLOTS)})")
        if not isinstance(chart, dict):
            raise ConfigError(f"sliders.charts.{slot}: expected a mapping")
        style = {}
        for field, value in (chart.get("style") or {}).items():
            if field not in SHARES or value is None:
                continue                                # a slider no rule reads, or one left to the model
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise ConfigError(f"sliders.charts.{slot}.style.{field}: expected a share from 0 to 1, "
                                  f"not {value!r}")
            style[field] = round(float(value), 4)
        options = {}
        given = chart.get("options") or {}
        snap = given.get("max_subdivision")
        if snap is not None:
            if isinstance(snap, bool) or not isinstance(snap, int) or snap < 1:
                raise ConfigError(f"sliders.charts.{slot}.options.max_subdivision: expected a note "
                                  f"value such as 8, not {snap!r}")
            options["max_subdivision"] = snap
        if given.get("crossovers") is False:
            options["crossovers"] = False
        seen[slot] = {"style": style, "options": options,
                      "rows": _count(chart.get("rows"), f"sliders.charts.{slot}.rows"),
                      "jumps": _count(chart.get("jumps"), f"sliders.charts.{slot}.jumps")}
    return {"charts": {slot: seen[slot] for slot in SLOTS if slot in seen}}


def follow(cfg: dict) -> dict:
    """{rule: bool} from the config's `sliders.follow` (every rule on when it says nothing)."""
    block = (cfg.get("sliders") or {}).get("follow", True)

    def switch(value, where: str) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("on", "off"):
            return value.lower() == "on"
        raise ConfigError(f"{where}: expected on or off, not {value!r}")

    if isinstance(block, dict):
        for key in block:
            if key not in RULES:
                raise ConfigError(f"sliders.follow: unknown rule {key!r} (one of {', '.join(RULES)})")
        return {r: switch(block.get(r, True), f"sliders.follow.{r}") for r in RULES}
    every = switch(True if block is None else block, "sliders.follow")
    return {r: every for r in RULES}


def jump_share(chart: dict) -> float:
    """The share of a chart's rows that are jumps: counted when the counts were given, else what
    was asked, else a typical chart's."""
    rows, jumps = chart.get("rows"), chart.get("jumps")
    if rows and jumps is not None:
        return min(1.0, jumps / rows)
    asked = (chart.get("style") or {}).get("jump_share")
    return TYPICAL_JUMP_SHARE if asked is None else asked


def _risky(cfg: dict, slot: str) -> list:
    risky = (cfg.get("ambiguity") or {}).get("risky")
    if isinstance(risky, dict):
        risky = risky.get(slot, risky.get("challenge"))
    return list(risky or ())


def plan(sliders: dict, cfg: dict) -> dict:
    """{'set': {setting: value}, 'told': [the same in plain words]} for `sliders` (as `check`
    returns them) on top of `cfg`, the config resolved as far as its profile and config file."""
    on = follow(cfg)
    charts = sliders.get("charts") or {}
    order = [s for s in SLOTS if s in charts]
    out, told = {}, []
    if not order:
        return {"set": out, "told": told}
    top = charts[order[-1]]
    style, options = top["style"], top["options"]
    costs = (cfg.get("footing") or {}).get("costs") or {}

    def budgets(rule: str, field: str, bible_id: str, word: str) -> None:
        if not on[rule]:
            return
        got = {}
        for slot in order:
            asked = charts[slot]["style"].get(field)
            if asked is None:
                continue
            # the Polisher counts per 100 arrows and a jump is two; a slider is a share of the rows
            jumps = asked if field == "jump_share" else jump_share(charts[slot])
            got[slot] = round(100.0 * asked / (1.0 + jumps), 1)
            out[f"budgets.{bible_id}.per_100_notes.{slot}"] = got[slot]
        if got:
            shown = ", ".join(f"{s.capitalize()} {got[s]:g}" for s in list(got)[-2:])
            told.append(f"{word} budget from the slider ({shown} per 100 arrows)")

    budgets("jumps", "jump_share", "jump", "jump")
    budgets("holds", "hold_share", "hold", "hold")

    denied = False
    cross = style.get("crossover_share")
    if on["crossovers"]:
        if options.get("crossovers") is False or cross == 0:
            denied = True
            out["patterns.crossover"] = "deny"
            out["ambiguity.risky"] = list(RISKY_ALL)
            told.append("crossovers denied")
        elif cross is not None and cross >= CROSSOVERS_UP_FROM:
            if costs.get("crossover", 0) > CHEAP_CROSSOVER:
                out["footing.costs.crossover"] = CHEAP_CROSSOVER
                told.append(f"crossovers made cheap ({CHEAP_CROSSOVER:g} in place of {costs['crossover']:g})")
            # 0.3.2: body flow at full strength too, as the ddr profile runs it (sm_casual: light).
            # Not where a crossover has no price at all (the keyboard profile: hands, not feet).
            flow = (cfg.get("passes") or {}).get(BODY_FLOW) or {}
            if "crossover" in costs and (flow.get("state", "on") != "on" or flow.get("strength") != "full"):
                if flow.get("state", "on") != "on":
                    out[f"passes.{BODY_FLOW}.state"] = "on"
                if flow.get("strength") != "full":
                    out[f"passes.{BODY_FLOW}.strength"] = "full"
                told.append("body flow at full strength"
                            + (f" (in place of {flow['strength']})"
                               if flow.get("strength") and flow.get("state", "on") == "on" else ""))

    if on["jacks"] and style.get("jack_share") == 0:
        out["budgets.jack"] = {"per_section": 0, "per_100_notes": 0}
        told.append("no jacks from the repeats pass")

    switch_slots = [s for s in FOOTSWITCH_SLOTS
                    if s in charts and (charts[s]["style"].get("footswitch_share") or 0) > 0]
    if on["footswitches"] and switch_slots:
        asked = max(charts[s]["style"]["footswitch_share"] for s in switch_slots)
        per_100 = round(100.0 * asked, 1)
        out["patterns.footswitch"] = {s: "allow" for s in switch_slots}
        out["budgets.footswitch"] = {"per_section": max(4, math.ceil(per_100 * 4 / 6)),
                                     "per_100_notes": per_100}
        for slot in switch_slots:
            # a footswitch alone is no longer a guess to repair there (a crossover stays one only
            # where it is denied)
            mine = list(RISKY_ALL) if denied else _risky(cfg, slot)
            out[f"ambiguity.risky.{slot}"] = [k for k in mine if k != "footswitch"]
        if costs.get("footswitch", 0) > CHEAP_FOOTSWITCH:
            out["footing.costs.footswitch"] = CHEAP_FOOTSWITCH
        fast = (cfg.get("cues") or {}).get("fast_jacks", "on")
        table = dict(fast) if isinstance(fast, dict) else {s: fast for s in SLOTS}
        if any(table.get(s, table.get("challenge", "on")) == "on" for s in switch_slots):
            table = {s: table.get(s, table.get("challenge", "on")) for s in SLOTS}
            table.update({s: "off" for s in switch_slots})
            out["cues.fast_jacks"] = table
        where = " and ".join(s.capitalize() for s in switch_slots)
        told.append(f"footswitches allowed on {where}, quick repeats on one arrow left alone there")

    snap = options.get("max_subdivision")
    if on["max_snap"] and snap is not None:
        out["difficulty.max_snap"] = snap
        told.append(f"nothing finer than {snap}ths")
    return {"set": out, "told": told}


def _lay(cfg: dict, key: str, value) -> None:
    """One setting of a plan on the config. A setting for one difficulty laid on a single value
    turns that value into a table by difficulty first, so the other difficulties keep it."""
    parts = key.split(".")
    node = cfg
    for i, part in enumerate(parts[:-1]):
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            last = i == len(parts) - 2 and parts[-1] in SLOTS
            nxt = {s: copy.deepcopy(nxt) for s in SLOTS} if last and nxt is not None else {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = copy.deepcopy(value)


def _whole_table(cfg: dict, bible_id: str, key: str) -> None:
    """Make `budgets.<bible_id>.<key>` a table that names every difficulty before one of them is
    set, so the others keep the number they had. A table the config already has is left as it is.
    A single number becomes that number at every difficulty. With nothing in the config the
    numbers are the Bible's own for this profile (None where it sets no budget)."""
    block = cfg.setdefault("budgets", {}).setdefault(bible_id, {})
    have = block.get(key)
    if isinstance(have, dict):
        return
    if have is None:
        from .bible import load_bible
        try:
            have = (load_bible(cfg.get("bible") or None).budget(bible_id, cfg["profile"]) or {}).get(key)
        except (KeyError, ValueError):                  # a profile or an ID the Bible does not know
            have = None
    if isinstance(have, dict):
        nums = [v for v in have.values() if v is not None]
        loosest = max(nums) if nums else None           # as the Bible reads its own table
        block[key] = {s: have.get(s, loosest) for s in SLOTS}
    else:
        block[key] = {s: have for s in SLOTS}


def apply(cfg: dict, sliders) -> dict:
    """Lay the rules for `sliders` (anything `read` takes) on `cfg` in place, and record them in
    `cfg['sliders']`. With no rule in play (every slider left to the model, or the rules switched
    off) the config is left exactly as it was. Returns the plan."""
    asked = read(sliders)
    if not asked:
        return {"set": {}, "told": []}
    result = plan(asked, cfg)
    if not result["set"]:
        return result
    for key, value in result["set"].items():
        parts = key.split(".")
        if len(parts) == 4 and parts[0] == "budgets" and parts[3] in SLOTS:
            _whole_table(cfg, parts[1], parts[2])
        _lay(cfg, key, value)
    on = follow(cfg)
    cfg["sliders"] = {"follow": {r: "on" if on[r] else "off" for r in RULES},
                      "asked": asked["charts"], "set": result["set"], "told": result["told"]}
    return result
