"""bible_gates.py — two gates of a polished chart, judged by the rulebook it was polished to.

The engine's five gates (adapters/stepmania/qa.py) carry the generator's own limits: a hold-share
ceiling per difficulty (grammar.BUDGETS) and a foot-flow ceiling read with the generator's own
footing and crossover tolerance. That is the ruler for the chart the model wrote (Flow v1.6 —
Classic), and it stays so. A chart the StepForge Polisher has been through (Flow v1.9) was written
to another rulebook: the Step Bible as the active player profile reads it, which allows more held
notes at Easy, Medium and Hard, a slow crossover from Easy up, and decides the feet with its own
foot model. Measured with the generator's ruler, most polished charts failed a gate for doing what
the profile asked.

So for a polished chart the two gates that have a counterpart in the profile are judged again here,
with the Polisher's own rules and its own code:

  hold_share    held notes (holds and rolls) per 100 arrows against the profile's hold budget for
                the difficulty (`budgets.hold.per_100_notes`). The count and the number are the
                ones the Polisher's budget gate uses.
  flow_ceiling  no step the Bible forbids these players at this difficulty. The run's own foot
                model reads the chart (polisher.engine.model_for: every flow pattern the Bible
                denies here is a hard fault, with doublesteps, turns away from the screen, crossed
                jumps and jump jacks) and must find no hard fault; and every crossover must be one
                the Bible permits here, its speed included (Bible.verdict with `limits.max_snap`:
                quarter notes at Easy for casual players, for one). `CROSSOVER_SPEED` turns the
                speed half off.

A slider rule is part of the profile as the run read it. `Rules` resolves the config from the
profile, backends and slider inputs the run was given, and `digest` is there to be compared with
the run's own (`summary.json`: `config_digest`), so a chart is never judged by limits it was not
polished to.

The other three gates (onset alignment, panel balance, density against energy) have no counterpart
in a profile and stay the engine's, measured on the polished chart.

Nothing here changes a chart, the Polisher or its data: it reads them.
"""
from __future__ import annotations

GATES = ("hold_share", "flow_ceiling")
RULEBOOK = "step_bible"

#: Hold each crossover to the finest note value the Bible gives it at the difficulty
#: (`limits.max_snap`) as well as to its allow/deny rule. Off, a crossover only has to be allowed.
CROSSOVER_SPEED = True

#: how many places in the chart a reason names
_SHOWN = 3

#: a hard fault of the Polisher's foot model, in words: (one, several)
_FAULTS = {
    "doublestep": ("double step", "double steps"),
    "doublestep_marked": ("double step after a mine", "double steps after a mine"),
    "facing_away": ("turn away from the screen", "turns away from the screen"),
    "spin": ("spin", "spins"),
    "crossover": ("crossover", "crossovers"),
    "footswitch": ("footswitch", "footswitches"),
    "footswitch_marked": ("footswitch after a mine", "footswitches after a mine"),
    "sideswitch": ("sideswitch", "sideswitches"),
    "sideswitch_marked": ("sideswitch after a mine", "sideswitches after a mine"),
    "bracket": ("bracket", "brackets"),
    "jump_crossed": ("crossed jump", "crossed jumps"),
    "jump_jack": ("jump jack", "jump jacks"),
    "held_foot_move": ("step by a foot that is holding", "steps by a foot that is holding"),
    "unplayable": ("step no foot can take", "steps no foot can take"),
}


def _clock(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _at(times) -> str:
    """' (0:46, 1:02, 1:15 …)' for the places a reason names."""
    times = sorted(times)
    if not times:
        return ""
    more = " …" if len(times) > _SHOWN else ""
    return f" ({', '.join(_clock(t) for t in times[:_SHOWN])}{more})"


def _number(value) -> str:
    return f"{float(value):g}"


def _nth(snap) -> str:
    """A note value in words: 'quarter', '8th', '16th'."""
    return "quarter" if float(snap) == 4 else f"{_number(snap)}th"


class Rules:
    """The Step Bible as one profile reads it for one run: the Polisher's resolved config and its
    view of the Bible. `sliders`, `stems` and `notes` are what the run was given
    (polish_stage.polisher_argv), so `digest` is the run's `config_digest` when they are."""

    def __init__(self, profile: str, sliders: dict | None = None, stems: str = "off",
                 notes: str = "off"):
        from polisher import config
        from polisher.pipeline import load_bible_for
        self.profile = profile
        self.cfg = config.resolve(profile=profile, sliders=sliders,
                                  sets=[f"backends.stems={stems}", f"backends.notes={notes}"])
        self.digest = config.digest(self.cfg)
        self.bible = load_bible_for(self.cfg)
        self.version = str(getattr(self.bible, "version", "") or "")

    def hold_limit(self, slot: str):
        """Held notes per 100 arrows the profile allows at `slot`; None for no limit."""
        return self.bible.for_slot(slot).budget("hold", self.profile).get("per_100_notes")


def _holds(rules: Rules, chart, slot: str) -> dict:
    from polisher.model import LONG_TYPES
    rows = chart.rows()
    arrows = sum(len(r.cols) for r in rows)
    held = sum(1 for r in rows for n in r.notes if n.type in LONG_TYPES)
    limit = rules.hold_limit(slot)
    per_100 = 100.0 * held / arrows if arrows else 0.0
    out = {"pass": True, "holds": held, "arrows": arrows, "per_100": round(per_100, 2),
           "limit": limit, "rule": "no limit on held notes", "why": []}
    if limit is None:
        return out
    limit = float(limit)
    out["rule"] = f"at most {_number(limit)} held notes per 100 arrows"
    if per_100 > limit + 1e-9:
        allowed = int(limit * arrows / 100.0 + 1e-9)
        out["pass"] = False
        out["why"] = [f"{held} held notes in {arrows} arrows: "
                      f"{_number(limit)} per 100 allows {allowed}"]
    return out


def _flow(rules: Rules, chart, slot: str) -> dict:
    from polisher import config, patterns
    from polisher.engine import model_for
    from polisher.footmodel import analyze
    view = rules.bible.for_slot(slot)
    model = model_for(rules.cfg, view, slot)
    rows = chart.rows()
    found = analyze(chart, model, config.ambiguity_for(rules.cfg, slot), assign=True)
    faults: dict = {}
    for e in found.faults:
        when = rows[e.row].time_s if 0 <= e.row < len(rows) else 0.0
        faults.setdefault(e.kind, []).append(float(when))
    why = []
    for kind in sorted(faults):
        one, several = _FAULTS.get(kind, (kind.replace("_", " "),) * 2)
        n = len(faults[kind])
        why.append(f"{n} {one if n == 1 else several}{_at(faults[kind])}")
    out = {"pass": not faults, "hard_faults": {k: len(v) for k, v in sorted(faults.items())},
           "rule": "no step the profile forbids at this difficulty", "why": why}

    if getattr(model, "kind", "feet") != "feet" or "crossover" not in rules.bible.entries:
        return out                              # hands on keys: nothing crosses
    rule = view.rule("crossover", rules.profile, slot)
    finest = view.limit("crossover", "max_snap", rules.profile, slot)
    crossed = patterns.detect("crossover", patterns.PatternContext(chart, found, view, None,
                                                                   rules.profile)) if rows else []
    fast: dict = {}
    if CROSSOVER_SPEED and rule != "deny" and finest is not None:
        for inst in crossed:
            snap = inst.info.get("snap")
            if view.verdict("crossover", rules.profile, slot, snap=snap) == "deny":
                when = rows[inst.rows[0]].time_s if inst.rows else 0.0
                fast.setdefault(snap, []).append(float(when))
    out["crossovers"] = {"rule": rule, "finest": finest if CROSSOVER_SPEED else None,
                         "count": len(crossed),
                         "too_fast": {_number(s): len(t) for s, t in sorted(fast.items())}}
    if rule != "deny" and finest is not None and CROSSOVER_SPEED:
        out["rule"] += f"; crossovers no faster than {_nth(finest)} notes"
    for snap in sorted(fast):
        n = len(fast[snap])
        out["why"].append(f"{n} crossover{'' if n == 1 else 's'} at {_nth(snap)}-note speed: "
                          f"nothing faster than {_nth(finest)} notes here{_at(fast[snap])}")
    out["pass"] = out["pass"] and not fast
    return out


def judge(rules: Rules, chart, slot: str) -> dict:
    """{'hold_share': {...}, 'flow_ceiling': {...}} for one chart (a polisher.model.Chart) at
    `slot`. Each has `pass`, `rule` (the limit in words), `why` (one line per reason it failed,
    [] when it passed) and the numbers behind them."""
    slot = str(slot).lower()
    return {"hold_share": _holds(rules, chart, slot), "flow_ceiling": _flow(rules, chart, slot)}


def lay(metrics: dict, verdict: dict, rules: Rules, polisher: str | None = None) -> dict:
    """A copy of a chart's `metrics` with the two gates as `verdict` has them, and a `gate_rules`
    block that says which rulebook judged them, the numbers, and what the generator's own gate
    said (`generator`)."""
    out = dict(metrics)
    gates = dict(out.get("gates") or {})
    earlier = (out.get("gate_rules") or {}).get("generator")
    block = {"rulebook": RULEBOOK, "bible": rules.version, "polisher": polisher,
             "profile": rules.profile,
             "generator": dict(earlier) if isinstance(earlier, dict)
             else {g: gates[g] for g in GATES if g in gates}}
    for g in GATES:
        block[g] = verdict[g]
        gates[g] = bool(verdict[g]["pass"])
    out["gates"], out["gate_rules"] = gates, block
    return out
