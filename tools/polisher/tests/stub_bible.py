"""A small stand-in for the Bible data file, so the loop, gates and passes can be tested without
depending on the shipped rules. It answers the same questions `bible.Bible` does."""
from __future__ import annotations

_IDS = ("step", "jump", "hold", "rail", "roll", "mine", "hand", "bracket", "jack", "drill", "gallop",
        "staircase", "triple", "stream", "burst", "crossover", "spin", "footswitch", "sideswitch",
        "doublestep", "sway", "mirrored_flow", "rest", "waves", "layer", "consistency", "variation",
        "accent", "pitch", "syncopation", "swing", "simplify", "anti_doublestep", "anti_ambiguity",
        "anti_overstep")
_TRIGGERS = {
    "flow_fault": ["anti_doublestep", "anti_ambiguity"], "silence": ["rest"], "dropout": ["rest"],
    "overstep": ["layer", "anti_overstep"], "energy_level": ["waves"], "build": ["waves"], "drop": ["rest"],
    "section_repeat": ["consistency"], "sustain": ["hold", "rail"], "fade_out": ["hold"], "drum_roll": ["roll"],
    "crash": ["jump", "bracket"], "accent": ["jump"], "phrase_end": ["jump"], "repeat_hit": ["jack"],
    "ostinato": ["drill"], "pickup": ["gallop"], "swing": ["swing"], "syncopation": ["syncopation"],
    "fill": ["staircase", "triple"], "drive": ["stream"], "motif": ["consistency", "variation"],
    "contour": ["pitch"], "phrase": ["sway"], "call_response": ["mirrored_flow"], "section_start": ["sway"],
    "tech_spot": ["footswitch", "sideswitch"], "cutoff": ["mine"], "staccato": ["mine"],
    "blandness": ["variation"], "budget_overrun": ["variation"], "intro_island": ["rest"],
    "outro_stumble": ["rest"], "fast_jack": ["anti_long_jack"], "stray_snap": ["simplify"],
    "jump_excess": ["anti_excess"],
}


class StubBible:
    version = "stub-1"

    def __init__(self, deny=(), marked_only=(), budgets=None, hazards=None, tolerances=None, limits=None):
        self.entries = {i: {"id": i} for i in _IDS}
        self.ids = list(_IDS)
        self._deny = {(b, s) for b, s in deny}             # (bible id, slot or '*')
        self._marked = set(marked_only)
        self._budgets = budgets or {}
        self._hazards = hazards or {"hold": ["free_foot_taps_only", "no_crossover_on_exit"]}
        self._tol = tolerances or {}
        self._limits = limits or {}

    def entry(self, bible_id):
        return self.entries[bible_id]

    def rule(self, bible_id, profile, slot):
        if (bible_id, slot) in self._deny or (bible_id, "*") in self._deny:
            return "deny"
        return "marked_only" if bible_id in self._marked else "allow"

    def limit(self, bible_id, key, profile, slot, default=None):
        return self._limits.get((bible_id, key), default)

    def budget(self, bible_id, profile):
        return dict(self._budgets.get(bible_id, {}))

    def hazards(self, bible_id):
        return list(self._hazards.get(bible_id, []))

    def tolerance(self, cue_type):
        return dict(self._tol.get(cue_type, {}))

    def trigger_table(self, profile):
        return {k: list(v) for k, v in _TRIGGERS.items()}

    def detect(self, bible_id):
        return {}                              # the stub carries no detector settings: defaults apply

    def template(self, bible_id):
        if bible_id == "staircase":
            return {"kind": "sequence", "variants": ["LDUR", "RUDL"]}
        return None
