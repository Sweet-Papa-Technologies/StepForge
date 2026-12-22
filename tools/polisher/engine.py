"""engine.py — the revision loop (design: Revision loop and scoring; FR-30..FR-39).

Greedy hill climbing with gates: in each round the enabled passes run in order; each pass takes
its unmet cues strongest first and proposes edits; the arrow selector chooses panels; gates can
veto; an edit is kept only when the score rises. At the end of a pass the whole-chart score is
recomputed, and a pass that looked good locally but hurt the whole is rolled back, lowest-value
edit first. A round ends with `P18_difficulty` and `P19_final_flow`. The loop stops when a round
accepts no edits or `max_rounds` is reached, so it always terminates, and every change is in the
edit log.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from . import gates as G
from .chartmap import ChartMap, SongIndex, chart_start, estimate_meter, signature_similarity
from .config import PASS_IDS, BibleView, ambiguity_for, by_slot, rng_for
from .cues import CHART_DERIVED, CueBuilder, is_expressed, problem_weight, unavailable
from .footmodel import analyze, make_model
from .model import LONG_TYPES, STEP_TYPES, TPB, TPM, Chart, snap_of
from .score import ANALYSIS_CUES, Scorer
from .selector import Proposal, Selector

SWEEP = ("P18_difficulty", "P19_final_flow")
_FLOW_RULES = (("crossover", "crossover"), ("spin", "spin"), ("footswitch", "footswitch"),
               ("sideswitch", "sideswitch"))


class Cancelled(Exception):
    """The caller asked the run to stop."""


@dataclass
class Evaluation:
    prop: Proposal
    cue: dict | None
    sol: object = None
    ops: list = field(default_factory=list)
    gates: dict = field(default_factory=dict)
    delta: float = 0.0
    terms: dict = field(default_factory=dict)
    reason: str | None = None                  # None when nothing vetoed it
    gate: str | None = None                    # the gate (or 'hard', 'score', 'selector') that stopped it
    chart_faults: tuple | None = None          # (hard faults in the whole chart now, with this edit), when read


def model_for(cfg: dict, bible, slot: str):
    """The footing search for this run: the profile's costs, with every flow pattern the Bible
    denies at this difficulty priced out and treated as a hard fault."""
    footing = copy.deepcopy(cfg["footing"])
    if footing.get("model") == "hands":
        return make_model(footing)
    profile = cfg["profile"]
    deny = float(cfg.get("difficulty", {}).get("deny_cost", 40.0))
    costs = footing["costs"]
    hard = set(footing.get("hard_faults", ()))
    for bid, key in _FLOW_RULES:
        if bid not in bible.entries:
            continue
        rule = bible.rule(bid, profile, slot)
        if rule in ("deny", "marked_only"):
            costs[key] = costs[key] + deny
            hard.add(key)
        if rule == "deny" and key + "_marked" in costs:
            costs[key + "_marked"] = costs[key + "_marked"] + deny
            hard.add(key + "_marked")
    if "spin" in hard:
        hard.add("facing_away")
    if "doublestep" in bible.entries and bible.rule("doublestep", profile, slot) == "deny":
        costs["doublestep_marked"] = costs["doublestep_marked"] + deny
        hard.add("doublestep_marked")
    footing["brackets"] = bool(footing.get("brackets")) and "bracket" in bible.entries \
        and bible.rule("bracket", profile, slot) != "deny"
    footing["hard_faults"] = sorted(hard)
    return make_model(footing)


class Run:
    """One chart being polished."""

    def __init__(self, chart: Chart, songmap: dict, cfg: dict, bible, passes: dict, song_hash: str = "",
                 log=None, progress=None, cancel=None):
        self.cfg = cfg
        self.profile = cfg["profile"]
        self.base = chart.copy()
        self.chart = chart.copy()
        self.slot = chart.slot if chart.slot != "edit" else "challenge"
        self.bible = (bible if isinstance(bible, BibleView) else BibleView(bible, cfg)).for_slot(self.slot)
        bible = self.bible
        self.pass_objs = passes
        self.songmap = songmap
        self.log = log or (lambda line: None)
        self.progress = progress or (lambda step, fraction: None)
        self.cancel = cancel or (lambda: False)
        self.rng = rng_for(cfg, song_hash, chart.slot)
        self.seed_key = f"{cfg.get('seed', 1)}|{song_hash}|{chart.slot}"
        self.song = SongIndex(songmap, chart.grid, chart.n_ticks, bible.tolerance("onset_align"))
        self.model = model_for(cfg, bible, self.slot)
        d = cfg.get("difficulty", {})
        snap = bible.limit("step", "max_snap", self.profile, self.slot, None) if "step" in bible.entries else None
        self.max_snap = int(snap or by_slot(d.get("max_snap"), self.slot, 192))
        shapes = by_slot(d.get("jump_shapes"), self.slot, None) if self.model.kind == "feet" else None
        self.jump_shapes = None if not shapes else frozenset(
            tuple(sorted("LDUR".index(ch) for ch in s.replace("+", ""))) for s in shapes)
        self.scorer = Scorer(cfg, bible, self.base, pad=self.model.kind == "feet")
        self.loop = cfg["loop"]
        self.min_gain = float(self.loop.get("min_gain", 1e-4))
        self.amb = ambiguity_for(cfg, self.slot)       # the guess-the-foot rule as this difficulty reads it
        self.analysis = analyze(self.chart, self.model, self.amb)
        self.cm = ChartMap(self.chart, self.song, self.analysis)
        self.n_jump_rows = sum(1 for r in self.cm.rows if len(r.cols) >= 2)
        self.n_long_notes = sum(1 for n in self.chart.notes if n.type in LONG_TYPES)
        self.base_analysis = self.analysis
        self.intro_anchor = chart_start(self.cm.rows, bible.tolerance("intro_island") or {})   # where the base chart begins
        self.base_counts = self.analysis.counts()
        self.base_faults = len(self.analysis.faults)
        self.base_steps = self.cm.n_steps
        self.base_first_tick = self.cm.rows[0].tick if self.cm.rows else 0    # where the base chart's notes start
        self.base_last_tick = self.cm.rows[-1].tick if self.cm.rows else 0    # ... and where they end
        # how alike the base chart steps each pair of repeated sections, and which sections hold a hard fault
        self.base_similarity = {(a, b): signature_similarity(self.cm.section_signature(a), self.cm.section_signature(b))
                                for a, b in self.cm.repeat_pairs()}
        self.base_fault_sections = {self.song.section_index(e.tick) for e in self.analysis.faults}
        self.base_ids = {n.id for n in self.base.notes}
        self.base_fine = {s: sum(1 for r in self.cm.rows if snap_of(r.tick) >= s) for s in (8, 12, 16, 24, 32)}
        self.meter_now = estimate_meter(self.chart)
        self.selector = Selector(self.chart, self.analysis, self.model, cfg, self.seed_key)
        self.builder = CueBuilder(self.song, bible, cfg, self.slot)
        self.unavailable = unavailable(cfg, songmap)
        # budgets and bands
        n_sec = len(self.song.sections)
        base_sec = [sum(len(self.cm.rows[ri].cols) for ri in self.cm.sec_rows[i]) for i in range(n_sec)]
        share = cfg["limits"].get("edit_budget", 0.4)
        share = share.get(self.slot, 0.4) if isinstance(share, dict) else share
        floor = int(cfg["limits"].get("edit_budget_min_notes", 3))
        self.edit_allow = [max(floor, int(share * n)) for n in base_sec]
        self.sec_changed = [0] * n_sec
        self.changed_ids: set = set()
        self.density_band = self._density_bands()
        self.pattern_base: dict | None = None
        self.pattern_added: dict = {}
        self.overruns = self._count_overruns()         # the base chart's own, so every score counts them
        # the cue sheet, checked against the base chart before any pass runs (FR-30)
        cues = self.builder.song_cues(self.cm) + self.builder.chart_cues(self.cm)
        self.cues = self.builder.finish(cues, self.cm)
        self.edits: list = []
        self.kept: list = []                       # accepted Evaluations, in order
        self.round = 0
        self.round_windows: list = []
        self.stop_reason = ""
        self.stats: dict = {}
        self.rescore()
        self.base_terms = dict(self.terms)
        self.base_score = self.score
        self._state0 = self._snapshot()

    # ---- state ------------------------------------------------------------------------------ #
    def _density_bands(self) -> list:
        """Rows a section may hold: between its base count and what its energy calls for, with slack."""
        g = self.cfg["gates"]["density"]
        slack = float(g.get("band_slack", 0.15))
        loose = float(g.get("no_energy_slack", 0.25))
        cm, song = self.cm, self.song
        counts = [len(cm.sec_rows[i]) for i in range(len(song.sections))]
        per_beat = sorted(cm.section_density(i) for i in range(len(song.sections)) if counts[i])
        out = []
        for i, sec in enumerate(song.sections):
            n = counts[i]
            if not song.sections_from_detector or len(per_beat) < 3:
                out.append((n * (1 - loose) - 2, n * (1 + loose) + 2))
                continue
            lo_d, hi_d = per_beat[int(0.15 * (len(per_beat) - 1))], per_beat[int(0.9 * (len(per_beat) - 1))]
            target = (lo_d + (hi_d - lo_d) * float(sec.get("energy", 0.5) or 0.0)) * cm.section_beats(i)
            out.append((min(n, target) * (1 - slack) - 2, max(n, target) * (1 + slack) + 2))
        return out

    def refresh(self) -> None:
        self.analysis = analyze(self.chart, self.model, self.amb)
        self.cm = ChartMap(self.chart, self.song, self.analysis)
        # counted now, on the committed chart: a candidate edits the same note objects in place
        self.n_jump_rows = sum(1 for r in self.cm.rows if len(r.cols) >= 2)
        self.n_long_notes = sum(1 for n in self.chart.notes if n.type in LONG_TYPES)
        self.selector.rebind(self.chart, self.analysis)
        self.meter_now = estimate_meter(self.chart)

    def rescore(self) -> None:
        """Every term again, from the chart as it stands and the song's fixed cue sheet."""
        self.problems = sum(problem_weight(c) for c in self.builder.problems(self.cm))
        self.terms = self.scorer.terms(self.chart, self.cm, self.analysis, self.cues, self.overruns, self.problems)
        self.raw_variety = self.cm.variety(self.scorer.variety_n)
        self.score = self.scorer.total(self.terms)

    def cues_near(self, window: tuple) -> list:
        a, b = window[0] - TPM, window[1] + TPM
        return [c for c in self.cues if c["status"] != "skipped" and c["start_tick"] <= b and c["end_tick"] >= a]

    def section_index(self, tick: int) -> int:
        return self.song.section_index(tick)

    def rule(self, bible_id: str) -> str:
        """allow, deny or marked_only for a Bible pattern at this profile and difficulty."""
        if bible_id not in self.bible.entries:
            return "allow"
        return self.bible.rule(bible_id, self.profile, self.slot)

    def edit_budget_over(self, changed_ids, added_ticks):
        """The id of a section whose edit budget this edit would break, or None."""
        extra: dict = {}
        base_by_id = self._base_by_id()
        for nid in changed_ids:
            if nid in self.base_ids and nid not in self.changed_ids:
                si = self.section_index(base_by_id[nid].tick)
                extra[si] = extra.get(si, 0) + 1
        for t in added_ticks:
            si = self.section_index(t)
            extra[si] = extra.get(si, 0) + 1
        for si in sorted(extra):
            if self.sec_changed[si] + extra[si] > self.edit_allow[si]:
                return self.song.sections[si]["id"]
        return None

    def _base_by_id(self) -> dict:
        if not hasattr(self, "_bbi"):
            self._bbi = {n.id: n for n in self.base.notes}
        return self._bbi

    def pattern_count(self, bible_id: str, section: int | None = None) -> int:
        """Instances of a Bible pattern: those the base chart had plus those accepted edits wrote."""
        if self.pattern_base is None:
            self.pattern_base = {}
            try:
                from . import patterns
                ctx = patterns.PatternContext(self.base, self.base_analysis, self.bible, self.songmap, self.profile)
                budgeted = [b for b in self.bible.ids if any(
                    v is not None for k, v in (self.bible.budget(b, self.profile) or {}).items()
                    if k in ("per_section", "per_100_notes"))]
                for bid, found in patterns.detect_all(ctx, budgeted).items():
                    for inst in found:
                        si = self.section_index(inst.start_tick)
                        self.pattern_base[(bid, si)] = self.pattern_base.get((bid, si), 0) + 1
                        self.pattern_base[(bid, None)] = self.pattern_base.get((bid, None), 0) + 1
            except Exception as e:                                  # counting is an aid, not a requirement
                self.log(f"pattern counts unavailable: {type(e).__name__}: {e}")
        key = (bible_id, section)
        return self.pattern_base.get(key, 0) + self.pattern_added.get(key, 0)

    # ---- one candidate ---------------------------------------------------------------------- #
    def evaluate(self, prop: Proposal, cue: dict | None = None, need_analysis: bool = False) -> Evaluation:
        ev = Evaluation(prop, cue)
        gates = self.cfg["gates"]
        sec = self.section_index(cue["start_tick"]) if cue else 0
        own_margin = self.cfg["passes"].get(prop.pass_id, {}).get("window_margin_notes")
        if own_margin is not None and prop.margin_notes is None:
            prop.margin_notes = int(own_margin)
        sol = self.selector.solve(prop, variety_key=sec)
        if sol is None:
            ev.reason, ev.gate = "no legal panels", "selector"
            return ev
        if not sol.ops:
            ev.reason, ev.gate = "nothing to change", "selector"
            return ev
        ev.sol, ev.ops = sol, sol.ops
        ctx = {"cue": cue}
        reason = G.hard_pre(self, prop, sol)
        if reason and (gates["flow"]["state"] != "off" or not self.cfg.get("unsafe")):
            ev.reason, ev.gate = reason, "hard"        # a hard constraint, not a gate: no switch turns it off
            return ev
        for name in G.PRE:
            if not self._gate(name, prop, sol, ctx, ev):
                return ev
        # the chart as it would be
        cues = self.cues_near(sol.window)
        before = self.scorer.local_before(self, sol.window, cues)
        ops = copy.deepcopy(sol.ops)
        undo = self.chart.apply(ops, origin=prop.pass_id, cue_id=prop.cue_id)
        ev.ops = ops                                           # add operations now carry their note ids
        try:
            analysis2 = None
            if need_analysis or any(c["type"] in ANALYSIS_CUES for c in cues):
                analysis2 = analyze(self.chart, self.model, self.amb, assign=False)
                ev.chart_faults = (len(self.analysis.faults), len(analysis2.faults))
            cm2 = ChartMap(self.chart, self.song, analysis2)
            by_id = {n.id: n for n in self.chart.notes}
            touched, added, changed = set(), [], set()
            for op in ops:
                if op["op"] == "remove":
                    changed.add(op["note_id"])
                    continue
                note = by_id[op["note_id"]]
                touched.add(note.tick)
                if op["op"] == "add":
                    if note.type in STEP_TYPES:
                        added.append(note.tick)
                else:
                    changed.add(note.id)
            row_ticks = cm2.row_ticks
            rows2 = cm2.rows
            pos = {t: i for i, t in enumerate(row_ticks)}
            ctx.update(chart=self.chart, cm=cm2, touched_ticks=touched, added_ticks=added, changed_ids=changed,
                       section=sec, row_at=lambda t: rows2[pos[t]] if t in pos else None,
                       sections=sorted({self.section_index(sol.window[0]), self.section_index(sol.window[1])}))
            reason = G.hard_post(self, prop, sol, ctx)
            if reason:
                ev.reason, ev.gate = reason, "hard"
                return ev
            for name in G.POST:
                if not self._gate(name, prop, sol, ctx, ev):
                    return ev
            amb = ctx.get("amb_delta")
            if amb is None:
                amb = G.ambiguity_delta(self, sol)
            ev.delta, ev.terms = self.scorer.local_delta(self, before, cm2, sol, cues, amb, analysis2)
        finally:
            self.chart.apply(undo)
        return ev

    def _gate(self, name: str, prop, sol, ctx, ev: Evaluation) -> bool:
        state = self.cfg["gates"][name]["state"]
        if state == "off":
            ev.gates[name] = "off"
            return True
        reason = G.GATES[name](self, prop, sol, ctx)
        if reason is None:
            ev.gates[name] = "pass"
            return True
        if state == "bypass":
            ev.gates[name] = "would veto: " + reason
            return True
        ev.gates[name] = "veto"
        ev.reason, ev.gate = f"{name}: {reason}", name
        return False

    def commit(self, ev: Evaluation) -> None:
        """Apply an accepted edit for real and bring every tracker up to date."""
        prop, sol = ev.prop, ev.sol
        ev.undo = self.chart.apply(copy.deepcopy(ev.ops), origin=prop.pass_id, cue_id=prop.cue_id)
        self.refresh()
        self._track(ev)
        cue = ev.cue
        weight = cue["strength"] * cue["confidence"] if cue else 0.0
        self.round_windows.append((sol.window[0], sol.window[1], weight, cue["id"] if cue else None))
        self.kept.append(ev)
        # the terms move by what the candidate measured; the checkpoint recomputes them exactly
        for k, v in ev.terms.items():
            self.terms[k] = self.terms.get(k, 0.0) + v
        self.terms["_cov_got"] = self.terms["coverage"] * self.terms["_cov_total"]
        self.raw_variety = self.cm.variety(self.scorer.variety_n)
        self.score += ev.delta

    def _track(self, ev: Evaluation, sign: int = 1) -> None:
        base_by_id = self._base_by_id()
        sec = self.section_index(ev.cue["start_tick"]) if ev.cue else self.section_index(ev.sol.window[0])
        for op in ev.ops if not G.unrationed(ev.prop) else ():
            nid = op.get("note_id")
            if op["op"] == "add":
                if op.get("type", "tap") in STEP_TYPES:
                    self.sec_changed[self.section_index(op["tick"])] += sign
            elif nid in self.base_ids:
                if sign > 0 and nid not in self.changed_ids:
                    self.changed_ids.add(nid)
                    self.sec_changed[self.section_index(base_by_id[nid].tick)] += 1
        for key in ((ev.prop.bible_id, sec), (ev.prop.bible_id, None)):
            self.pattern_added[key] = self.pattern_added.get(key, 0) + sign
        if sign > 0 and ev.sol is not None:
            cols = [tuple(c for c, _ in feet) for d, feet in zip(ev.sol.drows, ev.sol.path.feet) if d.ref]
            self.selector.remember(sec, cols)

    # ---- logging ---------------------------------------------------------------------------- #
    def record(self, ev: Evaluation, accepted: bool, note: str = "") -> dict:
        entry = {
            "id": f"E{len(self.edits):04d}", "cue_id": ev.prop.cue_id, "pass": ev.prop.pass_id,
            "bible_id": ev.prop.bible_id, "round": self.round,
            "window": list(ev.sol.window) if ev.sol else None,
            "ops": [{k: v for k, v in op.items() if k not in ("origin", "cue_id")} for op in ev.ops],
            "score_before": round(self.score, 4), "score_after": round(self.score + ev.delta, 4),
            "accepted": accepted, "gates": dict(ev.gates),
            "reject_reason": None if accepted else (ev.reason or note or "score did not rise"),
            "terms": {k: round(v, 5) for k, v in ev.terms.items() if abs(v) > 1e-9},
            "note": ev.prop.note or None,
        }
        self.edits.append(entry)
        ev.entry = entry
        self.log(f"edit {entry['id']} round={self.round} pass={entry['pass']} cue={entry['cue_id']} "
                 f"accepted={accepted} delta={ev.delta:+.4f} gates={ev.gates} reason={entry['reject_reason']}")
        return entry

    # ---- the loop --------------------------------------------------------------------------- #
    def run(self) -> "Run":
        passes = self.cfg["passes"]
        max_rounds = int(self.loop.get("max_rounds", 3))
        order = [p for p in PASS_IDS if p not in SWEEP and passes[p]["state"] != "off" and p in self.pass_objs]
        for rnd in range(1, max_rounds + 1):
            self.round = rnd
            self.round_windows = []
            accepted = 0
            for k, pid in enumerate(order):
                self.progress(f"round {rnd}: {pid}", (rnd - 1 + k / max(1, len(order))) / max_rounds)
                accepted += self._run_pass(pid, passes[pid]["state"])
            for pid in SWEEP:
                if pid in self.pass_objs and passes[pid]["state"] != "off":
                    accepted += self._run_sweep(pid, passes[pid]["state"])
            self._refresh_cues()
            self.stats.setdefault("rounds", []).append({"round": rnd, "accepted": accepted,
                                                        "score": round(self.score, 4)})
            if accepted == 0:
                self.stop_reason = "a round accepted no edits"
                break
        else:
            self.stop_reason = "max_rounds reached"
        if max_rounds < 1:
            self.stop_reason = "max_rounds is 0"
        self.final_validation()
        self.log(f"loop finished after {self.round} round(s): {self.stop_reason}")
        return self

    def _open_cues(self, pid: str) -> list:
        cues = [c for c in self.cues if c["pass"] == pid and c["status"] in ("unmet", "rejected")
                and not c.get("closed")]
        cues.sort(key=lambda c: (-c["strength"] * c["confidence"], c["start_tick"], c["id"]))
        return cues

    def _run_pass(self, pid: str, state: str) -> int:
        pobj = self.pass_objs[pid]
        cues = self._open_cues(pid)
        st = self.stats.setdefault("passes", {}).setdefault(
            pid, {"cues": 0, "proposed": 0, "accepted": 0, "rejected": 0, "reverted": 0, "reasons": {}})
        if not cues:
            return 0
        if self.round == 1:
            st["cues"] += len(cues)
        max_cand = int(self.cfg["passes"][pid].get("max_candidates", self.loop.get("max_candidates", 3)))
        close_after = int(self.loop.get("close_after_rejects", 2))
        chk_chart, chk_state, s0 = self.chart.copy(), self._snapshot(), self.score
        n_kept0 = len(self.kept)
        for cue in cues:
            if self.cancel():
                raise Cancelled()
            if cue["status"] not in ("unmet", "rejected"):
                continue
            if is_expressed(cue, self.cm, self.bible):
                cue["status"], cue["reason"] = "expressed", None          # an earlier edit took care of it
                continue
            props = pobj.propose(self, cue)[:max_cand]
            if not props:
                cue["reason"] = cue.get("reason") or "nothing the pass could write here"
                continue
            evs = [self.evaluate(p, cue, need_analysis=pobj.needs_analysis) for p in props]
            st["proposed"] += len(evs)
            good = [e for e in evs if e.reason is None and pobj.accepts(self, e)]
            best = max(good, key=lambda e: e.delta) if good else None
            for e in evs:
                if e is best:
                    continue
                if e.reason is None:
                    e.gate = "score"
                self.record(e, False, "a better candidate was kept" if best is not None else "")
                st["rejected"] += 1
                why = e.gate or "score"
                st["reasons"][why] = st["reasons"].get(why, 0) + 1
            if best is not None and state == "on":
                self.record(best, True)
                self.commit(best)
                cue["status"], cue["reason"] = "applied", None
                st["accepted"] += 1
            elif best is not None:
                self.record(best, False, "pass in bypass: this edit would be made")
                best.entry["would_apply"] = True
                cue["reason"] = "pass in bypass"
            else:
                top = max(evs, key=lambda e: (e.gate == "score", e.delta))
                gate = top.gate or "score"
                cue["status"] = "rejected"
                cue["reason"] = top.reason or "score did not rise"
                cue["rejects"][gate] = cue["rejects"].get(gate, 0) + 1
                if cue["rejects"][gate] >= close_after:
                    cue["closed"] = True
        # checkpoint: the whole-chart score decides whether the pass stays
        mine = self.kept[n_kept0:]
        if mine:
            self.rescore()
            dropped = 0
            while self.score < s0 - 1e-9:
                # an edit made by rule (a false start, an outro stumble, a hard fault repaired) is
                # not traded against the score here either
                free = [e for e in mine if not e.prop.data.get("rule")]
                if not free:
                    break
                worst = min(free, key=lambda e: e.delta)
                mine.remove(worst)
                worst.entry.update(accepted=False, reverted=True,
                                   reject_reason="rolled back at the pass checkpoint: the whole-chart score fell")
                if worst.cue:
                    worst.cue["status"], worst.cue["reason"] = "rejected", "rolled back at the pass checkpoint"
                self._rebuild(chk_chart, chk_state, n_kept0, mine)
                dropped += 1
            st["accepted"] -= dropped
            st["reverted"] += dropped
        return len(mine)

    def _run_sweep(self, pid: str, state: str) -> int:
        """Whole-chart passes take no cues: they look over the chart and propose what it needs."""
        pobj = self.pass_objs[pid]
        st = self.stats.setdefault("passes", {}).setdefault(
            pid, {"cues": 0, "proposed": 0, "accepted": 0, "rejected": 0, "reverted": 0, "reasons": {}})
        n = 0
        for k in range(int(self.cfg["passes"][pid].get("max_sweeps", 3))):
            props = pobj.sweep(self, k)
            if not props:
                break
            took = 0
            for prop in props:
                if self.cancel():
                    raise Cancelled()
                ev = self.evaluate(prop, None, need_analysis=pobj.needs_analysis)
                st["proposed"] += 1
                if ev.reason is None and pobj.accepts(self, ev) and state == "on":
                    self.record(ev, True)
                    self.commit(ev)
                    st["accepted"] += 1
                    took += 1
                else:
                    if ev.reason is None:
                        ev.gate = "bypass" if state == "bypass" and pobj.accepts(self, ev) else "score"
                    self.record(ev, False, "pass in bypass: this edit would be made" if ev.gate == "bypass" else "")
                    st["rejected"] += 1
                    st["reasons"][ev.gate or "score"] = st["reasons"].get(ev.gate or "score", 0) + 1
            n += took
            if not took:
                break
        if n:
            self.rescore()
        return n

    def _snapshot(self) -> dict:
        return {"sec_changed": list(self.sec_changed), "changed_ids": set(self.changed_ids),
                "pattern_added": dict(self.pattern_added), "round_windows": list(self.round_windows),
                "recent": {k: list(v) for k, v in self.selector.recent.items()}}

    def _rebuild(self, chk_chart: Chart, chk_state: dict, n_kept0: int, keep: list) -> None:
        """Back to the pass checkpoint, then the surviving edits again in their original order."""
        self.chart = chk_chart.copy()
        self.sec_changed = list(chk_state["sec_changed"])
        self.changed_ids = set(chk_state["changed_ids"])
        self.pattern_added = dict(chk_state["pattern_added"])
        self.round_windows = list(chk_state["round_windows"])
        self.selector.recent = {k: list(v) for k, v in chk_state["recent"].items()}
        del self.kept[n_kept0:]
        self.refresh()
        for ev in list(keep):
            try:
                self.chart.apply(copy.deepcopy(ev.ops), origin=ev.prop.pass_id, cue_id=ev.prop.cue_id)
            except KeyError:
                keep.remove(ev)
                ev.entry.update(accepted=False, reverted=True, reject_reason="could not be replayed after a rollback")
                continue
            self.kept.append(ev)
            self._track(ev)
            cue = ev.cue
            self.round_windows.append((ev.sol.window[0], ev.sol.window[1],
                                       cue["strength"] * cue["confidence"] if cue else 0.0,
                                       cue["id"] if cue else None))
        self.refresh()
        self.rescore()

    def _refresh_cues(self) -> None:
        """End of a round: song-derived cues get their status re-tested, chart-derived cues are
        rebuilt from the chart as it is now (design: Cue building / Refresh)."""
        self.refresh()
        kept = [c for c in self.cues if c["type"] not in CHART_DERIVED]
        for c in kept:
            if c["status"] == "skipped":
                continue
            now = is_expressed(c, self.cm, self.bible)
            if now and c["status"] in ("unmet", "rejected"):
                c["status"], c["reason"] = "expressed", None
            elif not now and c["status"] in ("applied", "expressed"):
                c["status"], c["reason"] = "unmet", "a later edit undid it"
        old = {(c["type"], c["start_tick"]): c for c in self.cues if c["type"] in CHART_DERIVED}
        fresh = self.builder.finish(self.builder.chart_cues(self.cm), self.cm)
        for c in fresh:
            prev = old.get((c["type"], c["start_tick"]))
            if prev is not None:                               # the same problem is still there
                c["id"], c["rejects"], c["closed"] = prev["id"], prev["rejects"], prev.get("closed", False)
                if prev["status"] in ("rejected", "unmet") and c["status"] == "unmet":
                    c["status"], c["reason"] = prev["status"], prev["reason"]     # and why it is still open
        gone = [c for k, c in old.items() if k not in {(f["type"], f["start_tick"]) for f in fresh}]
        for c in gone:
            c["status"], c["reason"] = "applied" if c["status"] in ("applied", "unmet", "rejected") else c["status"], None
            c["resolved"] = True
        self.cues = kept + fresh + gone
        self.cues.sort(key=lambda c: (-c["strength"] * c["confidence"], c["start_tick"], c["type"], c["id"]))
        self.overruns = self._count_overruns()
        self.rescore()

    def _count_overruns(self) -> int:
        """Pattern instances past their Bible budget (per 100 notes), over the whole chart."""
        try:
            from . import patterns
        except Exception:
            return 0
        over = 0
        try:
            ctx = patterns.PatternContext(self.chart, self.analysis, self.bible, self.songmap, self.profile)
            budgeted = {b: by_slot((self.bible.budget(b, self.profile) or {}).get("per_100_notes"), self.slot)
                        for b in self.bible.ids}
            budgeted = {b: float(v) for b, v in budgeted.items() if v is not None}
            n = max(1, self.cm.n_steps)
            for bid, found in patterns.detect_all(ctx, sorted(budgeted)).items():
                allowed = budgeted[bid] * n / 100.0
                over += max(0, int(len(found) - allowed))
        except Exception as e:
            self.log(f"budget count unavailable: {type(e).__name__}: {e}")
        return over

    # ---- the end ---------------------------------------------------------------------------- #
    def final_validation(self) -> None:
        """Hard constraints, whatever the config (FR-38): no collision, no more hard faults than the
        base chart had (`_surplus_faults` says how that is counted). The edits whose windows hold a
        new fault go back to the base chart, a few at a time, looking further from the fault when
        none is near it (an edit bars away can change which foot arrives); if the chart is still
        worse than the base after that, the base chart is returned."""
        self.refresh()
        problems = self.hard_problems()
        self.stats["hard_check"] = {"problems_found": list(problems), "fell_back_to_base": False,
                                    "edits_reverted": 0}
        if not problems:
            return
        reach = 2 * TPB
        for _ in range(int(self.loop.get("hard_revert_tries", 12))):
            ticks = self._new_fault_ticks()
            drop = [ev for ev in self.kept if ev.sol is not None
                    and any(ev.sol.window[0] - reach <= t <= ev.sol.window[1] + reach for t in ticks)]
            if not drop:
                if reach >= 16 * TPM:
                    break
                reach *= 4
                continue
            for ev in drop:
                ev.entry.update(accepted=False, reverted=True,
                                reject_reason="taken back by the final hard-constraint check: "
                                              + "; ".join(problems))
                if ev.cue:
                    ev.cue["status"], ev.cue["reason"] = "rejected", "taken back by the final hard-constraint check"
            self.stats["hard_check"]["edits_reverted"] += len(drop)
            keep = [ev for ev in self.kept if ev not in drop]
            self._rebuild(self.base, self._state0, 0, keep)
            self.log(f"hard-constraint check: {'; '.join(problems)}; took back {len(drop)} edit(s) near "
                     f"tick(s) {sorted(ticks)[:6]}")
            problems = self.hard_problems()
            if not problems:
                return
        self.log("hard-constraint check failed: " + "; ".join(problems) + "; returning the base chart")
        for ev in self.kept:
            ev.entry.update(accepted=False, reverted=True,
                            reject_reason="hard-constraint check failed at the end of the run")
        self.kept = []
        self.chart = self.base.copy()
        self.refresh()
        self.rescore()
        self.stats["hard_check"]["fell_back_to_base"] = True

    def _surplus_faults(self) -> dict:
        """kind -> (how many too many, the ticks to look at), for every kind of hard fault the chart
        has more of than the base chart had.

        One case is excused. The foot model reads an awkward spot in the cheapest way it can, and
        two readings of the same notes can cost nearly the same (a spin, or a doublestep one row
        earlier); an edit bars away, by changing which foot arrives, can tip the reading from one
        to the other. So a fault of a kind that grew is not counted when a base fault of another
        kind within a measure of it is gone and that kind shrank: the spot had a hard fault and
        still has one. Each vanished fault excuses one new one, so the chart never ends with more
        hard faults than it started with."""
        base, now = self.base_analysis.faults, self.analysis.faults
        base_n: dict = {}
        for e in base:
            base_n[e.kind] = base_n.get(e.kind, 0) + 1
        now_n: dict = {}
        for e in now:
            now_n[e.kind] = now_n.get(e.kind, 0) + 1
        over = {k: n - base_n.get(k, 0) for k, n in now_n.items() if n > base_n.get(k, 0)}
        if not over:
            return {}
        base_at = {(e.kind, e.tick) for e in base}
        now_at = {(e.kind, e.tick) for e in now}
        fresh = {k: sorted(e.tick for e in now if e.kind == k and (k, e.tick) not in base_at) for k in over}
        room = {k: n - now_n.get(k, 0) for k, n in base_n.items() if n > now_n.get(k, 0)}     # kinds that shrank
        gone = [(e.tick, e.kind) for e in base if e.kind in room and (e.kind, e.tick) not in now_at]
        pairs = sorted((abs(t - g), k, t, gi) for k, ts in fresh.items() for t in ts
                       for gi, (g, gk) in enumerate(gone) if gk != k and abs(t - g) <= TPM)
        used_gone, excused = set(), set()
        for _, k, t, gi in pairs:
            gk = gone[gi][1]
            if (k, t) in excused or gi in used_gone or room[gk] <= 0 or over[k] <= 0:
                continue
            used_gone.add(gi)
            excused.add((k, t))
            room[gk] -= 1
            over[k] -= 1
        out = {}
        for k, n in over.items():
            if n > 0:
                ticks = [t for t in fresh[k] if (k, t) not in excused]
                # the fault moved rather than appeared: take them all
                out[k] = (n, ticks or [e.tick for e in now if e.kind == k])
        return out

    def _new_fault_ticks(self) -> set:
        """Where the chart now breaks a hard constraint the base chart did not break there."""
        ticks = {t for _, ts in self._surplus_faults().values() for t in ts}
        base_bad = {n for n, _ in self.base.collisions()}
        for nid, _ in self.chart.collisions():
            if nid not in base_bad:
                ticks.add(self.chart.by_id(nid).tick)
        return ticks

    def hard_problems(self) -> list:
        out = [f"note {nid}: {why}" for nid, why in self.chart.collisions()
               if not any(n == nid for n, _ in self.base.collisions())]
        surplus = self._surplus_faults()
        for kind in sorted(surplus):
            out.append(f"{surplus[kind][0]} new {kind}")
        return out
