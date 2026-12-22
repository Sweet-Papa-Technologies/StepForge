"""score.py — the score (design: Revision loop and scoring / Score).

A weighted sum; weights come from the profile. Terms that should rise:

    coverage          summed strength x confidence of the song's cues the chart expresses, as a
                      share of all the song's cues in play (a total fixed for the whole run)
    onset_alignment   share of rows that line up with an onset
    density_energy    rank correlation of per-section density with energy, mapped to 0..1
    rest_alignment    share of silence that is free of notes
    consistency       rhythm likeness between repeated sections
    variety           entropy of pattern n-grams per section, capped so it cannot be farmed
    facing_match      share of phrase starts a facing change lands on (pad profiles only)

and terms that should fall:

    chart_problems    what the chart itself gets wrong (steps on no sound, a figure repeated to
                      death, a false start), each weighed by its own size, on coverage's scale
    flow_cost         foot (or hand) model cost per row
    ambiguity         rows where the footing is a guess, per 100 rows
    budget_overrun    pattern instances past their Bible budget, per 100 rows
    difficulty_over   estimated meter above the ceiling, in ceiling widths
    distance          share of the base chart's notes that changed (small weight)

Every term is read off the chart and the song's fixed cue sheet; none depends on a list that is
rebuilt between rounds. So the score of one round compares with the score of any other, and with
the base chart's.

`Scorer.terms` computes every term over the whole chart (used at pass checkpoints, where a pass
that looked good locally but hurt the whole is rolled back). `Scorer.local_delta` prices one
candidate from the window it touched plus the terms that are cheap to recompute.
"""
from __future__ import annotations

from .chartmap import ChartMap, estimate_meter, ngram_entropy
from .cues import CHART_DERIVED, PROBLEM_TYPES, is_expressed, problem_weight
from .model import TPB, TPM

UP = ("coverage", "onset_alignment", "density_energy", "rest_alignment", "consistency", "variety",
      "facing_match")
DOWN = ("chart_problems", "flow_cost", "ambiguity", "budget_overrun", "difficulty_over", "distance")
ANALYSIS_CUES = ("phrase", "section_start", "tech_spot")       # their tests read the foot analysis


class Scorer:
    def __init__(self, cfg: dict, bible, base_chart, pad: bool = True):
        self.w = dict(cfg["weights"])
        self.bible = bible
        self.pad = pad
        self.variety_cap = float(cfg.get("limits", {}).get("variety_cap", 0.85))
        self.variety_n = int(cfg.get("limits", {}).get("variety_ngram", 3))
        self.base_keys = {n.id: n.key() for n in base_chart.notes}
        self.base_meter = estimate_meter(base_chart)
        declared = max(4, int(base_chart.meta.get("meter", 0) or 0))
        plus = float(cfg.get("limits", {}).get("meter_ceiling_plus", 1.0))
        self.meter_step = self.base_meter * plus / declared      # what one meter level is worth
        self.meter_ceiling = self.base_meter + self.meter_step

    # ---- pieces ---------------------------------------------------------------------------- #
    def distance(self, chart) -> float:
        """Share of the base notes that are gone or changed, plus added notes, over the base count."""
        if not self.base_keys:
            return 0.0
        now = {n.id: n.key() for n in chart.notes}
        changed = sum(1 for i, k in self.base_keys.items() if now.get(i) != k)
        added = sum(1 for i in now if i not in self.base_keys)
        return (changed + added) / len(self.base_keys)

    def coverage(self, cues: list, cm: ChartMap) -> tuple:
        """(share, expressed weight, total weight) over the song's cues that are in play."""
        total = got = 0.0
        for c in cues:
            if c["status"] == "skipped" or c["type"] in CHART_DERIVED:
                continue
            wgt = c["strength"] * c["confidence"] + 0.02
            total += wgt
            if is_expressed(c, cm, self.bible):
                got += wgt
        return (got / total if total else 0.0), got, total

    def facing_match(self, cues: list, cm: ChartMap) -> float:
        starts = [c["start_tick"] for c in cues if c["type"] == "phrase" and c["status"] != "skipped"]
        if not starts or cm.analysis is None:
            return 0.0
        changes = cm.facing_changes()
        hit = sum(1 for s in starts if any(abs(c - s) <= TPB for c in changes))
        return hit / len(starts)

    def meter_over(self, chart) -> float:
        est = estimate_meter(chart)
        return max(0.0, (est - self.meter_ceiling) / max(1e-6, self.meter_step))

    # ---- whole chart ----------------------------------------------------------------------- #
    def terms(self, chart, cm: ChartMap, analysis, cues: list, overruns: int = 0, problems: float = 0.0) -> dict:
        rows = max(1, cm.n_rows)
        cov, got, total = self.coverage(cues, cm)
        return {
            "coverage": cov, "_cov_got": got, "_cov_total": total,
            "chart_problems": problems / max(total, 1.0),
            "onset_alignment": cm.onset_alignment(),
            "density_energy": cm.density_energy_match(),
            "rest_alignment": cm.rest_alignment(),
            "consistency": cm.consistency(),
            "variety": min(self.variety_cap, cm.variety(self.variety_n)),
            "facing_match": self.facing_match(cues, cm) if self.pad else 0.0,
            "flow_cost": analysis.cost / rows,
            "ambiguity": 100.0 * len(analysis.ambiguous) / rows,
            "budget_overrun": 100.0 * overruns / rows,
            "difficulty_over": self.meter_over(chart),
            "distance": self.distance(chart),
        }

    def total(self, terms: dict) -> float:
        return (sum(self.w.get(k, 0.0) * terms[k] for k in UP)
                - sum(self.w.get(k, 0.0) * terms[k] for k in DOWN))

    # ---- one candidate --------------------------------------------------------------------- #
    def local_before(self, run, window: tuple, cues: list) -> dict:
        """What has to be measured before a candidate is applied: the affected cues' state and the
        affected sections' variety."""
        cm = run.cm
        secs = sorted({cm.song.section_index(window[0]), cm.song.section_index(window[1])})
        return {
            "expressed": {c["id"]: is_expressed(c, cm, self.bible) for c in cues},
            "variety": {i: ngram_entropy(cm.section_tokens(i), self.variety_n) for i in secs},
            "counted": sum(1 for i in range(len(cm.song.sections)) if len(cm.sec_rows[i]) >= 8),
            "aligned": cm.aligned_count(window[0] - TPM, window[1] + TPM),
            "secs": secs,
        }

    def local_delta(self, run, before: dict, cm2: ChartMap, sol, cues: list, amb_delta: int,
                    analysis2=None) -> tuple:
        """(score change, {term: change}) for a candidate already applied to the chart `cm2` reads."""
        t0 = run.terms
        w = self.w
        d = {}
        got = t0["_cov_got"]
        fixed = 0.0                                   # weight of the chart problems the candidate clears
        for c in cues:
            was = before["expressed"][c["id"]]
            now = is_expressed(c, cm2, self.bible)
            if was == now:
                continue
            if c["type"] in PROBLEM_TYPES:
                fixed += problem_weight(c) * (1 if now else -1)
            elif c["type"] not in CHART_DERIVED:
                got += (c["strength"] * c["confidence"] + 0.02) * (1 if now else -1)
        d["coverage"] = (got / t0["_cov_total"] if t0["_cov_total"] else 0.0) - t0["coverage"]
        d["chart_problems"] = -fixed / max(t0["_cov_total"], 1.0)
        n0, n1 = max(1, run.cm.n_rows), max(1, cm2.n_rows)
        a0 = t0["onset_alignment"] * n0
        a1 = a0 - before["aligned"] + cm2.aligned_count(sol.window[0] - TPM, sol.window[1] + TPM)
        d["onset_alignment"] = a1 / n1 - t0["onset_alignment"]
        d["density_energy"] = cm2.density_energy_match() - t0["density_energy"]
        d["rest_alignment"] = cm2.rest_alignment() - t0["rest_alignment"]
        d["consistency"] = cm2.consistency() - t0["consistency"]
        var = 0.0
        for i in before["secs"]:
            var += ngram_entropy(cm2.section_tokens(i), self.variety_n) - before["variety"][i]
        raw_var = run.raw_variety + var / max(1, before["counted"])
        d["variety"] = min(self.variety_cap, raw_var) - t0["variety"]
        d["facing_match"] = 0.0
        if analysis2 is not None and self.pad:
            d["facing_match"] = self.facing_match(run.cues, cm2) - t0["facing_match"]
        d["flow_cost"] = (run.analysis.cost + sol.cost_delta) / n1 - t0["flow_cost"]
        d["ambiguity"] = 100.0 * (len(run.analysis.ambiguous) + amb_delta) / n1 - t0["ambiguity"]
        d["budget_overrun"] = 0.0
        d["difficulty_over"] = self.meter_over(cm2.chart) - t0["difficulty_over"]
        d["distance"] = self.distance(cm2.chart) - t0["distance"]
        delta = sum(w.get(k, 0.0) * d[k] for k in UP) - sum(w.get(k, 0.0) * d[k] for k in DOWN)
        return delta, d
