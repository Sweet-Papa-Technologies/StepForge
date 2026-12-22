"""cues.py — the cue sheet (design: Cue building; FR-30).

The cue builder turns the song map into a ranked list of things the chart should express, and
checks the base chart against each one before any pass runs. A cue is one thing the song calls
for, tied to the pass that can act on it:

    {"id": "C0147", "type": "sustain", "start_tick": 9600, "end_tick": 9984, "strength": 0.74,
     "confidence": 0.62, "detector": "sustain", "backend": "dsp", "layer": "vocal", "section": "S3",
     "candidates": ["hold"], "pass": "P05_holds", "status": "unmet", "reason": null, "data": {...}}

Strength is how much the moment stands out in this song: the raw strength ranked within its cue
type, 0..1. Confidence comes straight from the detector (the lowest of the items a cue is built
from). Cues are ordered by strength times confidence.

Song-derived cues are built once, from the song alone wherever a cue names a reference (a
motif's reference occurrence is the one the song plays most clearly, so a second polish of a
polished chart asks for the same thing). Chart-derived cues (`flow_fault`, `overstep`,
`blandness`, `intro_island`, `outro_stumble`, `budget_overrun`, and since v0.3 the pad problems
`fast_jack`, `stray_snap` and `jump_excess`) are rebuilt at the end of every round. Tolerances
for the expressed tests live in the Bible data file.

The score counts coverage over the song-derived cues only. The chart's own problems
(`PROBLEM_TYPES`) are a penalty read off the chart, each one weighing `problem_weight`.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right

from .chartmap import SIXTEENTH, ChartMap, SongIndex, fast_jack_runs, signature_similarity, stray_snaps
from .config import by_slot
from .model import LONG_TYPES, TPB, TPM, slot_rank, snap_of

CUE_PASS = {
    "flow_fault": "P00_flow_repair", "fast_jack": "P00_flow_repair",
    "silence": "P01_rests", "dropout": "P01_rests", "intro_island": "P01_rests", "outro_stumble": "P01_rests",
    "overstep": "P02_layer", "stray_snap": "P02_layer",
    "energy_level": "P03_density", "build": "P03_density", "drop": "P03_density",
    "section_repeat": "P04_consistency",
    "sustain": "P05_holds", "fade_out": "P05_holds",
    "drum_roll": "P06_rolls",
    "crash": "P07_accents", "accent": "P07_accents", "phrase_end": "P07_accents", "jump_excess": "P07_accents",
    "repeat_hit": "P08_repeats", "ostinato": "P08_repeats", "pickup": "P08_repeats",
    "swing": "P09_feel", "syncopation": "P09_feel",
    "fill": "P10_fills",
    "drive": "P11_streams",
    "motif": "P12_motifs",
    "contour": "P13_contour",
    "phrase": "P14_bodyflow", "call_response": "P14_bodyflow", "section_start": "P14_bodyflow",
    "tech_spot": "P15_tech",
    "cutoff": "P16_mines", "staccato": "P16_mines",
    "blandness": "P17_variety", "budget_overrun": "P17_variety",
}
CUE_TYPES = tuple(CUE_PASS)
CHART_DERIVED = ("flow_fault", "overstep", "blandness", "budget_overrun", "intro_island", "outro_stumble",
                 "fast_jack", "stray_snap", "jump_excess")
#: chart-derived cues the score prices as `chart_problems` (flow faults and budget overruns have
#: terms of their own)
PROBLEM_TYPES = ("overstep", "blandness", "intro_island", "outro_stumble", "fast_jack", "stray_snap", "jump_excess")
#: cues whose edit takes something out of the chart. The Bible ID such an edit carries names what is
#: removed (an anti-pattern, denied by definition), so a profile's deny on that ID does not skip the cue.
REPAIR_CUES = ("flow_fault", "fast_jack", "stray_snap", "jump_excess")
#: the detector whose output a cue type is built from (for "unavailable" bookkeeping)
CUE_DETECTORS = {
    "silence": ("silence",), "dropout": ("silence",), "overstep": ("onsets",),
    "energy_level": ("energy", "sections"), "build": ("builds",), "drop": ("builds",),
    "section_repeat": ("sections",), "sustain": ("sustain",), "fade_out": ("energy", "sustain"),
    "drum_roll": ("fills",), "crash": ("drums", "accents"), "accent": ("accents",),
    "phrase_end": ("phrases", "accents"), "repeat_hit": ("drums",), "ostinato": ("drums", "onsets"),
    "pickup": ("drums", "onsets"), "swing": ("feel",), "syncopation": ("feel", "onsets"),
    "fill": ("fills",), "drive": ("drums", "energy"), "motif": ("motifs",), "contour": ("pitch",),
    "phrase": ("phrases",), "call_response": ("phrases",), "section_start": ("sections",),
    "tech_spot": ("drums",), "cutoff": ("silence", "onsets"), "staccato": ("onsets",),
}
#: fallback when the Bible's trigger table has nothing for a cue type
_FALLBACK = {"flow_fault": ["anti_doublestep", "anti_ambiguity"], "overstep": ["layer"], "energy_level": ["waves"], "build": ["waves"],
             "drop": ["rest"], "section_repeat": ["consistency"], "blandness": ["variation"],
             "budget_overrun": ["variation"], "section_start": ["sway"], "silence": ["rest"],
             "dropout": ["rest"], "intro_island": ["rest"], "outro_stumble": ["rest"],
             "fast_jack": ["anti_long_jack"], "stray_snap": ["simplify"], "jump_excess": ["anti_excess"]}


def problem_weight(cue: dict) -> float:
    """What one open chart problem weighs in the score: its own size and how sure it is, never its
    rank among the others (a rank moves when another problem is fixed)."""
    return float(cue.get("raw", 0.0)) * float(cue.get("confidence", 0.0)) + 0.02


def stray_rule(cfg: dict, bible, measure: bool = False) -> dict:
    """The stray-snap rule as one run reads it: the Bible's tolerance, plus the line the cue sheet
    itself draws for swing (a section a swing cue is built for is a section that swings). Empty
    when the profile has the rule switched off (`measure` reads it all the same, for the metrics)."""
    rule = dict(bible.tolerance("stray_snap") or {})
    cues = cfg.get("cues") or {}
    if not rule or (cues.get("stray_snaps", "on") != "on" and not measure):
        return {}
    gate = (cfg.get("gates") or {}).get("confidence") or {}
    rule.setdefault("swing_min", float(cues.get("swing_min", 0.35)))
    rule.setdefault("swing_confidence", float((gate.get("dsp_floors") or {}).get("swing", gate.get("floor", 0.5))))
    return rule


def jump_budget(cfg: dict, bible, profile: str, slot: str):
    """(cap, trigger, target) in jump rows per 100 notes for the excess-jump rule, or None when the
    profile has no jump budget or has the rule switched off."""
    rule = bible.tolerance("jump_excess") or {}
    if not rule or (cfg.get("cues") or {}).get("jump_excess", "on") != "on" or "jump" not in bible.entries:
        return None
    cap = by_slot((bible.budget("jump", profile) or {}).get("per_100_notes"), slot)
    if cap is None:
        return None
    cap = float(cap)
    return cap, cap + float(rule.get("trigger_over", 1.0)), cap + float(rule.get("target_over", 0.5))


def jumps_to_demote(n_jumps: int, n_notes: int, target: float) -> int:
    """How many jumps have to become single steps (each one takes a note out) for the chart to
    hold `target` jump rows per 100 notes or fewer."""
    k = 0
    while k < n_jumps and 100.0 * (n_jumps - k) / max(1, n_notes - k) > target + 1e-9:
        k += 1
    return k


def confidence_floor(cfg: dict, cue: dict) -> float:
    """The confidence a cue needs: the general floor, or the floor the config gives this cue type
    when the cue was heard by the DSP backend alone."""
    gate = cfg["gates"]["confidence"]
    floor = float(gate.get("floor", 0.5))
    own = (gate.get("dsp_floors") or {}).get(cue["type"])
    if own is not None and cue.get("backend", "dsp") == "dsp":
        floor = float(own)
    return floor


def _cue(ctype: str, start: int, end: int, raw: float, conf: float, **kw) -> dict:
    return {"id": "", "type": ctype, "start_tick": int(start), "end_tick": int(end),
            "strength": 0.0, "raw": float(raw), "confidence": round(float(conf), 4),
            "detector": kw.pop("detector", ""), "backend": kw.pop("backend", "dsp"),
            "layer": kw.pop("layer", None), "section": None, "candidates": [], "pass": CUE_PASS[ctype],
            "status": "unmet", "reason": None, "rejects": {}, "data": kw.pop("data", {}), **kw}


def _mc(*items) -> float:
    vals = [float(i.get("confidence", 0.0) or 0.0) for i in items if i]
    return min(vals) if vals else 0.0


# ------------------------------------------------------------------------------------------------
# expressed tests: does the chart already do what the cue asks?
# ------------------------------------------------------------------------------------------------
def _rows_in(cm: ChartMap, a: int, b: int) -> list:
    lo, hi = bisect_left(cm.row_ticks, a), bisect_left(cm.row_ticks, b)
    return cm.rows[lo:hi]


def _row_at(cm: ChartMap, tick: int, tol: int = 0):
    lo, hi = bisect_left(cm.row_ticks, tick - tol), bisect_right(cm.row_ticks, tick + tol)
    rows = cm.rows[lo:hi]
    return min(rows, key=lambda r: abs(r.tick - tick)) if rows else None


def _x_silence(cue, cm, tol) -> bool:
    return len(_rows_in(cm, cue["start_tick"], cue["end_tick"])) <= int(tol.get("max_notes", 0))


def _x_dropout(cue, cm, tol) -> bool:
    beats = max(0.25, (cue["end_tick"] - cue["start_tick"]) / TPB)
    dens = len(_rows_in(cm, cue["start_tick"], cue["end_tick"])) / beats
    sec = cm.section_density(cm.song.section_index(cue["start_tick"]))
    return dens <= float(tol.get("max_density_ratio", 0.6)) * max(sec, 0.25)


def _x_overstep(cue, cm, tol) -> bool:
    row = _row_at(cm, cue["start_tick"])
    return row is None or cm.song.is_aligned(row.time_s)


def _x_energy(cue, cm, tol) -> bool:
    lo, hi = cue["data"]["band"]
    n = len(_rows_in(cm, cue["start_tick"], cue["end_tick"]))
    return lo <= n <= hi


def _x_drop(cue, cm, tol) -> bool:
    t = cue["data"]["tick"]
    clear = int(tol.get("clear_ticks", TPB // 2))
    return _row_at(cm, t) is not None and not _rows_in(cm, t - clear, t)


def _x_section_repeat(cue, cm, tol) -> bool:
    a, b = cue["data"]["source"], cue["data"]["target"]
    bar = cue["data"].get("bar")
    sa, sb = cm.section_signature(a), cm.section_signature(b)
    if bar is not None:
        return bar >= len(sa) or bar >= len(sb) or sa[bar] == sb[bar]
    return signature_similarity(sa, sb) >= float(tol.get("min_similarity", 0.75))


def _x_sustain(cue, cm, tol) -> bool:
    start_tol = int(tol.get("start_tol_ticks", SIXTEENTH))
    cover = float(tol.get("min_cover", 0.6))
    span = max(1, cue["end_tick"] - cue["start_tick"])
    for n in cm.chart.notes_in(cue["start_tick"] - start_tol, cue["start_tick"] + start_tol + 1):
        if n.type in LONG_TYPES and n.type == cue["data"].get("as", "hold") \
                and min(n.end_tick, cue["end_tick"]) - max(n.tick, cue["start_tick"]) >= cover * span:
            return True
    return False


def _x_accent(cue, cm, tol) -> bool:
    row = _row_at(cm, cue["start_tick"], int(tol.get("tol_ticks", 0)))
    return row is not None and len(row.cols) >= 2


def _x_repeat_hit(cue, cm, tol) -> bool:
    cols = []
    for t in cue["data"]["ticks"]:
        row = _row_at(cm, t)
        if row is None or len(row.cols) != 1:
            return False
        cols.append(row.cols[0])
    return len(set(cols)) == 1


def _x_ostinato(cue, cm, tol) -> bool:
    cols = []
    for t in cue["data"]["ticks"]:
        row = _row_at(cm, t)
        if row is None or len(row.cols) != 1:
            return False
        cols.append(row.cols[0])
    return len(set(cols[0::2])) == 1 and len(set(cols[1::2])) == 1 and cols[0] != cols[1]


def _x_pickup(cue, cm, tol) -> bool:
    a, b = _row_at(cm, cue["data"]["ticks"][0]), _row_at(cm, cue["data"]["ticks"][1])
    return a is not None and b is not None and a.cols != b.cols


def _x_swing(cue, cm, tol) -> bool:
    """Of the steps that fall between beats, enough sit on the triplet grid."""
    off = [r for r in _rows_in(cm, cue["start_tick"], cue["end_tick"]) if r.tick % TPB]
    if not off:
        return True
    swung = sum(1 for r in off if r.tick % TPB in (TPB // 3, 2 * TPB // 3))
    return swung / len(off) >= float(tol.get("min_swung_share", 0.6))


def _x_note_at(cue, cm, tol) -> bool:
    return _row_at(cm, cue["start_tick"]) is not None


def _x_fill(cue, cm, tol) -> bool:
    want = cue["data"]["slots"]
    have = sum(1 for t in want if _row_at(cm, t) is not None)
    return have >= float(tol.get("min_rate_ratio", 0.6)) * len(want)


def _x_drive(cue, cm, tol) -> bool:
    n = len(_rows_in(cm, cue["start_tick"], cue["end_tick"]))
    return n >= float(tol.get("min_fill", 0.85)) * cue["data"]["slots"]


def _phrase_cols(cm: ChartMap, start: int, length: int) -> dict:
    return {r.tick - start: r.cols for r in _rows_in(cm, start, start + length)}


def variants(cols_by_offset: dict) -> list:
    """A step phrase and its mirrored and rotated forms (L<->R, D<->U, both)."""
    out = []
    for perm in ((0, 1, 2, 3), (3, 1, 2, 0), (0, 2, 1, 3), (3, 2, 1, 0)):
        out.append({off: tuple(sorted(perm[c] for c in cols)) for off, cols in cols_by_offset.items()})
    return out


def phrase_match(ref: dict, other: dict) -> float:
    """Share of the reference phrase's steps that `other` repeats, best over mirror/rotation."""
    if not ref:
        return 0.0
    best = 0.0
    for v in variants(ref):
        same = sum(1 for off, cols in v.items() if other.get(off) == cols)
        best = max(best, same / len(ref))
    return best


def _x_motif(cue, cm, tol) -> bool:
    length = cue["data"]["length"]
    ref = _phrase_cols(cm, cue["data"]["reference"], length)
    mine = _phrase_cols(cm, cue["start_tick"], length)
    return bool(ref) and phrase_match(ref, mine) >= float(tol.get("min_match", 0.8))


def _x_contour(cue, cm, tol) -> bool:
    rows = [r for r in _rows_in(cm, cue["start_tick"], cue["end_tick"] + 1) if len(r.cols) == 1]
    if len(rows) < 3:
        return False
    xs = [(-1.0, 0.0, 0.0, 1.0)[r.cols[0]] for r in rows]
    moves = [b - a for a, b in zip(xs, xs[1:]) if b != a]
    if not moves:
        return False
    want = cue["data"]["direction"]
    return sum(1 for m in moves if m * want > 0) / len(moves) >= float(tol.get("min_agree", 0.65))


def _x_facing(cue, cm, tol) -> bool:
    """A facing change lands within tolerance of the cue's start."""
    t = int(tol.get("tol_ticks", TPB))
    return any(abs(c - cue["start_tick"]) <= t for c in cm.facing_changes())


def _x_call_response(cue, cm, tol) -> bool:
    length = cue["data"]["length"]
    call = _phrase_cols(cm, cue["data"]["call"], length)
    resp = _phrase_cols(cm, cue["start_tick"], length)
    if not call or not resp:
        return False
    mirror = {off: tuple(sorted(3 - c if c in (0, 3) else c for c in cols)) for off, cols in call.items()}
    same = sum(1 for off, cols in mirror.items() if resp.get(off) == cols)
    return same / len(call) >= float(tol.get("min_match", 0.6))


def _x_tech(cue, cm, tol) -> bool:
    if cm.analysis is None:
        return False
    return any(e.kind.endswith("_marked") and cue["start_tick"] <= e.tick <= cue["end_tick"]
               for e in cm.analysis.events)


def _x_mine(cue, cm, tol) -> bool:
    a, b = cue["start_tick"], cue["start_tick"] + int(tol.get("within_ticks", TPB))
    return any(n.type == "mine" for n in cm.chart.notes_in(a, b + 1))


def _x_never(cue, cm, tol) -> bool:
    return False


def _x_intro_island(cue, cm, tol) -> bool:
    """The false start is gone: nothing left where it was."""
    return not _rows_in(cm, cue["start_tick"], cue["data"]["ticks"][-1] + 1)


def _x_outro_stumble(cue, cm, tol) -> bool:
    """The stumble is gone: no two rows left there that close together."""
    rows = _rows_in(cm, cue["start_tick"], cue["data"]["ticks"][-1] + 1)
    gap = int(cue["data"].get("gap", SIXTEENTH))
    return not any(b.tick - a.tick <= gap for a, b in zip(rows, rows[1:]))


def _x_fast_jack(cue, cm, tol) -> bool:
    """No quick repeat left on the rows the cue names: no single step on the panel of the single
    step before it, that soon after it (a mine between the two marks a switch)."""
    rows = _rows_in(cm, cue["start_tick"], cue["end_tick"])
    lim = float(cue["data"]["min_s"])
    return not any(len(a.cols) == 1 and a.cols == b.cols and b.time_s - a.time_s < lim and a.cols[0] not in b.mines
                   for a, b in zip(rows, rows[1:]))


def _x_stray_snap(cue, cm, tol) -> bool:
    """The stray step is gone from where it was (moved onto the grid, or taken out)."""
    return _row_at(cm, cue["start_tick"]) is None


def _x_jump_excess(cue, cm, tol) -> bool:
    """This jump is a single step now, or the chart is back inside its jump budget without it."""
    row = _row_at(cm, cue["start_tick"])
    if row is None or len(row.cols) < 2:
        return True
    jumps = sum(1 for r in cm.rows if len(r.cols) >= 2)
    return 100.0 * jumps / max(1, cm.n_steps) <= float(cue["data"]["target"]) + 1e-9


def top_figure(seq: list, n: int):
    """(figure, start positions) of the n-row panel figure that occurs most often in `seq`."""
    counts: dict = {}
    for i in range(len(seq) - n + 1):
        counts.setdefault(tuple(seq[i:i + n]), []).append(i)
    if not counts:
        return None, []
    return max(counts.items(), key=lambda kv: (len(kv[1]), kv[0]))


def _x_blandness(cue, cm, tol) -> bool:
    """The window no longer has one short figure coming round and round."""
    n = int(cue["data"]["n"])
    lo, hi = bisect_left(cm.row_ticks, cue["start_tick"]), bisect_left(cm.row_ticks, cue["end_tick"])
    seq = [cm.rows[i].cols for i in range(lo, hi)]
    _, where = top_figure(seq, n)
    if len(where) < 3:
        return True
    return len(where) * n / len(seq) < float(tol.get("max_repeat_share", 0.5))


EXPRESSED = {
    "flow_fault": _x_never, "silence": _x_silence, "dropout": _x_dropout, "overstep": _x_overstep,
    "energy_level": _x_energy, "build": _x_energy, "drop": _x_drop, "section_repeat": _x_section_repeat,
    "sustain": _x_sustain, "fade_out": _x_sustain, "drum_roll": _x_sustain, "crash": _x_accent,
    "accent": _x_accent, "phrase_end": _x_accent, "repeat_hit": _x_repeat_hit, "ostinato": _x_ostinato,
    "pickup": _x_pickup, "swing": _x_swing, "syncopation": _x_note_at, "fill": _x_fill,
    "drive": _x_drive, "motif": _x_motif, "contour": _x_contour, "phrase": _x_facing,
    "call_response": _x_call_response, "section_start": _x_facing, "tech_spot": _x_tech,
    "cutoff": _x_mine, "staccato": _x_mine, "blandness": _x_blandness, "budget_overrun": _x_never,
    "intro_island": _x_intro_island, "outro_stumble": _x_outro_stumble,
    "fast_jack": _x_fast_jack, "stray_snap": _x_stray_snap, "jump_excess": _x_jump_excess,
}


def is_expressed(cue: dict, cm: ChartMap, bible) -> bool:
    return bool(EXPRESSED[cue["type"]](cue, cm, bible.tolerance(cue["type"]) or {}))


# ------------------------------------------------------------------------------------------------
# building
# ------------------------------------------------------------------------------------------------
class CueBuilder:
    def __init__(self, song: SongIndex, bible, cfg: dict, slot: str):
        self.song = song
        self.bible = bible
        self.cfg = cfg
        self.slot = slot
        self.rank = slot_rank(slot)
        self.profile = cfg["profile"]
        self.c = cfg.get("cues", {})
        self.table = bible.trigger_table(self.profile)
        self._n = 0
        snap = bible.limit("step", "max_snap", self.profile, slot, None) if "step" in bible.entries else None
        self.max_snap = int(snap or by_slot((cfg.get("difficulty") or {}).get("max_snap"), slot, 192))

    def opt(self, key: str, default):
        """A cue setting, per slot when the config gives a mapping by slot."""
        v = self.c.get(key, default)
        if isinstance(v, dict):
            v = v.get(self.slot, v.get("challenge", default))
        return v

    # ---- song-derived --------------------------------------------------------------------- #
    def song_cues(self, cm: ChartMap) -> list:
        m = self.song.map
        out = []
        out += self._silences(m)
        out += self._energy(cm)
        out += self._builds(m)
        out += self._section_repeats(cm)
        out += self._sustains(m)
        out += self._accents(m)
        out += self._drum_figures(m)
        out += self._tech_spots(m)
        out += self._feel(m)
        out += self._fills(m)
        out += self._drive(m)
        out += self._motifs(m, cm)
        out += self._contours(m)
        out += self._phrases(m)
        out += self._cutoffs(m)
        out += self._staccatos(m)
        return out

    def _silences(self, m) -> list:
        out = []
        for s in m.get("silences") or []:
            beats = (s["end_tick"] - s["start_tick"]) / TPB
            kind = "silence" if s.get("kind") == "silence" else "dropout"
            out.append(_cue(kind, s["start_tick"], s["end_tick"], beats, _mc(s), detector="silence",
                            backend=s.get("backend", "dsp")))
        return out

    def _energy(self, cm: ChartMap) -> list:
        """One cue per bar whose note count sits outside the band its section's energy calls for.
        The band is set from the chart's own spread of bar densities, so the polisher moves notes
        toward the music; it does not make the chart denser overall."""
        song = self.song
        if not song.sections_from_detector or not song.energy:
            return []
        n_bars = song.n_ticks // TPM
        per_bar = [0] * n_bars
        for r in cm.rows:
            if r.tick // TPM < n_bars:
                per_bar[r.tick // TPM] += 1
        busy = sorted(c for c in per_bar if c > 0)
        if len(busy) < 8:
            return []
        lo_d = busy[int(0.15 * (len(busy) - 1))]
        hi_d = busy[int(0.90 * (len(busy) - 1))]
        width = float(self.opt("energy_band_width", 0.35))
        min_gap = float(self.opt("energy_min_gap", 2))
        out = []
        for si, sec in enumerate(song.sections):
            e = float(sec.get("energy", 0.5) or 0.0)
            target = lo_d + (hi_d - lo_d) * e
            band = (max(0.0, target * (1 - width) - 0.5), target * (1 + width) + 0.5)
            b0, b1 = sec["start_tick"] // TPM, min(n_bars, -(-sec["end_tick"] // TPM))
            for bar in range(b0, b1):
                n = per_bar[bar]
                gap = (band[0] - n) if n < band[0] else (n - band[1]) if n > band[1] else 0.0
                if gap < min_gap:
                    continue
                out.append(_cue("energy_level", bar * TPM, (bar + 1) * TPM, gap, _mc(sec) or 0.5,
                                detector="energy", backend=sec.get("backend", "dsp"),
                                data={"band": [int(band[0] + 0.999), int(band[1])], "bar": bar, "section": si,
                                      "direction": "thicken" if n < band[0] else "thin", "energy": e}))
        return out

    def _builds(self, m) -> list:
        out = []
        for b in m.get("builds") or []:
            if b.get("resolves") in ("drop", "dropout"):
                t = b["end_tick"]
                out.append(_cue("drop", t - TPB, t + 1, float(b.get("strength", 0.5)), _mc(b), detector="builds",
                                backend=b.get("backend", "dsp"), data={"tick": t, "resolves": b["resolves"]}))
        return out

    def _section_repeats(self, cm: ChartMap) -> list:
        out = []
        for a, b in cm.repeat_pairs():
            sa, sb = self.song.sections[a], self.song.sections[b]
            n = min(len(cm.section_signature(a)), len(cm.section_signature(b)))
            start_b = sb["start_tick"] - sb["start_tick"] % TPM
            for bar in range(n):
                t = start_b + bar * TPM
                out.append(_cue("section_repeat", t, t + TPM, float(sb.get("energy", 0.5) or 0.0) + 0.1,
                                _mc(sa, sb), detector="sections", backend=sb.get("backend", "dsp"),
                                data={"source": a, "target": b, "bar": bar}))
        return out

    def _sustains(self, m) -> list:
        out = []
        min_beats = float(self.opt("sustain_min_beats", 2.0))
        rail_beats = float(self.opt("rail_min_beats", 12.0))
        for s in m.get("sustains") or []:
            beats = (s["end_tick"] - s["start_tick"]) / TPB
            if beats < min_beats:
                continue
            raw = float(s.get("strength", 0.5)) * min(2.0, beats / 4.0)
            out.append(_cue("sustain", s["start_tick"], s["end_tick"], raw, _mc(s), detector="sustain",
                            backend=s.get("backend", "dsp"), layer=s.get("layer"),
                            data={"as": "hold", "beats": beats, "rail": beats >= rail_beats,
                                  "pitch": s.get("pitch")}))
        for f in m.get("fills") or []:
            if int(f.get("rate_snap", 16)) >= 24 and (f["end_tick"] - f["start_tick"]) >= TPB:
                out.append(_cue("drum_roll", f["start_tick"], f["end_tick"], float(f.get("strength", 0.5)), _mc(f),
                                detector="fills", backend=f.get("backend", "dsp"),
                                data={"as": "roll", "target": f.get("target_tick")}))
        return out

    def _accents(self, m) -> list:
        out = []
        kind_of = {"crash": "crash", "hit": "accent", "phrase_start": "accent", "phrase_end": "phrase_end"}
        seen: dict = {}
        for a in m.get("accents") or []:
            ctype = kind_of.get(a.get("kind"), "accent")
            key = a["tick"]
            cue = _cue(ctype, a["tick"], a["tick"] + 1, float(a.get("strength", 0.5)), _mc(a), detector="accents",
                       backend=a.get("backend", "dsp"), data={"kind": a.get("kind")})
            # one accent cue per tick: a crash outranks a plain hit there
            order = ("crash", "phrase_end", "accent")
            if key not in seen or order.index(ctype) < order.index(seen[key]["type"]):
                seen[key] = cue
        out.extend(seen[k] for k in sorted(seen))
        return out

    def _drum_figures(self, m) -> list:
        """Repeated hits (jack), two alternating sounds (drill) and pickups (gallop), read from
        the drum events."""
        drums = sorted(m.get("drums") or [], key=lambda d: d["tick"])
        out = []
        if not drums:
            return out
        i = 0
        n = len(drums)
        # runs of the same drum on consecutive 8ths or 16ths
        while i < n:
            j = i
            step = None
            while j + 1 < n and drums[j + 1]["kind"] == drums[i]["kind"] and drums[i]["kind"] in ("snare", "kick", "crash"):
                gap = drums[j + 1]["tick"] - drums[j]["tick"]
                if gap not in (SIXTEENTH, 2 * SIXTEENTH) or (step is not None and gap != step):
                    break
                step = gap
                j += 1
            if j - i + 1 >= 2 and j - i + 1 <= 4:
                ticks = [d["tick"] for d in drums[i:j + 1]]
                raw = sum(d.get("strength", 0.5) for d in drums[i:j + 1]) / (j - i + 1)
                out.append(_cue("repeat_hit", ticks[0], ticks[-1] + 1, raw, _mc(*drums[i:j + 1]), detector="drums",
                                backend=drums[i].get("backend", "dsp"), layer=drums[i]["kind"],
                                data={"ticks": ticks, "step": step}))
            i = max(j, i) + 1
        # two alternating kinds, five notes or more
        i = 0
        while i + 4 < n:
            a, b = drums[i]["kind"], drums[i + 1]["kind"]
            step = drums[i + 1]["tick"] - drums[i]["tick"]
            j = i + 1
            if a != b and step in (SIXTEENTH, 2 * SIXTEENTH) and "unknown" not in (a, b):
                while j + 1 < n and drums[j + 1]["tick"] - drums[j]["tick"] == step \
                        and drums[j + 1]["kind"] == (a if (j + 1 - i) % 2 == 0 else b):
                    j += 1
            if j - i + 1 >= 5:
                run = drums[i:j + 1][:8]
                ticks = [d["tick"] for d in run]
                raw = sum(d.get("strength", 0.5) for d in run) / len(run)
                out.append(_cue("ostinato", ticks[0], ticks[-1] + 1, raw, _mc(*run), detector="drums",
                                backend=run[0].get("backend", "dsp"), layer=f"{a}+{b}",
                                data={"ticks": ticks, "step": step}))
                i = j + 1
            else:
                i += 1
        # a hit one 16th before a strong hit on the beat
        for k in range(1, n):
            d, p = drums[k], drums[k - 1]
            if d["tick"] % TPB == 0 and d["tick"] - p["tick"] == SIXTEENTH and d.get("strength", 0) >= 0.5 \
                    and (k < 2 or drums[k - 2]["tick"] < p["tick"] - SIXTEENTH):
                out.append(_cue("pickup", p["tick"], d["tick"] + 1, float(d.get("strength", 0.5)), _mc(d, p),
                                detector="drums", backend=d.get("backend", "dsp"), layer=p["kind"],
                                data={"ticks": [p["tick"], d["tick"]]}))
        return out

    def _tech_spots(self, m) -> list:
        """Places a marked footswitch can go: the same drum twice, an 8th apart, with room either
        side. Only profiles that run P15_tech use them."""
        drums = sorted(m.get("drums") or [], key=lambda d: d["tick"])
        out = []
        gap = 2 * SIXTEENTH
        for k in range(1, len(drums)):
            p, d = drums[k - 1], drums[k]
            if d["kind"] != p["kind"] or d["kind"] not in ("snare", "kick") or d["tick"] - p["tick"] != gap:
                continue
            if k >= 2 and p["tick"] - drums[k - 2]["tick"] < gap:
                continue
            if k + 1 < len(drums) and drums[k + 1]["tick"] - d["tick"] < gap:
                continue
            raw = (float(p.get("strength", 0.5)) + float(d.get("strength", 0.5))) / 2.0
            out.append(_cue("tech_spot", p["tick"], d["tick"] + 1, raw, _mc(p, d), detector="drums",
                            backend=d.get("backend", "dsp"), layer=d["kind"],
                            data={"ticks": [p["tick"], d["tick"]], "kind": "footswitch"}))
        return out

    def _feel(self, m) -> list:
        out = []
        swing_min = float(self.opt("swing_min", 0.35))
        sync_min = float(self.opt("syncopation_min", 0.45))
        for f in m.get("feel") or []:
            if f.get("grid") == "triplet" and float(f.get("swing", 0.0)) >= swing_min:
                out.append(_cue("swing", f["start_tick"], f["end_tick"], float(f["swing"]), _mc(f), detector="feel",
                                backend=f.get("backend", "dsp"), data={"section": f.get("section")}))
            if float(f.get("syncopation", 0.0)) >= sync_min:
                # the strongest off-beat onsets of the section
                ticks = [t for t in self.song.onsets_between(f["start_tick"], f["end_tick"])
                         if t % TPB and t % SIXTEENTH == 0]
                ticks.sort(key=lambda t: (-self.song.onset_strength(t), t))
                for t in ticks[:int(self.opt("syncopation_per_section", 6))]:
                    o = self.song.onset_at[t]
                    out.append(_cue("syncopation", t, t + 1, float(o["strength"]) * float(f["syncopation"]),
                                    _mc(f, o), detector="feel", backend=f.get("backend", "dsp"), layer=o.get("band")))
        return out

    def _fills(self, m) -> list:
        out = []
        for f in m.get("fills") or []:
            rate = int(f.get("rate_snap", 16))
            step = TPM // min(rate, 16) if rate <= 16 else TPM // rate
            end = int(f.get("target_tick", f["end_tick"]))
            slots = list(range(f["start_tick"], end, step))
            if len(slots) < 3:
                continue
            out.append(_cue("fill", f["start_tick"], end + 1, float(f.get("strength", 0.5)), _mc(f), detector="fills",
                            backend=f.get("backend", "dsp"),
                            data={"slots": slots, "rate": rate, "target": end, "step": step}))
        return out

    def _drive(self, m) -> list:
        """Bars of steady 16th percussion in a high-energy section."""
        song = self.song
        out = []
        min_e = float(self.opt("drive_min_energy", 0.7))
        need = int(self.opt("drive_min_hits", 13))
        drum_ticks = sorted({d["tick"] for d in m.get("drums") or [] if d["tick"] % SIXTEENTH == 0})
        if not drum_ticks:
            return out
        n_bars = song.n_ticks // TPM
        for bar in range(n_bars):
            a = bar * TPM
            if song.energy_at(a) < min_e:
                continue
            hits = bisect_left(drum_ticks, a + TPM) - bisect_left(drum_ticks, a)
            if hits >= need:
                out.append(_cue("drive", a, a + TPM, hits / 16.0 * song.energy_at(a), 0.6, detector="drums",
                                data={"slots": 16, "bar": bar}))
        return out

    def _motifs(self, m, cm: ChartMap) -> list:
        out = []
        motifs = sorted(m.get("motifs") or [], key=lambda mo: (-float(mo.get("strength", 0.5)) * len(mo.get("occurrences") or []),
                                                               str(mo.get("id"))))
        max_occ = int(self.opt("motif_max_occurrences", 6))
        for mo in motifs[:int(self.opt("motif_max", 6))]:
            occ = sorted(mo.get("occurrences") or [])[:max_occ + 1]
            length = int(mo.get("bars", 1)) * TPM
            if len(occ) < 2:
                continue
            # The reference is the occurrence the song plays most clearly (the most onset strength
            # on this difficulty's grid), the earliest on a tie. It is read from the song alone, so
            # it is the same in every round and when a polished chart is polished again.
            def clarity(start):
                heard = sum(self.song.onset_strength(t) for t in self.song.onsets_between(start, start + length)
                            if snap_of(t) <= self.max_snap)
                return (round(heard, 3), -start)
            ref = max(occ, key=clarity)
            for k, start in enumerate(occ):
                if start == ref:
                    continue
                out.append(_cue("motif", start, start + length, float(mo.get("strength", 0.5)), _mc(mo),
                                detector="motifs", backend=mo.get("backend", "dsp"), layer=mo.get("layer"),
                                data={"motif": mo.get("id"), "reference": ref, "length": length, "index": k,
                                      "signature": mo.get("signature")}))
        return out

    def _contours(self, m) -> list:
        """Runs of three or more notes that keep rising or keep falling."""
        notes = sorted(m.get("notes") or [], key=lambda n: n["start_tick"])
        out = []
        min_notes = int(self.opt("contour_min_notes", 4))
        max_gap = int(self.opt("contour_max_gap_ticks", TPB))
        i = 0
        while i + 1 < len(notes):
            d = notes[i + 1]["pitch"] - notes[i]["pitch"]
            sign = 1 if d > 0 else -1 if d < 0 else 0
            j = i + 1
            if sign:
                while j + 1 < len(notes) and (notes[j + 1]["pitch"] - notes[j]["pitch"]) * sign > 0 \
                        and notes[j + 1]["start_tick"] - notes[j]["end_tick"] <= max_gap:
                    j += 1
            if sign and j - i + 1 >= min_notes:
                run = notes[i:j + 1]
                span = abs(run[-1]["pitch"] - run[0]["pitch"])
                out.append(_cue("contour", run[0]["start_tick"], run[-1]["start_tick"], span * len(run), _mc(*run),
                                detector="pitch", backend=run[0].get("backend", "dsp"), layer=run[0].get("layer"),
                                data={"direction": sign, "ticks": [n["start_tick"] for n in run]}))
                i = j
            else:
                i += 1
        return out

    def _phrases(self, m) -> list:
        out = []
        phrases = {p["id"]: p for p in m.get("phrases") or []}
        for p in phrases.values():
            beats = (p["end_tick"] - p["start_tick"]) / TPB
            if beats < 2:
                continue
            out.append(_cue("phrase", p["start_tick"], p["end_tick"], beats, _mc(p), detector="phrases",
                            backend=p.get("backend", "dsp"), layer=p.get("layer")))
            call = phrases.get(p.get("answers"))
            if call is not None:
                length = min(p["end_tick"] - p["start_tick"], call["end_tick"] - call["start_tick"])
                out.append(_cue("call_response", p["start_tick"], p["start_tick"] + length, beats, _mc(p, call),
                                detector="phrases", backend=p.get("backend", "dsp"), layer=p.get("layer"),
                                data={"call": call["start_tick"], "length": length}))
        if self.song.sections_from_detector:
            for sec in self.song.sections[1:]:
                out.append(_cue("section_start", sec["start_tick"], sec["start_tick"] + TPM,
                                float(sec.get("energy", 0.5) or 0.0) + 0.05, _mc(sec), detector="sections",
                                backend=sec.get("backend", "dsp"), data={"label": sec.get("label")}))
        return out

    def _cutoffs(self, m) -> list:
        out = []
        for s in m.get("silences") or []:
            if s.get("kind") != "silence":
                continue
            before = [t for t in self.song.onsets_between(s["start_tick"] - TPB, s["start_tick"] + 1)]
            if before and self.song.onset_strength(before[-1]) >= 0.5:
                out.append(_cue("cutoff", before[-1], before[-1] + 1, self.song.onset_strength(before[-1]), _mc(s),
                                detector="silence", backend=s.get("backend", "dsp")))
        return out

    def _staccatos(self, m) -> list:
        """A strong hit with nothing comparable after it: no sound nearly as loud for `gap_beats`,
        no long note ringing on, and no true silence (that is a cut-off). Built only for a profile
        that sets `cues.staccato`; the numbers are the profile's, and provisional."""
        rule = self.c.get("staccato")
        if not rule:
            return []
        floor, quiet = float(rule["min_strength"]), float(rule["quiet_ratio"])
        gap = max(1, int(round(float(rule["gap_beats"]) * TPB)))
        sustains = m.get("sustains") or []
        out = []
        for t in self.song.onset_ticks:
            hit = self.song.onset_at[t]
            loud = float(hit["strength"])
            if loud < floor or self.song.in_silence(t + 1):
                continue
            if any(self.song.onset_strength(u) >= quiet * loud for u in self.song.onsets_between(t + 1, t + gap + 1)):
                continue
            if any(x["start_tick"] <= t + gap // 2 < x["end_tick"] for x in sustains):
                continue
            out.append(_cue("staccato", t, t + 1, loud, _mc(hit), detector="onsets", backend=hit.get("backend", "dsp")))
        return out

    # ---- chart-derived -------------------------------------------------------------------- #
    def chart_cues(self, cm: ChartMap, base_fault_keys=frozenset()) -> list:
        out = []
        an = cm.analysis
        if an is not None:
            for e in an.faults:
                out.append(_cue("flow_fault", e.tick, e.tick + 1, 1.0, 1.0, detector="foot_model",
                                data={"kind": e.kind, "foot": e.foot}))
            for ri in an.ambiguous:
                t = cm.rows[ri].tick
                out.append(_cue("flow_fault", t, t + 1, 0.6, 1.0, detector="foot_model",
                                data={"kind": "ambiguous", "foot": ""}))
        out += self.problems(cm)
        return out

    def problems(self, cm: ChartMap) -> list:
        """What the chart itself gets wrong, whatever the song cues say: steps on no sound, one
        figure repeated to death, a false start. The score prices these (`problem_weight`)."""
        return (self._oversteps(cm) + self._blandness(cm) + self._intro_islands(cm) + self._outro_stumbles(cm)
                + self._fast_jacks(cm) + self._stray_snaps(cm) + self._jump_excess(cm))

    # ---- pad problems (v0.3) ------------------------------------------------------------------ #
    def _repeat_hits(self) -> list:
        """(ticks, confidence) of every repeated drum hit the song has: where a jack is the song's."""
        if not hasattr(self, "_rh"):
            self._rh = [(frozenset(c["data"]["ticks"]), float(c["confidence"]))
                        for c in self._drum_figures(self.song.map) if c["type"] == "repeat_hit"]
        return self._rh

    def _fast_jacks(self, cm: ChartMap) -> list:
        """One panel hit twice (or more) by single steps, faster than the hazard gate's `jack_min_s`.
        Three in a row always count. A pair is left alone where the song repeats a drum hit on those
        two steps, and the detector is sure of it (`cue_confidence`)."""
        rule = self.bible.tolerance("fast_jack") or {}
        if not rule or self.opt("fast_jacks", "on") != "on":      # one value, or a table by difficulty
            return []
        min_s = float(self.cfg["gates"]["hazard"].get("jack_min_s", 0.28))
        sure = float(rule.get("cue_confidence", 0.7))
        weight = float(rule.get("weight", 0.5))
        rows = cm.rows
        out = []
        for run in fast_jack_runs(rows, min_s):
            ticks = [rows[i].tick for i in run]
            if len(run) == 2 and any(conf >= sure and ticks[0] in hit and ticks[1] in hit
                                     for hit, conf in self._repeat_hits()):
                continue
            out.append(_cue("fast_jack", ticks[0], ticks[-1] + 1, weight * (len(run) - 1), 1.0, detector="chart_map",
                            data={"ticks": ticks, "panel": rows[run[0]].cols[0], "min_s": min_s}))
        return out

    def _stray_snaps(self, cm: ChartMap) -> list:
        """A 12th or a 24th with no triplet figure around it, and a 16th flam alone in a sparse
        passage (chartmap.stray_snaps)."""
        rule = stray_rule(self.cfg, self.bible)
        if not rule:
            return []
        weight = float(rule.get("weight", 0.3))
        return [_cue("stray_snap", s["tick"], s["tick"] + 1, weight, 1.0, detector="chart_map", data={"kind": s["kind"]})
                for s in stray_snaps(cm.rows, self.song, rule)]

    def _accent_ticks(self) -> dict:
        """tick -> raw strength of the accents the song has (crashes, standout hits, phrase ends)."""
        if not hasattr(self, "_acc"):
            self._acc = {}
            for c in self._accents(self.song.map):
                self._acc[c["start_tick"]] = max(self._acc.get(c["start_tick"], 0.0), float(c["raw"]))
        return self._acc

    def _jump_excess(self, cm: ChartMap) -> list:
        """More jumps than the profile's budget for this difficulty: the jumps to turn back into
        single steps, the weakest first. A cue is listed for each jump the chart has to lose to get
        back to the target, and for a few more in case some cannot be taken (`spare`).

        Weakest means, in this order: a jump still caught in a jump jack or a fast flip that the
        repair pass could not fix; a jump on a weak sound, off the beat, with no accent of the
        song's on it; a jump in the middle or at the end of a run of jumps, outside the song's
        motifs. Jumps that carry a hold, or land while a hold is down, are not offered."""
        got = jump_budget(self.cfg, self.bible, self.profile, self.slot)
        rows = cm.rows
        if got is None or not rows:
            return []
        cap, trigger, target = got
        rule = self.bible.tolerance("jump_excess") or {}
        jumps = [i for i, r in enumerate(rows) if len(r.cols) >= 2]
        notes = max(1, cm.n_steps)
        if 100.0 * len(jumps) / notes <= trigger + 1e-9:
            return []
        need = jumps_to_demote(len(jumps), notes, target)
        accents = self._accent_ticks()
        fast = float(self.cfg["gates"]["hazard"].get("fast_s", 0.2))
        chain = int(rule.get("chain_ticks", TPB))
        trouble: set = set()                                   # rows of jumps caught in a fault at speed
        an = cm.analysis
        if an is not None:
            for e in an.events:
                if e.kind == "jump_jack":
                    trouble.add(e.row if len(rows[e.row].cols) >= 2 else e.row - 1)
                elif e.kind == "jump_flip" and e.dt_s < fast:
                    trouble.add(e.row)
        motif_spans = [(int(o), int(o) + int(mo.get("bars", 1)) * TPM)
                       for mo in self.song.map.get("motifs") or [] for o in mo.get("occurrences") or []]
        scored = []
        for i in jumps:
            r = rows[i]
            if len(r.cols) != 2 or r.held or r.starts_long or any(n.type != "tap" for n in r.notes):
                continue
            t = r.tick
            p = 1.0 - min(1.0, self.song.onset_strength(t))            # a weak sound, or none
            p += 0.0 if t % TPM == 0 else (0.25 if t % TPB == 0 else 0.75)
            if t in accents:
                p -= 1.0 + accents[t]                                  # the song asks for this one
            in_chain = i > 0 and len(rows[i - 1].cols) >= 2 and t - rows[i - 1].tick <= chain
            if in_chain and not any(a <= t < b for a, b in motif_spans):
                p += 0.75
            if i in trouble:
                p += 3.0
            scored.append((p, -t, i))
        scored.sort(reverse=True)
        spare = max(int(rule.get("spare_min", 2)), int(need * float(rule.get("spare_share", 0.5))))
        weight = float(rule.get("weight", 0.3))
        out = []
        for rank, (p, _, i) in enumerate(scored[:need + spare]):
            # raw falls with rank, so the cue sheet takes them in this order; all weigh about the same
            raw = weight * (1.0 - 0.25 * rank / max(1, need + spare))
            out.append(_cue("jump_excess", rows[i].tick, rows[i].tick + 1, raw, 1.0, detector="chart_map",
                            data={"cap": cap, "target": target, "priority": round(p, 3), "needed": need,
                                  "in_fault": i in trouble}))
        return out

    def _outro_stumbles(self, cm: ChartMap) -> list:
        """Two or three quick notes on their own in the chart's last measures, where the music is
        winding down and no drum fill plays under them."""
        rule = self.bible.tolerance("outro_stumble") or {}
        rows = cm.rows
        if not rule or len(rows) < 3:
            return []
        gap = int(rule.get("max_gap_ticks", SIXTEENTH))
        alone = int(rule.get("alone_ticks", 2 * SIXTEENTH))
        lo_n, hi_n = int(rule.get("min_rows", 2)), int(rule.get("max_rows", 3))
        max_energy = float(rule.get("max_energy", 1.0))
        zone = rows[-1].tick - int(float(rule.get("measures", 2)) * TPM)
        fills = self.song.map.get("fills") or []
        out = []
        n = len(rows)
        i = bisect_left(cm.row_ticks, zone)
        while i < n:
            j = i
            while j + 1 < n and rows[j + 1].tick - rows[j].tick <= gap:
                j += 1
            run = rows[i:j + 1]
            a, b = run[0].tick, run[-1].tick
            if lo_n <= len(run) <= hi_n \
                    and (i == 0 or a - rows[i - 1].tick >= alone) and (j == n - 1 or rows[j + 1].tick - b >= alone) \
                    and not any(r.held or r.starts_long for r in run) \
                    and self.song.energy_at(a) <= max_energy \
                    and not any(int(f["start_tick"]) <= b and int(f.get("target_tick", f.get("end_tick", f["start_tick"]))) >= a
                                for f in fills):
                out.append(_cue("outro_stumble", a, b + 1, float(rule.get("weight", 0.5)), 1.0, detector="chart_map",
                                data={"ticks": [r.tick for r in run], "gap": gap}))
            i = j + 1
        return out

    def _intro_islands(self, cm: ChartMap) -> list:
        """A few steps at the very start, then seconds of nothing before the chart begins."""
        rule = self.bible.tolerance("intro_island") or {}
        out = []
        for isl in cm.intro_islands(rule, clean=True):
            out.append(_cue("intro_island", isl["start_tick"], isl["end_tick"], float(rule.get("weight", 3.0)), 1.0,
                            detector="chart_map", data={"ticks": list(isl["ticks"]), "gap_s": isl["gap_s"]}))
        return out

    def _oversteps(self, cm: ChartMap) -> list:
        """Steps with no sound behind them. Only called when the section's other steps do line up
        with onsets, so a section the detectors could not hear is left alone."""
        song = self.song
        out = []
        if not song.has_onsets:
            return out
        min_share = float(self.opt("overstep_min_section_alignment", 0.6))
        far = float(self.opt("overstep_far_factor", 2.0)) * song.align_tol_s
        spare_pitched = bool(self.opt("overstep_spare_pitched", True))
        for si in range(len(song.sections)):
            idx = cm.sec_rows[si]
            if len(idx) < 6:
                continue
            share = sum(1 for ri in idx if cm.row_aligned(ri)) / len(idx)
            if share < min_share:
                continue
            for ri in idx:
                if cm.row_aligned(ri):
                    continue
                r = cm.rows[ri]
                d = song.nearest_onset(r.time_s)
                gap = abs(d) if d is not None else 9.0
                if gap < far or any(n.type in LONG_TYPES for n in r.notes):
                    continue
                if spare_pitched and song.on_pitched(r.time_s):
                    continue                       # on a sung or played note: the chart is following the lead
                on_beat = r.tick % TPB == 0
                raw = min(1.0, gap / 0.25) * (0.5 if on_beat else 1.0)
                conf = share * (0.6 if on_beat else 1.0)
                out.append(_cue("overstep", r.tick, r.tick + 1, raw, conf, detector="onsets",
                                data={"on_beat": on_beat, "gap_s": round(gap, 4)}))
        return out

    def _blandness(self, cm: ChartMap) -> list:
        """Windows where one short panel figure keeps coming round."""
        tol = self.bible.tolerance("blandness") or {}
        n = int(tol.get("ngram", 4))
        max_share = float(tol.get("max_repeat_share", 0.5))
        win_bars = int(tol.get("window_bars", 4))
        out = []
        rows = cm.rows
        total_bars = self.song.n_ticks // TPM
        for b0 in range(0, total_bars, win_bars):
            a, b = b0 * TPM, (b0 + win_bars) * TPM
            lo, hi = bisect_left(cm.row_ticks, a), bisect_left(cm.row_ticks, b)
            seq = [rows[i].cols for i in range(lo, hi)]
            if len(seq) < 2 * n + 2:
                continue
            g, where = top_figure(seq, n)
            share = len(where) * n / len(seq)
            if len(where) >= 3 and share >= max_share:
                out.append(_cue("blandness", a, b, share, 1.0, detector="chart_map",
                                data={"rows": [lo + i for i in where], "n": n, "figure": [list(c) for c in g]}))
        return out

    # ---- finishing ------------------------------------------------------------------------ #
    def finish(self, cues: list, cm: ChartMap, start_index: int = 0) -> list:
        """Rank, attach candidates, mark each cue expressed, unmet or skipped, and order them."""
        by_type: dict = {}
        for c in cues:
            by_type.setdefault(c["type"], []).append(c)
        for ctype, group in by_type.items():
            order = sorted(range(len(group)), key=lambda i: (group[i]["raw"], -group[i]["start_tick"]))
            for rank, i in enumerate(order):
                group[i]["strength"] = round(0.75 if len(group) == 1 else rank / (len(group) - 1), 4)
        passes = self.cfg["passes"]
        gates = self.cfg["gates"]
        conf_gate = gates["confidence"]["state"] == "on"
        floor = float(self.opt("strength_floor", 0.0))
        exempt = set(self.c.get("no_strength_floor", CHART_DERIVED))
        for c in cues:
            c["section"] = self.song.section(c["start_tick"])["id"]
            cands = list(self.table.get(c["type"]) or _FALLBACK.get(c["type"], []))
            # a repair names the fault it removes (an anti-pattern, denied by definition): not filtered
            c["candidates"] = cands if c["type"] in REPAIR_CUES else [
                b for b in cands if b not in self.bible.entries
                or self.bible.rule(b, self.profile, self.slot) != "deny"]
            state = passes[c["pass"]]["state"]
            if state == "off":
                c["status"], c["reason"] = "skipped", "pass off"
            elif not c["candidates"]:
                c["status"], c["reason"] = "skipped", "profile disallows it at this difficulty"
            elif conf_gate and c["type"] not in CHART_DERIVED and c["confidence"] < confidence_floor(self.cfg, c):
                c["status"], c["reason"] = "skipped", "confidence under the floor"
            elif c["strength"] < floor and c["type"] not in exempt:
                c["status"], c["reason"] = "skipped", f"under the strength floor for {self.slot}"
            elif is_expressed(c, cm, self.bible):
                c["status"], c["reason"] = "expressed", None
            else:
                c["status"], c["reason"] = "unmet", None
        cues.sort(key=lambda c: (-c["strength"] * c["confidence"], c["start_tick"], c["type"]))
        for c in cues:
            if not c["id"]:
                c["id"] = f"C{start_index + self._n:04d}"
                self._n += 1
        return cues


def unavailable(cfg: dict, songmap: dict) -> dict:
    """cue type -> why no cue of that type can exist in this run (a detector is off or failed)."""
    states = cfg["detectors"]
    failed = {f["detector"] for f in (songmap.get("meta", {}).get("failures") or [])}
    out = {}
    for ctype, dets in CUE_DETECTORS.items():
        bad = [d for d in dets if states.get(d, {}).get("state", "on") != "on" or d in failed]
        if bad:
            out[ctype] = "detector " + ", ".join(bad) + (" failed" if set(bad) & failed else " not on")
    return out
