"""metrics.py — the Bible metrics of one chart (design: CLI `measure`; Report "before and after
values for every Bible metric"; Evaluation).

One flat dictionary of numbers per chart. The same function measures the base chart, the polished
chart and any chart handed to `measure`, so before-and-after tables always compare like with like.
Metrics that need the song (alignment, rests, density against energy, consistency, coverage) are
present only when a song map is given.
"""
from __future__ import annotations

from .chartmap import ChartMap, SongIndex, estimate_meter, fast_jack_runs, intro_islands, stray_snaps
from .config import ambiguity_for
from .cues import stray_rule, top_figure
from .footmodel import analyze
from .model import MINE, TPM, snap_of

FLOW_EVENTS = ("crossover", "candle", "jack", "footswitch", "footswitch_marked", "sideswitch",
               "sideswitch_marked", "doublestep", "doublestep_marked", "spin", "facing_away", "jump_flip",
               "jump_crossed", "jump_jack", "bracket", "hand", "quad", "chordjack", "trill_one_hand")


def repeated_figure_share(chart, n: int = 4, window_bars: int = 4) -> float:
    """How much of the chart is one short panel figure coming round again: the mean, over 4-bar
    windows, of the share of rows the window's most repeated n-row figure covers (0 when it
    occurs fewer than 3 times)."""
    rows = chart.rows()
    if not rows:
        return 0.0
    by_win: dict = {}
    for r in rows:
        by_win.setdefault(r.tick // (window_bars * TPM), []).append(r.cols)
    vals = []
    for seq in by_win.values():
        if len(seq) < 2 * n + 2:
            continue
        _, where = top_figure(seq, n)
        vals.append(len(where) * n / len(seq) if len(where) >= 3 else 0.0)
    return sum(vals) / len(vals) if vals else 0.0


def bible_metrics(chart, model, cfg: dict, bible=None, songmap: dict | None = None, analysis=None,
                  song: SongIndex | None = None, profile: str | None = None) -> dict:
    rows = chart.rows()
    n_rows = max(1, len(rows))
    if analysis is None:
        analysis = analyze(chart, model, ambiguity_for(cfg, chart.slot if chart.slot != "edit" else "challenge"),
                           assign=True)
    if song is None:
        tol = bible.tolerance("onset_align") if bible is not None else None
        song = SongIndex(songmap or {}, chart.grid, chart.n_ticks, tol)
    cm = ChartMap(chart, song, analysis)
    out = dict(cm.counts())
    times = [r.time_s for r in rows]
    dur = max(1.0, times[-1] - times[0]) if rows else 1.0
    peak, j = 0.0, 0
    for i in range(len(times)):
        while j < len(times) and times[j] - times[i] < 4.0:
            j += 1
        peak = max(peak, (j - i) / 4.0)
    out["first_note_tick"] = rows[0].tick if rows else 0
    out["first_note_s"] = round(times[0], 3) if rows else 0.0
    out["rows_per_s_mean"] = round(len(rows) / dur, 3)
    out["rows_per_s_peak"] = round(peak, 3)
    out["meter_estimate"] = round(estimate_meter(chart), 3)
    snaps = {4: 0, 8: 0, 12: 0, 16: 0, 99: 0}
    for r in rows:
        s = snap_of(r.tick)
        snaps[s if s in snaps else 99] += 1
    for s, name in ((4, "share_4th"), (8, "share_8th"), (12, "share_12th"), (16, "share_16th"), (99, "share_finer")):
        out[name] = round(snaps[s] / n_rows, 4)
    out["jump_share"] = round(sum(1 for r in rows if len(r.cols) >= 2) / n_rows, 4)
    # a false start: rows stranded before the chart begins (the Bible's intro_island rule)
    rule = bible.tolerance("intro_island") if bible is not None else None
    islands = intro_islands(rows, rule)                    # the guard's reading: what no edit may add to
    out["intro_island_rows"] = sum(len(i["ticks"]) for i in islands)
    out["intro_gap_s"] = round(max((i["gap_s"] for i in islands), default=0.0), 2)
    out["false_start_rows"] = sum(len(i["ticks"]) for i in intro_islands(rows, rule, clean=True))   # what the rests pass clears
    out["hold_share"] = round(sum(1 for r in rows if r.starts_long) / n_rows, 4)
    # ---- flow --------------------------------------------------------------------------------
    out["flow_cost_per_row"] = round(analysis.cost / n_rows, 4)
    out["hard_faults"] = len(analysis.faults)
    # The two stumbles the foot model learned to read in v0.2.1, counted on their own, and the hard
    # faults without them (the count as v0.2 and earlier made it, for tables that span versions).
    hops = sum(1 for e in analysis.faults if e.kind == "doublestep" and e.row < len(rows) and rows[e.row].held)
    jjs = sum(1 for e in analysis.faults if e.kind == "jump_jack")
    out["hold_hops"] = hops
    out["jump_jacks"] = jjs
    out["hard_faults_old"] = len(analysis.faults) - hops - jjs
    out["ambiguous_rows"] = len(analysis.ambiguous)
    # One panel twice running, counted off the notes with no foot model in between: a single step on
    # the panel of the single step before it, with no mine on that panel between the two (a mine
    # marks a switch). `fast` is under the hazard gate's jack_min_s, `quick` under its jack_uncued_s.
    haz = cfg.get("gates", {}).get("hazard", {})
    fast_s, quick_s = float(haz.get("jack_min_s", 0.28)), float(haz.get("jack_uncued_s", 0.45))
    mines = sorted((n.tick, n.column) for n in chart.notes if n.type == MINE)
    fast = quick = 0
    for a, b in zip(rows, rows[1:]):
        if len(a.cols) == 1 and a.cols == b.cols and b.time_s - a.time_s < quick_s \
                and not any(a.tick < t <= b.tick and c == a.cols[0] for t, c in mines):
            quick += 1
            fast += b.time_s - a.time_s < fast_s
    out["fast_repeats"] = fast
    out["quick_repeats"] = quick
    # v0.3, the same way (off the notes, under jack_min_s): a single step and a jump that share a
    # panel, in either order; three or more single steps running on one panel; and the stray note
    # values of the Bible's stray_snap rule (a 12th or 24th outside any triplet figure, a 16th flam
    # alone in a sparse passage).
    pre = post = 0
    for a, b in zip(rows, rows[1:]):
        if b.time_s - a.time_s < fast_s:
            pre += len(a.cols) == 1 and len(b.cols) >= 2 and a.cols[0] in b.cols
            post += len(a.cols) >= 2 and len(b.cols) == 1 and b.cols[0] in a.cols
    out["pre_jump_jacks"] = pre
    out["post_jump_jacks"] = post
    out["triple_jacks"] = sum(1 for run in fast_jack_runs(rows, fast_s) if len(run) >= 3)
    if bible is not None:
        strays = stray_snaps(rows, song, stray_rule(cfg, bible, measure=True))
        out["stray_snaps"] = len(strays)
        out["stray_flams"] = sum(1 for s in strays if s["kind"] == "flam")
    counts = analysis.counts()
    for kind in FLOW_EVENTS:
        if kind in counts or model.kind == ("hands" if kind in ("chordjack", "trill_one_hand") else "feet"):
            out[f"per100_{kind}"] = round(100.0 * counts.get(kind, 0) / n_rows, 3)
    if model.kind == "feet":
        feet = cm.feet_share()
        out["left_foot_share"] = round(feet["left_steps"], 4)
        out["left_hold_share"] = round(feet["left_holds"], 4)
        out["facing_changes"] = len(cm.facing_changes())
    # ---- sameness ----------------------------------------------------------------------------
    out["pattern_variety"] = round(cm.variety(int(cfg.get("limits", {}).get("variety_ngram", 3))), 4)
    out["repeated_figure_share"] = round(repeated_figure_share(chart), 4)
    # ---- against the song --------------------------------------------------------------------
    if songmap:
        out["onset_alignment"] = round(cm.onset_alignment(), 4)
        out["density_energy_match"] = round(cm.density_energy_match(), 4)
        out["rest_alignment"] = round(cm.rest_alignment(), 4)
        out["section_consistency"] = round(cm.consistency(), 4)
    # ---- Bible pattern counts ----------------------------------------------------------------
    if bible is not None:
        try:
            from . import patterns
            ctx = patterns.PatternContext(chart, analysis, bible, songmap, profile or cfg.get("profile", "sm_casual"))
            for bid, found in sorted(patterns.detect_all(ctx).items()):
                out[f"n_{bid}"] = len(found)
        except Exception as e:                                   # counting is reported, never fatal
            out["pattern_count_error"] = f"{type(e).__name__}: {e}"
    return out


def chartmap_dump(run_or_cm, analysis=None) -> dict:
    """The chart map as plain data (chartmap.json)."""
    cm = run_or_cm
    an = analysis if analysis is not None else cm.analysis
    song = cm.song
    secs = []
    for i, s in enumerate(song.sections):
        band, share = cm.followed_layer(i)
        secs.append({"id": s["id"], "start_tick": s["start_tick"], "end_tick": s["end_tick"],
                     "label": s.get("label"), "repeats": s.get("repeats"),
                     "energy": round(float(s.get("energy", 0.5) or 0.0), 4),
                     "rows": len(cm.sec_rows[i]), "rows_per_beat": round(cm.section_density(i), 4),
                     "followed_layer": band, "followed_share": round(share, 4),
                     "bar_signatures": cm.section_signature(i)})
    out = {"counts": cm.counts(), "sections": secs, "meter_estimate": round(estimate_meter(cm.chart), 3),
           "onset_alignment": round(cm.onset_alignment(), 4), "rest_alignment": round(cm.rest_alignment(), 4),
           "density_energy_match": round(cm.density_energy_match(), 4),
           "section_consistency": round(cm.consistency(), 4), "pattern_variety": round(cm.variety(), 4)}
    if an is not None:
        out["flow"] = {"model": an.model, "cost": round(an.cost, 3), "events": an.counts(),
                       "hard_faults": [{"tick": e.tick, "kind": e.kind, "foot": e.foot} for e in an.faults],
                       "ambiguous_ticks": [cm.rows[i].tick for i in an.ambiguous if i < len(cm.rows)]}
        if an.facing:
            out["facing_changes"] = cm.facing_changes()
            out["feet"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in cm.feet_share().items()}
    return out
