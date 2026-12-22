"""bench.py — the polisher over many songs (design: Evaluation / Corpus; CLI `bench`).

Polishes every song folder under a root with one config, writes nothing into those folders, and
reports the Bible metrics before and after per difficulty, what each pass did, how long it took, and
whether any chart broke a hard constraint or had to fall back to its base chart. With `--reference`
it measures a second set of charts (human-made ones, say) with the same yardsticks, so "after" can
be read against them.
"""
from __future__ import annotations

import copy
import csv
import json
import statistics
import time
from pathlib import Path

from . import config as config_mod, pipeline, simio

SLOT_ORDER = ("beginner", "easy", "medium", "hard", "challenge")
#: the columns of the summary table: (metric, label, digits)
SHOWN = (("cue_coverage", "cues expressed", 3), ("notes", "notes", 0), ("rows_per_s_mean", "steps/s", 2),
         ("meter_estimate", "meter est.", 2), ("jumps_per100", "jumps /100", 1), ("holds_per100", "holds /100", 1),
         ("mines_per100", "mines /100", 1), ("share_4th", "4ths", 3), ("share_8th", "8ths", 3),
         ("share_16th", "16ths", 3), ("n_syncopation_per100", "off-beat /100", 1),
         ("flow_cost_per_row", "flow cost/row", 3), ("hard_faults", "hard faults", 2),
         ("ambiguous_rows", "unclear rows", 2), ("per100_crossover", "crossovers /100", 2),
         ("per100_jack", "jacks /100", 2), ("pattern_variety", "variety", 3),
         ("repeated_figure_share", "repeated figures", 3), ("onset_alignment", "on a sound", 3),
         ("density_energy_match", "density~energy", 3), ("section_consistency", "repeat consistency", 3),
         ("cue_coverage_v01", "cues expr. (v0.1)", 3), ("intro_island_rows", "island rows", 2),
         ("false_start_rows", "false-start rows", 2), ("hard_faults_old", "hard faults (v0.2 count)", 2),
         ("hold_hops", "hops under a hold", 2), ("jump_jacks", "jump into jack", 2),
         ("fast_repeats", "one panel twice <0.28 s", 2), ("quick_repeats", "one panel twice <0.45 s", 2),
         ("pre_jump_jacks", "step then jump on it <0.28 s", 2), ("post_jump_jacks", "jump then step on it <0.28 s", 2),
         ("triple_jacks", "3+ on one panel <0.28 s", 2), ("stray_snaps", "stray note values", 2),
         ("jump_rows_per100rows", "jump rows /100 rows", 1))

#: The v0.1 cue sheet's strength floors. "cues expr. (v0.1)" reads every chart against that sheet, so
#: a number from this version can be set beside the v0.1 report's (the v0.2 sheet leaves weak cues out,
#: which by itself moves the share).
V01_FLOORS = {"beginner": 0.75, "easy": 0.6, "medium": 0.4, "hard": 0.2, "challenge": 0.0}


def per100(m: dict) -> dict:
    """Counts as rates per 100 notes, added to a metrics dict (so charts of any length compare)."""
    n = max(1, int(m.get("notes", 0) or 0))
    out = dict(m)
    out["jumps_per100"] = 100.0 * (m.get("jumps", 0) or 0) / n
    out["jump_rows_per100rows"] = 100.0 * float(m.get("jump_share", 0.0) or 0.0)
    out["holds_per100"] = 100.0 * ((m.get("holds", 0) or 0) + (m.get("rolls", 0) or 0)) / n
    out["mines_per100"] = 100.0 * (m.get("mines", 0) or 0) / n
    for k, v in m.items():
        if k.startswith("n_") and isinstance(v, (int, float)):
            out[k + "_per100"] = 100.0 * v / n
    return out


def song_folders(root, keys=None, limit=None) -> list:
    root = Path(root)
    if simio.find_simfile(root) is not None:
        return [root]
    want = {k.strip() for k in keys} if keys else None
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if want is not None and not any(d.name.startswith(k) for k in want):
            continue
        if simio.find_simfile(d) is not None:
            out.append(d)
    return out[:limit] if limit else out


def _one(job: tuple) -> list:
    folder, kw, difficulty, cache_dir = job
    t0 = time.perf_counter()
    try:
        cfg = config_mod.resolve(**kw)
        res = pipeline.polish(None, folder, cfg, folder, difficulty, cache_dir=cache_dir, write=False)
    except Exception as e:                                 # noqa: BLE001 - one bad song is a row, not a crash
        return [{"song": Path(folder).name, "slot": "", "error": f"{type(e).__name__}: {e}"}]
    rows = []
    old_sheet = copy.deepcopy(cfg)
    old_sheet["cues"]["strength_floor"] = dict(V01_FLOORS)
    for c in res["charts"]:
        live = res["live"][c["slot"]]
        before = per100(c["metrics_before"])
        after = per100(c["metrics_after"])
        # one yardstick for both sides: the whole cue sheet (the chart's own problems included),
        # read fresh off each chart
        for side, chart in ((before, live["base"]), (after, live["polished"])):
            side["cue_coverage"] = pipeline.expressed_share(chart, live["songmap"], cfg).get("all", 0.0)
            side["cue_coverage_v01"] = pipeline.expressed_share(chart, live["songmap"], old_sheet).get("all", 0.0)
        rows.append({
            "song": Path(folder).name, "slot": c["slot"], "meter": c["meter"], "error": "", "status": c["status"],
            "edits_accepted": c["edits_accepted"], "edits_proposed": c["edits_proposed"],
            "score_before": c["score_before"], "score_after": c["score_after"], "rounds": c["rounds"],
            "seconds": c["seconds"], "fell_back": bool(c["hard_check"].get("fell_back_to_base")),
            "edits_taken_back": int(c["hard_check"].get("edits_reverted", 0) or 0),
            "problems": c["hard_check"].get("problems_found", []),
            "passes": {p: st["accepted"] for p, st in c["pass_stats"].items() if st.get("accepted")},
            "stop_reason": c.get("stop_reason", ""),
            "round_edits": [int(r.get("accepted", 0)) for r in c.get("round_stats", [])],
            "cues": c["cue_counts"], "before": before, "after": after,
        })
    if rows:
        rows[0]["song_seconds"] = round(time.perf_counter() - t0, 3)
    return rows


def _reference(root, cfg, keys=None, limit=None) -> list:
    rows = []
    for folder in song_folders(root, keys, limit):
        try:
            got = pipeline.measure(folder, cfg)
        except Exception:                                  # noqa: BLE001
            continue
        for slot, m in got.items():
            rows.append({"song": folder.name, "slot": slot.split("#")[0], "after": per100(m)})
    return rows


def _mean(values) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return statistics.fmean(vals) if vals else None


def summarise(rows: list, reference: list | None = None) -> dict:
    ok = [r for r in rows if not r.get("error")]
    out = {"songs": len({r["song"] for r in rows}), "charts": len(ok),
           "errors": [f"{r['song']}: {r['error']}" for r in rows if r.get("error")],
           "changed": sum(1 for r in ok if r["status"] == "polished"),
           "fell_back": sum(1 for r in ok if r["fell_back"]),
           "edits_taken_back": sum(r["edits_taken_back"] for r in ok),
           "more_hard_faults": sum(1 for r in ok if r["after"]["hard_faults"] > r["before"]["hard_faults"]),
           "score_down": sum(1 for r in ok if r["score_after"] < r["score_before"] - 1e-9),
           "seconds_per_chart": _mean(r["seconds"] for r in ok),
           "seconds_per_song": _mean(r.get("song_seconds") for r in ok if r.get("song_seconds")),
           "slots": {}, "passes": {}, "stopped": {}, "round_edits": []}
    for r in ok:
        why = r.get("stop_reason") or "?"
        out["stopped"][why] = out["stopped"].get(why, 0) + 1
        for k, n in enumerate(r.get("round_edits") or []):
            while len(out["round_edits"]) <= k:
                out["round_edits"].append(0)
            out["round_edits"][k] += n
    for slot in SLOT_ORDER:
        mine = [r for r in ok if r["slot"] == slot]
        if not mine:
            continue
        ref = [r for r in (reference or []) if r["slot"] == slot]
        block = {"charts": len(mine), "reference_charts": len(ref),
                 "edits_accepted": _mean(r["edits_accepted"] for r in mine),
                 "score_before": _mean(r["score_before"] for r in mine),
                 "score_after": _mean(r["score_after"] for r in mine), "metrics": {}}
        for key, _label, _d in SHOWN:
            block["metrics"][key] = {"before": _mean(r["before"].get(key) for r in mine),
                                     "after": _mean(r["after"].get(key) for r in mine),
                                     "reference": _mean(r["after"].get(key) for r in ref) if ref else None}
        out["slots"][slot] = block
    for r in ok:
        for pid, n in r["passes"].items():
            st = out["passes"].setdefault(pid, {"edits": 0, "charts": 0})
            st["edits"] += n
            st["charts"] += 1
    return out


def table(summary: dict) -> str:
    lines = [f"{summary['charts']} charts of {summary['songs']} songs: {summary['changed']} changed, "
             f"{summary['fell_back']} fell back to the base chart, {summary['edits_taken_back']} edits taken back by "
             f"the final check, {summary['more_hard_faults']} with more hard faults than before, "
             f"{summary['score_down']} with a lower score, {len(summary['errors'])} errors; "
             f"{summary['seconds_per_chart'] or 0:.2f} s a chart"]
    for slot, b in summary["slots"].items():
        ref = f", {b['reference_charts']} reference charts" if b["reference_charts"] else ""
        lines.append(f"\n{slot} ({b['charts']} charts{ref}): {b['edits_accepted']:.1f} edits a chart, "
                     f"score {b['score_before']:.3f} -> {b['score_after']:.3f}")
        lines.append(f"  {'':20s} {'before':>9s} {'after':>9s} {'reference':>10s}")
        for key, label, d in SHOWN:
            m = b["metrics"][key]
            if m["before"] is None:
                continue
            r = f"{m['reference']:10.{d}f}" if m["reference"] is not None else f"{'':10s}"
            lines.append(f"  {label:20s} {m['before']:9.{d}f} {m['after']:9.{d}f} {r}")
    if summary.get("stopped"):
        lines.append("\nthe loop stopped: " + ", ".join(f"{n} x {why}" for why, n in sorted(summary["stopped"].items()))
                     + "; edits accepted in rounds 1, 2, 3...: " + " / ".join(str(n) for n in summary["round_edits"]))
    if summary["passes"]:
        lines.append("\nedits kept, by pass: " + ", ".join(
            f"{p} {st['edits']} ({st['charts']} charts)" for p, st in sorted(summary["passes"].items())))
    return "\n".join(lines)


def run(root, out_dir, base: dict | None = None, difficulty="all", cache_dir=None, workers: int = 2, keys=None,
        limit=None, reference=None, reference_keys=None, log=None, progress=None) -> dict:
    base = {k: v for k, v in (base or {}).items() if v not in (None, [], ())}
    say = log or (lambda line: None)
    tell = progress or (lambda step, fraction: None)
    cfg = config_mod.resolve(**base)                       # fails here, before any work, on a bad config
    folders = song_folders(root, keys, limit)
    if not folders:
        raise pipeline.PolishError(f"no song folders with a simfile under {root}")
    jobs = [(str(f), base, difficulty, cache_dir) for f in folders]
    rows: list = []
    t0 = time.perf_counter()
    if workers and workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(int(workers)) as pool:
            for i, got in enumerate(pool.imap(_one, jobs)):
                rows.extend(got)
                tell(Path(jobs[i][0]).name, (i + 1) / len(jobs))
    else:
        for i, job in enumerate(jobs):
            rows.extend(_one(job))
            tell(Path(job[0]).name, (i + 1) / len(jobs))
    ref_rows = _reference(reference, cfg, reference_keys) if reference else None
    summary = summarise(rows, ref_rows)
    summary.update(profile=cfg["profile"], config_digest=config_mod.digest(cfg), root=str(root),
                   reference=str(reference) if reference else None, wall_seconds=round(time.perf_counter() - t0, 1))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    cols = ["song", "slot", "meter", "status", "edits_accepted", "edits_proposed", "score_before", "score_after",
            "seconds", "fell_back", "edits_taken_back", "error"]
    with open(out_dir / "bench.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols + [f"{k}_{side}" for k, _l, _d in SHOWN for side in ("before", "after")])
        for r in rows:
            w.writerow([r.get(c, "") for c in cols] + [
                "" if r.get("error") else r[side].get(k, "") for k, _l, _d in SHOWN for side in ("before", "after")])
    text = table(summary)
    (out_dir / "bench.txt").write_text(text + "\n", encoding="utf-8")
    say(text)
    return summary
