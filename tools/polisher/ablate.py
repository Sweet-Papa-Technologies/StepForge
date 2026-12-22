"""ablate.py — which parts earn their place (design: Evaluation / Ablation; CLI `ablate`).

Runs the full default config, then the same song with each pass off, each detector off, each gate
off, each other profile and each model backend, and writes one table per difficulty: config
against the Bible metrics, plus edit counts and run time. A pass whose removal changes nothing
measurable is a candidate to cut or rework. Nothing but the table is written; the audio analysis is
cached, so every variant after the first costs only the loop.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path

from . import config as config_mod, pipeline
from .engine import model_for
from .metrics import bible_metrics

KEY_METRICS = ("cue_coverage", "onset_alignment", "density_energy_match", "rest_alignment", "section_consistency",
               "pattern_variety", "repeated_figure_share", "flow_cost_per_row", "hard_faults", "ambiguous_rows",
               "notes", "jumps", "holds", "meter_estimate")
GROUPS = ("passes", "detectors", "profiles", "backends", "gates")


def variants(groups: list, base: dict) -> list:
    """[(name, group, overrides)] where overrides are keyword changes to `config.resolve`."""
    for g in groups:
        if g not in GROUPS:
            raise config_mod.ConfigError(f"--matrix: unknown group {g!r} (one of {', '.join(GROUPS)})")
    full = config_mod.resolve(**base)
    out = [("full", "base", {}), ("passthrough", "base", {"preset": "passthrough"}),
           ("subtractive_only", "base", {"preset": "subtractive_only"})]
    sets = list(base.get("sets") or [])
    if "passes" in groups:
        for pid, block in full["passes"].items():
            if block["state"] == "on":
                out.append((f"no {pid}", "passes", {"sets": sets + [f"pass.{pid}.state=off"]}))
    if "detectors" in groups:
        for did, block in full["detectors"].items():
            if block["state"] == "on" and did != "grid":
                out.append((f"no {did}", "detectors", {"sets": sets + [f"detector.{did}.state=off"]}))
    if "gates" in groups:
        for gid, block in full["gates"].items():
            if block["state"] == "on":
                out.append((f"no gate {gid}", "gates", {"sets": sets + [f"gate.{gid}.state=off"]}))
    if "profiles" in groups:
        for prof in config_mod.PROFILES:
            if prof != full["profile"]:
                out.append((f"profile {prof}", "profiles", {"profile": prof}))
    if "backends" in groups:
        out.append(("backend stems", "backends", {"backend": "stems"}))
        out.append(("backend notes", "backends", {"backend": "notes"}))
        out.append(("backend model", "backends", {"backend": "model"}))
    return out


def run_matrix(audio, simfile, out_dir, groups=("passes", "detectors", "profiles"), base: dict | None = None,
               difficulty="all", cache_dir=None, log=None, progress=None, cancel=None) -> dict:
    base = {k: v for k, v in (base or {}).items() if v not in (None, [], ())}
    say = log or (lambda line: None)
    tell = progress or (lambda step, fraction: None)
    todo = variants(list(groups), base)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    title = ""
    # One ruler for every row: the base config, its footing model and the full run's song map. A variant
    # with a detector off hears less, and a profile reads the pad differently; measured by their own
    # lights their numbers would not compare with the full run's.
    yard = config_mod.resolve(**base)
    yard_bible = pipeline.load_bible_for(yard)
    full_maps: dict = {}
    for i, (name, group, over) in enumerate(todo):
        if cancel and cancel():
            raise pipeline.Cancelled()
        tell(name, i / len(todo))
        try:
            cfg = config_mod.resolve(**{**base, **over})
            res = pipeline.polish(audio, simfile, cfg, out_dir, difficulty, cache_dir=cache_dir, cancel=cancel,
                                  write=False, log=None)
        except pipeline.Cancelled:
            raise
        except Exception as e:                       # a variant that cannot run is a row, not a crash
            say(f"ablate: {name}: {type(e).__name__}: {e}")
            rows.append({"variant": name, "group": group, "slot": "", "error": f"{type(e).__name__}: {e}"})
            continue
        title = res["song"]["title"]
        for c in res["charts"]:
            got = res["live"][c["slot"]]
            if name == "full":
                full_maps[c["slot"]] = got["songmap"]
            heard = full_maps.get(c["slot"], got["songmap"])
            share = pipeline.expressed_share(got["polished"], heard, yard, yard_bible)
            slot = c["slot"] if c["slot"] != "edit" else "challenge"
            view = yard_bible.for_slot(slot) if isinstance(yard_bible, config_mod.BibleView) else yard_bible
            ruled = bible_metrics(got["polished"], model_for(yard, yard_bible, slot), yard, view, heard,
                                  profile=yard["profile"])
            rows.append({"variant": name, "group": group, "slot": c["slot"], "error": "",
                         "edits_accepted": c["edits_accepted"], "edits_proposed": c["edits_proposed"],
                         "score": c["score_after"], "seconds": c["seconds"], "unsafe": res["unsafe"],
                         **ruled,
                         "cue_coverage": share.get("all", 0.0), "expressed": share,
                         "chart_sig": hashlib.sha1(repr(sorted(got["polished"].keys())).encode()).hexdigest()[:12]})
        say(f"ablate: {name}: " + ", ".join(f"{c['slot']} {c['edits_accepted']} edits" for c in res["charts"]))
    full = {r["slot"]: r for r in rows if r["variant"] == "full"}
    for r in rows:
        ref = full.get(r["slot"])
        if ref is None or r.get("error"):
            continue
        r["changed_vs_full"] = sum(1 for k in KEY_METRICS + ("edits_accepted",)
                                   if isinstance(r.get(k), (int, float)) and isinstance(ref.get(k), (int, float))
                                   and abs(r[k] - ref[k]) > 1e-9)
        r["same_chart_as_full"] = r.get("chart_sig") == ref.get("chart_sig")
    (out_dir / "ablation.json").write_text(json.dumps({"song": title, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    cols = ["variant", "group", "slot", "edits_accepted", "edits_proposed", "score", "seconds", "changed_vs_full",
            *KEY_METRICS, "error"]
    with open(out_dir / "ablation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    table = out_dir / "ablation.html"
    table.write_text(_html(title, rows, full), encoding="utf-8")
    tell("done", 1.0)
    return {"rows": rows, "table": str(table)}


def _set_job(job: tuple) -> list:
    folder, out_dir, groups, base, difficulty, cache_dir = job
    try:
        got = run_matrix(None, folder, out_dir, groups, base, difficulty, cache_dir=cache_dir)
    except Exception as e:                                  # noqa: BLE001 - one bad song is a row
        return [{"song": Path(folder).name, "variant": "full", "group": "base", "slot": "",
                 "error": f"{type(e).__name__}: {e}"}]
    return [{**r, "song": Path(folder).name} for r in got["rows"]]


def run_set(root, songs: list, out_dir, groups=("passes", "detectors", "profiles"), base: dict | None = None,
            cache_dir=None, workers: int = 2, log=None, progress=None) -> dict:
    """The ablation over several songs: `songs` is [(folder name or its start, difficulty)]. One table
    per song is written under `<out>/<song>/`, and one table for the set: per variant, how many
    charts came out different from the full run and the mean change in each metric."""
    say = log or (lambda line: None)
    tell = progress or (lambda step, fraction: None)
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in (base or {}).items() if v not in (None, [], ())}
    config_mod.resolve(**base)
    jobs = []
    for name, difficulty in songs:
        hits = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(name))
        if len(hits) != 1:
            raise pipeline.PolishError(f"{name}: {len(hits)} song folders under {root} start with it")
        jobs.append((str(hits[0]), str(out_dir / hits[0].name), tuple(groups), base, difficulty or "all", cache_dir))
    rows: list = []
    if workers and workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(int(workers)) as pool:
            for i, got in enumerate(pool.imap(_set_job, jobs)):
                rows.extend(got)
                tell(Path(jobs[i][0]).name, (i + 1) / len(jobs))
    else:
        for i, job in enumerate(jobs):
            rows.extend(_set_job(job))
            tell(Path(job[0]).name, (i + 1) / len(jobs))
    full = {(r["song"], r["slot"]): r for r in rows if r["variant"] == "full" and not r.get("error")}
    table, order = {}, []
    for r in rows:
        if r.get("error") or (r["song"], r["slot"]) not in full:
            continue
        ref = full[(r["song"], r["slot"])]
        t = table.get(r["variant"])
        if t is None:
            t = table[r["variant"]] = {"variant": r["variant"], "group": r["group"], "charts": 0, "charts_changed": 0,
                                       "edits": 0.0, "seconds": 0.0, "delta": {k: 0.0 for k in KEY_METRICS + ("score",)}}
            order.append(r["variant"])
        t["charts"] += 1
        t["edits"] += r["edits_accepted"]
        t["seconds"] += r["seconds"]
        for k in KEY_METRICS + ("score",):
            if isinstance(r.get(k), (int, float)) and isinstance(ref.get(k), (int, float)):
                t["delta"][k] += r[k] - ref[k]
        t["charts_changed"] += int(r.get("chart_sig") != ref.get("chart_sig"))      # the chart itself, not its score
    out_rows = []
    for name in order:
        t = table[name]
        n = max(1, t["charts"])
        out_rows.append({"variant": name, "group": t["group"], "charts": t["charts"],
                         "charts_changed": t["charts_changed"], "edits": round(t["edits"] / n, 2),
                         "seconds": round(t["seconds"] / n, 3),
                         **{k: round(v / n, 4) for k, v in t["delta"].items()}})
    errors = [f"{r['song']}: {r['error']}" for r in rows if r.get("error")]
    (out_dir / "ablation_set.json").write_text(json.dumps({"rows": out_rows, "errors": errors, "songs": len(jobs)},
                                                          indent=1) + "\n", encoding="utf-8")
    cols = ["variant", "group", "charts", "charts_changed", "edits", "seconds", "score", *KEY_METRICS]
    with open(out_dir / "ablation_set.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    # the score is left out: a variant with a pass off scores against a shorter cue sheet, so its score
    # is not comparable with the full run's. `cue_coverage` is: every variant is measured on the full sheet.
    shown = ("cue_coverage", "section_consistency", "onset_alignment", "flow_cost_per_row", "hard_faults",
             "ambiguous_rows", "notes", "jumps", "holds", "meter_estimate")
    lines = [f"ablation over {len(jobs)} songs ({out_rows[0]['charts'] if out_rows else 0} charts): each row is the full "
             f"config with one thing changed; 'changed' counts charts that came out different from the full run; "
             f"the numbers are the mean change from the full run",
             f"{'variant':30s} {'changed':>8s} {'edits':>7s} " + " ".join(f"{k[:11]:>11s}" for k in shown)]
    for r in out_rows:
        lines.append(f"{r['variant'][:30]:30s} {r['charts_changed']:>4d}/{r['charts']:<3d} {r['edits']:7.1f} "
                     + " ".join(f"{r[k]:+11.3f}" for k in shown))
    text = "\n".join(lines)
    (out_dir / "ablation_set.txt").write_text(text + "\n", encoding="utf-8")
    say(text)
    for e in errors:
        say("error: " + e)
    return {"rows": out_rows, "errors": errors, "table": str(out_dir / "ablation_set.txt")}


def _html(title: str, rows: list, full: dict) -> str:
    from .report import CSS
    esc = html.escape
    shown = ("edits_accepted", "score", "seconds") + KEY_METRICS
    out = [f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
           f'initial-scale=1"><title>Ablation: {esc(title)}</title><style>{CSS}td.same{{color:var(--mute)}}</style></head><body><main>',
           f"<h1>Ablation: {esc(title)}</h1>",
           "<p>Each row is the full config with one thing changed. A cell is shown as its change from the full run "
           "(in colour) when it differs; a row with nothing changed marks a part that did no measurable work on this song.</p>"]
    for slot in dict.fromkeys(r["slot"] for r in rows if r["slot"]):
        ref = full.get(slot, {})
        out.append(f"<h2>{esc(slot.capitalize())}</h2><div class='scroll'><table><thead><tr><th>Variant</th><th>Group</th>"
                   + "".join(f'<th class="n">{esc(k)}</th>' for k in shown) + "</tr></thead><tbody>")
        for r in rows:
            if r["slot"] != slot:
                continue
            cells = []
            for k in shown:
                v, b = r.get(k), ref.get(k)
                if not isinstance(v, (int, float)):
                    cells.append('<td class="n"></td>')
                elif r["variant"] == "full" or k == "seconds" or not isinstance(b, (int, float)) or abs(v - b) < 1e-9:
                    cells.append(f'<td class="n same">{v:g}</td>')
                else:
                    cells.append(f'<td class="n up" title="{v:g}">{v - b:+.3g}</td>')
            flag = " (unsafe)" if r.get("unsafe") else ""
            out.append(f'<tr><td>{esc(r["variant"])}{flag}</td><td>{esc(r["group"])}</td>' + "".join(cells) + "</tr>")
        out.append("</tbody></table></div>")
    errs = [r for r in rows if r.get("error")]
    if errs:
        out.append("<h2>Variants that could not run</h2>" + "".join(f'<p>{esc(r["variant"])}: {esc(r["error"])}</p>' for r in errs))
    out.append("</main></body></html>")
    return "".join(out)
