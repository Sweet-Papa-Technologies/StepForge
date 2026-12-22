"""report.py — report.html: what the polisher heard, what it changed and why (design: Report).

One self-contained page, no scripts and no outside files: run header, then per difficulty a
timeline (sections and energy, cues, edits), the Bible metrics before and after, the per-pass
table, cue coverage by type, and warnings.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from .model import TPM

CSS = """
:root{--bg:#fbfaf7;--fg:#22201c;--mute:#6b665e;--line:#ddd8ce;--card:#fff;--ok:#2f7d4f;--bad:#b3402f;--warn:#a86b00;
--skip:#9a958c;--acc:#2a5db0}
@media (prefers-color-scheme:dark){:root{--bg:#161512;--fg:#ece8df;--mute:#a39d92;--line:#3a372f;--card:#1f1d19;
--ok:#6fc08d;--bad:#e8806f;--warn:#e0b050;--skip:#7d786f;--acc:#8fb4f0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 20px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 10px;
border-top:1px solid var(--line);padding-top:22px}h3{font-size:15px;margin:22px 0 8px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute)}
p{margin:6px 0}.mute{color:var(--mute)}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{text-align:left;padding:5px 9px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--mute)}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.up{color:var(--ok)}.down{color:var(--bad)}
.tag{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;border:1px solid var(--line);margin-right:4px}
.warn{border-left:4px solid var(--warn);padding-left:12px}.kv{display:grid;grid-template-columns:max-content 1fr;gap:2px 16px;font-size:14px}
.kv div:nth-child(odd){color:var(--mute)}.scroll{overflow-x:auto}svg{display:block;max-width:100%;height:auto}
details{margin:8px 0}summary{cursor:pointer;color:var(--acc)}pre{font-size:12px;overflow-x:auto;background:var(--card);border:1px solid var(--line);
padding:10px;border-radius:6px}.legend span{margin-right:14px;font-size:12.5px;color:var(--mute)}.dot{display:inline-block;width:9px;height:9px;
border-radius:50%;margin-right:5px;vertical-align:baseline}
"""
STATUS_COLOR = {"expressed": "var(--skip)", "applied": "var(--ok)", "rejected": "var(--bad)", "unmet": "var(--warn)",
                "skipped": "var(--line)"}
LOWER_IS_BETTER = ("flow_cost_per_row", "hard_faults", "ambiguous_rows", "repeated_figure_share")
HIGHER_IS_BETTER = ("cue_coverage", "onset_alignment", "density_energy_match", "rest_alignment",
                    "section_consistency", "pattern_variety")


def esc(x) -> str:
    return html.escape(str(x))


def _where(tick: int) -> str:
    return f"m{tick // TPM + 1}.{(tick % TPM) // 48 + 1}"


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:.0f}"
    return esc(v)


def _timeline(chart: dict, cues: list, edits: list) -> str:
    n_ticks = max(1, chart["n_ticks"])
    w, pad = 1080, 4
    x = lambda t: pad + (w - 2 * pad) * max(0, min(n_ticks, t)) / n_ticks
    parts = [f'<svg viewBox="0 0 {w} 150" role="img" aria-label="Timeline of sections, cues and edits">']
    for s in chart["sections"]:
        x0, x1 = x(s["start_tick"]), x(s["end_tick"])
        h = 6 + 30 * max(0.0, min(1.0, s["energy"]))
        parts.append(f'<rect x="{x0:.1f}" y="{40 - h:.1f}" width="{max(1.0, x1 - x0 - 1):.1f}" height="{h:.1f}" '
                     f'fill="var(--acc)" opacity="0.28"><title>{esc(s["id"])} {esc(s.get("label") or "")} '
                     f'energy {s["energy"]:.2f}, {_where(s["start_tick"])} to {_where(s["end_tick"])}</title></rect>')
        if x1 - x0 > 26:
            parts.append(f'<text x="{x0 + 3:.1f}" y="52" font-size="10" fill="var(--mute)">{esc(s["id"])}'
                         f'{" " + esc(s["label"]) if s.get("label") else ""}</text>')
    for c in cues:
        if c["status"] == "skipped":
            continue
        x0 = x(c["start_tick"])
        wd = max(1.5, x(c["end_tick"]) - x0)
        parts.append(f'<rect x="{x0:.1f}" y="62" width="{wd:.1f}" height="{4 + 22 * c["strength"]:.1f}" '
                     f'fill="{STATUS_COLOR.get(c["status"], "var(--mute)")}" opacity="0.75"><title>{esc(c["id"])} '
                     f'{esc(c["type"])} {esc(c["status"])} at {_where(c["start_tick"])}, strength {c["strength"]:.2f}, '
                     f'confidence {c["confidence"]:.2f}{" (" + esc(c["reason"]) + ")" if c.get("reason") else ""}</title></rect>')
    for e in edits:
        if not e.get("window"):
            continue
        x0 = x(e["window"][0])
        wd = max(1.5, x(e["window"][1]) - x0)
        ok = e["accepted"]
        parts.append(f'<rect x="{x0:.1f}" y="{100 if ok else 124}" width="{wd:.1f}" height="16" '
                     f'fill="{"var(--ok)" if ok else "var(--bad)"}" opacity="{0.85 if ok else 0.35}"><title>{esc(e["id"])} '
                     f'{esc(e["pass"])} {esc(e["bible_id"])} at {_where(e["window"][0])}: '
                     f'{esc(e.get("note") or "")}{"" if ok else " / rejected: " + esc(e.get("reject_reason"))}</title></rect>')
    for y, label in ((12, "sections and energy"), (60, "cues"), (98, "accepted edits"), (122, "rejected edits")):
        parts.append(f'<text x="{w - pad}" y="{y}" font-size="10" text-anchor="end" fill="var(--mute)">{label}</text>')
    parts.append("</svg>")
    legend = "".join(f'<span><i class="dot" style="background:{col}"></i>{name}</span>'
                     for name, col in (("applied", "var(--ok)"), ("already expressed", "var(--skip)"),
                                       ("unmet", "var(--warn)"), ("rejected", "var(--bad)")))
    return f'<div class="scroll">{"".join(parts)}</div><p class="legend">{legend}<span>Hover a mark for its detail.</span></p>'


def _metrics_table(before: dict, after: dict) -> str:
    rows = []
    for k in before:
        b, a = before.get(k), after.get(k)
        if not isinstance(b, (int, float)) or not isinstance(a, (int, float)):
            continue
        if k.startswith("n_") and not b and not a:
            continue
        d = a - b
        cls = ""
        if abs(d) > 1e-9:
            if k in HIGHER_IS_BETTER:
                cls = "up" if d > 0 else "down"
            elif k in LOWER_IS_BETTER:
                cls = "up" if d < 0 else "down"
        change = "" if abs(d) < 1e-9 else f"{d:+.3f}".rstrip("0").rstrip(".")
        rows.append(f'<tr><td>{esc(k)}</td><td class="n">{_fmt(b)}</td><td class="n">{_fmt(a)}</td>'
                    f'<td class="n {cls}">{change}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>Metric</th><th class="n">Base</th><th class="n">Polished</th>'
            '<th class="n">Change</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>")


def _pass_table(stats: dict, states: dict) -> str:
    rows = []
    for pid, st in states.items():
        s = stats.get(pid, {})
        reasons = ", ".join(f"{esc(k)} {v}" for k, v in sorted((s.get("reasons") or {}).items(), key=lambda kv: -kv[1]))
        rows.append(f'<tr><td>{esc(pid)}</td><td>{esc(st["state"])}</td><td class="n">{s.get("cues", 0)}</td>'
                    f'<td class="n">{s.get("proposed", 0)}</td><td class="n">{s.get("accepted", 0)}</td>'
                    f'<td class="n">{s.get("rejected", 0)}</td><td class="n">{s.get("reverted", 0)}</td><td>{reasons}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>Pass</th><th>State</th><th class="n">Cues</th><th class="n">Proposed</th>'
            '<th class="n">Accepted</th><th class="n">Rejected</th><th class="n">Rolled back</th><th>Rejections by gate</th></tr>'
            '</thead><tbody>' + "".join(rows) + "</tbody></table></div>")


def _cue_table(counts: dict, unavailable: dict) -> str:
    cols = ("expressed", "applied", "unmet", "rejected", "skipped")
    rows = []
    for ctype, row in counts.items():
        rows.append("<tr><td>" + esc(ctype) + "</td>" + "".join(f'<td class="n">{row.get(c, 0) or ""}</td>' for c in cols)
                    + "<td></td></tr>")
    for ctype, why in sorted(unavailable.items()):
        if ctype not in counts:
            rows.append(f'<tr><td>{esc(ctype)}</td>' + '<td class="n"></td>' * len(cols) + f'<td class="mute">unavailable: {esc(why)}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>Cue type</th>' + "".join(f'<th class="n">{c}</th>' for c in cols)
            + "<th></th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def _edit_table(edits: list, limit: int = 400) -> str:
    rows = []
    kept = [e for e in edits if e["accepted"]]
    for e in kept[:limit]:
        ops = ", ".join(sorted({o["op"] for o in e["ops"]}))
        rows.append(f'<tr><td>{esc(e["id"])}</td><td>{_where(e["window"][0]) if e.get("window") else ""}</td>'
                    f'<td>{esc(e["pass"])}</td><td>{esc(e["bible_id"])}</td><td>{esc(e.get("cue_id") or "")}</td>'
                    f'<td>{esc(e.get("note") or "")}</td><td>{esc(ops)}</td>'
                    f'<td class="n">{e["score_after"] - e["score_before"]:+.4f}</td></tr>')
    more = f'<p class="mute">{len(kept) - limit} more in edits.json.</p>' if len(kept) > limit else ""
    return ('<div class="scroll"><table><thead><tr><th>Edit</th><th>Where</th><th>Pass</th><th>Bible ID</th><th>Cue</th>'
            '<th>What</th><th>Operations</th><th class="n">Score change</th></tr></thead><tbody>' + "".join(rows)
            + "</tbody></table></div>" + more)


def write_report(path, summary: dict, cfg: dict, cues: dict, edits: dict, songmap: dict) -> Path:
    path = Path(path)
    song = summary["song"]
    meta = songmap.get("meta", {}) if songmap else {}
    out = [f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
           f'initial-scale=1"><title>Polish report: {esc(song["title"])}</title><style>{CSS}</style></head><body><main>']
    out.append(f'<h1>Polish report: {esc(song["title"] or Path(song["simfile"]).stem)}</h1>')
    out.append(f'<p class="mute">{esc(song.get("artist") or "")}</p>')
    changed = sum(1 for c in summary["charts"] if c["status"] == "polished")
    out.append(f'<p>{changed} of {len(summary["charts"])} charts changed. '
               + " ".join(f'<span class="tag">{esc(c["slot"])} {c["edits_accepted"]} edits</span>' for c in summary["charts"]) + "</p>")
    warns = []
    if summary.get("unsafe"):
        warns.append("UNSAFE run: the flow gate was not on. The hard-constraint check still ran at the end.")
    for f in meta.get("failures") or []:
        warns.append(f'Detector {f["detector"]} failed and wrote nothing: {f["error"]}')
    for s in summary.get("skipped") or []:
        warns.append(f'{s["slot"]} ({s["stepstype"]}) was not polished: {s["reason"]}')
    for c in summary["charts"]:
        if c["hard_check"].get("fell_back_to_base"):
            warns.append(f'{c["slot"]}: the hard-constraint check failed ({"; ".join(c["hard_check"]["problems_found"])}); '
                         f'the base chart was returned unchanged.')
        for w in c.get("warnings") or []:
            warns.append(f'{c["slot"]}: {w}')
    low = [s for s in (songmap.get("sections") or []) if float(s.get("confidence", 1.0)) < 0.4]
    if low:
        warns.append(f'{len(low)} section(s) were found with low confidence: ' + ", ".join(s["id"] for s in low[:12]))
    if warns:
        out.append('<div class="card warn"><strong>Warnings</strong>' + "".join(f"<p>{esc(w)}</p>" for w in warns) + "</div>")
    det = meta.get("detectors") or {}
    det_txt = ", ".join(f'{k} {v.get("state")}' + (" (failed)" if v.get("failed") else "") for k, v in det.items())
    out.append('<div class="card kv">' + "".join(f"<div>{esc(k)}</div><div>{esc(v)}</div>" for k, v in (
        ("Profile", summary["profile"]), ("Preset", summary.get("preset")), ("Seed", summary["seed"]),
        ("Bible version", summary["bible_version"]), ("Polisher", summary["polisher"]),
        ("Backends", ", ".join(f"{k}: {v}" for k, v in summary["backends"].items())),
        ("Config digest", summary["config_digest"]),
        *([("Sliders", "; ".join(summary["sliders"]))] if summary.get("sliders") else []), ("Audio", f'{meta.get("duration_s", "?")} s, {meta.get("n_beats", "?")} beats'),
        ("Detectors", det_txt), ("Run time", f'{summary["seconds"]} s'),
        ("Files", "polished simfile, base/, cues.json, edits.json, songmap.json, chartmap.json, charts.json"))) + "</div>")
    for c in summary["charts"]:
        slot = c["slot"]
        out.append(f'<h2>{esc(slot.capitalize())} <span class="mute">meter {c["meter"]}</span></h2>')
        cov = (c["metrics_before"].get("cue_coverage"), c["metrics_after"].get("cue_coverage"))
        heard = (f'Cues expressed: {100 * cov[0]:.0f}% to {100 * cov[1]:.0f}% of the song\'s cue sheet. '
                 if all(isinstance(v, (int, float)) for v in cov) else "")
        out.append(f'<p>{heard}{c["edits_accepted"]} of {c["edits_proposed"]} '
                   f'proposed edits accepted in {c["rounds"]} round(s); the loop stopped because {esc(c["stop_reason"])}. '
                   f'Notes {c["notes_before"]} to {c["notes_after"]}. {c["seconds"]} s.</p>')
        # the loop's own score is read against a cue sheet that is rebuilt after every round, so its
        # first and last values are not like for like; the cue share above is, on one fixed sheet
        out.append(f'<p class="mute">Loop score {c["score_before"]:.3f} at the start, {c["score_after"]:.3f} at the end. '
                   f'The cue sheet it is read against is rebuilt after each round, so the two are not like for like.</p>')
        out.append("<h3>Timeline</h3>" + _timeline(c, cues.get(slot, []), edits.get(slot, [])))
        out.append("<h3>Bible metrics, before and after</h3>" + _metrics_table(c["metrics_before"], c["metrics_after"]))
        terms = "".join(f'<tr><td>{esc(k)}</td><td class="n">{_fmt(c["terms_before"].get(k, 0.0))}</td>'
                        f'<td class="n">{_fmt(v)}</td><td class="n">{_fmt(float(cfg["weights"].get(k, 0)))}</td></tr>'
                        for k, v in c["terms_after"].items())
        out.append('<details><summary>Score terms</summary><div class="scroll"><table><thead><tr><th>Term</th><th class="n">Base</th>'
                   '<th class="n">Polished</th><th class="n">Weight</th></tr></thead><tbody>' + terms + "</tbody></table></div></details>")
        out.append("<h3>Passes</h3>" + _pass_table(c["pass_stats"], cfg["passes"]))
        out.append("<h3>Cue coverage</h3>" + _cue_table(c["cue_counts"], c.get("unavailable") or {}))
        out.append("<h3>Accepted edits</h3>" + _edit_table(edits.get(slot, [])))
    out.append("<h2>Resolved config</h2><details><summary>Show the full config this run used</summary><pre>"
               + esc(json.dumps(cfg, indent=1, default=str)) + "</pre></details>")
    out.append("</main></body></html>")
    path.write_text("".join(out), encoding="utf-8")
    return path
