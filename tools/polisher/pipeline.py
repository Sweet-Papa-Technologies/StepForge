"""pipeline.py — the seven steps of a polish run (design: Pipeline overview; FR-1..FR-9).

    1 load       audio + simfile; refuse what cannot be polished safely
    2 audio      detectors -> song map (cached per audio hash, timing and config)
    3 chart      foot or hand model, chart map
    4 cues       song map + chart map -> cue sheet
    5 loop       passes propose, the selector picks panels, gates veto, the score decides
    6 validate   hard constraints, whatever the config
    7 write      polished simfile, base chart, cues.json, edits.json, maps, report.html

Timing data is never edited: only the note data of the charts that changed is spliced into the
original file text.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from . import __version__, config as config_mod, passes as passes_mod, simio
from .engine import Cancelled, Run
from .metrics import bible_metrics, chartmap_dump
from .model import SLOTS

__all__ = ["polish", "analyze", "measure", "load_bible_for", "PolishError", "Cancelled"]


class PolishError(Exception):
    """A run that cannot go ahead; the message says why in one line."""


def load_bible_for(cfg: dict):
    """The Bible data file the config names (a path, or a file name inside polisher/data)."""
    from .bible import load_bible
    name = cfg.get("bible") or "step_bible.yaml"
    path = Path(name)
    if not path.is_absolute() and not path.is_file():
        path = config_mod.DATA / name
    bible = load_bible(path)
    _tighten_snap(bible, cfg)
    return config_mod.BibleView(bible, cfg)


def _tighten_snap(bible, cfg: dict) -> None:
    """`difficulty.max_snap` may tighten the Bible's own finest step, never loosen it (0.3.1).

    The Bible's `step` limit is what the engine, the cue reader and the difficulty gate read, and
    it used to win outright: a config asking for nothing finer than 8ths was not heard. Now the
    stricter of the two holds at each difficulty. The shipped defaults equal the Bible's table, so
    a run that sets nothing is unchanged. `bible` is this run's own copy (bible.load_bible)."""
    cap = (cfg.get("difficulty") or {}).get("max_snap")
    entry = (getattr(bible, "entries", None) or {}).get("step")
    if cap is None or not entry or (entry.get("limits") or {}).get("max_snap") is None:
        return
    table, tighter = {}, False
    for slot in bible.slots:
        own = bible.limit("step", "max_snap", cfg["profile"], slot, None)
        mine = config_mod.by_slot(cap, slot, None)
        table[slot] = own if mine is None or (own is not None and own <= mine) else mine
        tighter = tighter or table[slot] != own
    if tighter:
        entry["limits"]["max_snap"] = table


def _timing_key(chart) -> tuple:
    g = chart.grid
    return tuple(round(float(g.time(t)), 5) for t in (0, 48, 192, 19200, 76800))


def _wanted(doc, difficulty) -> list:
    refs = doc.dance_single()
    if difficulty in (None, "", "all"):
        return refs
    want = {d.strip().lower() for d in str(difficulty).split(",")}
    unknown = want - set(SLOTS) - {"edit"}
    if unknown:
        raise PolishError(f"--difficulty: unknown difficulty {sorted(unknown)[0]!r}")
    return [r for r in refs if r.slot in want]


def _open(audio, simfile):
    try:
        doc = simio.load(simfile)
    except simio.SimfileError as e:
        raise PolishError(str(e)) from e
    audio_path = Path(audio) if audio else simio.find_audio(doc.path.parent, doc.music)
    if audio_path is None or not Path(audio_path).is_file():
        raise PolishError(f"no audio file for {doc.path.name}" + (f" ({audio})" if audio else ""))
    return doc, Path(audio_path)


class _SongMaps:
    """One song map per distinct timing in the file (charts of one song nearly always share it)."""

    def __init__(self, audio_path: Path, cfg: dict, cache_dir, log, progress):
        self.audio_path, self.cfg, self.cache_dir, self.log, self.progress = audio_path, cfg, cache_dir, log, progress
        self.maps: dict = {}
        self.ctx = None

    def get(self, chart) -> dict:
        from .audio import analyze_audio
        key = _timing_key(chart)
        if key not in self.maps:                             # one analysis per timing; progress for the first only
            self.maps[key] = analyze_audio(str(self.audio_path), chart.grid, config_mod.audio_config(self.cfg),
                                           cache_dir=self.cache_dir, log=self.log,
                                           progress=self.progress if not self.maps else None)
        return self.maps[key]


def sibling_of(path: Path) -> Path | None:
    """The same song's other simfile (.sm beside a .ssc, or the reverse), if the folder has one."""
    other = ".sm" if path.suffix.lower() == ".ssc" else ".ssc"
    for p in sorted(path.parent.iterdir()):
        if p.is_file() and p.suffix.lower() == other and p.stem == path.stem:
            return p
    return None


def _write_sibling(doc, refs_by_index: dict, changed: dict, out_dir: Path, keep_base: bool, say) -> dict | None:
    """Games read the .ssc when a song has both files, but older ones read the .sm: the twin gets the
    same polished charts, wherever its base chart is note for note the one that was polished."""
    twin = sibling_of(doc.path)
    if twin is None:
        return None
    info = {"file": twin.name, "charts_changed": 0, "skipped": []}
    try:
        other = simio.load(twin)
    except Exception as e:                                   # noqa: BLE001 - a broken twin is left alone
        info["skipped"].append(f"could not be read: {e}")
        say(f"{twin.name}: left as it is ({e})")
        return info
    theirs = {}
    for index, chart in changed.items():
        ref = refs_by_index[index]
        hit = [r for r in other.dance_single() if r.slot == ref.slot and r.chart.keys() == ref.chart.keys()
               and _timing_key(r.chart) == _timing_key(ref.chart)]
        if hit:
            theirs[hit[0].index] = chart
        else:
            info["skipped"].append(f"{ref.slot}: its chart is not the one in {doc.path.name}")
    info["charts_changed"] = len(theirs)
    if keep_base:
        kept = out_dir / "base" / twin.name
        if kept.resolve() != twin.resolve() and not kept.exists():
            shutil.copyfile(twin, kept)
    (out_dir / twin.name).write_bytes(other.render(theirs))
    info["output"] = str(out_dir / twin.name)
    say(f"wrote {out_dir / twin.name} ({len(theirs)} chart(s) changed to match {doc.path.name})")
    return info


def expressed_share(chart, songmap: dict, cfg: dict, bible=None) -> dict:
    """How much of the cue sheet `cfg` builds a chart expresses, by the expressed tests alone:
    {"all": share, cue type: share, ...}. One yardstick for charts from any config or any author
    (the benchmark and the ablation table use it with the default config)."""
    bible = bible or load_bible_for(cfg)
    run = Run(chart, songmap, cfg, bible, passes_mod.build())
    got: dict = {}
    tot: dict = {}
    for c in run.cues:
        if c["status"] == "skipped":
            continue
        w = c["strength"] * c["confidence"] + 0.02
        for key in ("all", c["type"]):
            tot[key] = tot.get(key, 0.0) + w
            if c["status"] == "expressed":
                got[key] = got.get(key, 0.0) + w
    return {k: round(got.get(k, 0.0) / v, 4) for k, v in sorted(tot.items()) if v > 0}


def _dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=False, default=str) + "\n", encoding="utf-8")


def _cue_counts(cues: list) -> dict:
    out: dict = {}
    for c in cues:
        row = out.setdefault(c["type"], {})
        row[c["status"]] = row.get(c["status"], 0) + 1
    return {k: out[k] for k in sorted(out)}


def _public_cues(cues: list) -> list:
    keep = ("id", "type", "start_tick", "end_tick", "strength", "confidence", "detector", "backend", "layer",
            "section", "candidates", "pass", "status", "reason")
    return [{k: c.get(k) for k in keep} | ({"data": c["data"]} if c.get("data") else {}) for c in cues]


def polish(audio, simfile, cfg: dict, out_dir, difficulty="all", cache_dir=None, log=None, progress=None,
           cancel=None, bible=None, songmap: dict | None = None, write: bool = True) -> dict:
    """Polish the dance-single charts of one song. Returns the run summary (also what the report
    is drawn from). `songmap` skips the audio analysis (tests, and re-runs on a saved map)."""
    t_run = time.perf_counter()
    say = log or (lambda line: None)
    tell = progress or (lambda step, fraction: None)
    doc, audio_path = _open(audio, simfile) if songmap is None else (simio.load(simfile), Path(audio or ""))
    refs = _wanted(doc, difficulty)
    skipped = [{"slot": r.slot, "stepstype": r.stepstype, "reason": r.error}
               for r in doc.refs if r.chart is None and r.error]
    if not refs:
        why = "; ".join(f"{s['slot']}: {s['reason']}" for s in skipped) or "the file has no dance-single chart"
        raise PolishError(f"nothing to polish in {doc.path.name}: {why}")
    bible = bible or load_bible_for(cfg)
    if not isinstance(bible, config_mod.BibleView):
        bible = config_mod.BibleView(bible, cfg)
    out_dir = Path(out_dir)
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
    say(f"polisher {__version__}: {doc.path.name}, profile {cfg['profile']}, preset {cfg.get('preset')}, "
        f"seed {cfg['seed']}, bible {bible.version}, config {config_mod.digest(cfg)}")
    if cfg.get("unsafe"):
        say("UNSAFE: the flow gate is not on; the hard-constraint check still runs at the end")
    maps = _SongMaps(audio_path, cfg, cache_dir, say, lambda step, f: tell(f"audio: {step}", 0.3 * f))
    pass_objs = passes_mod.build()
    charts, changed, live = [], {}, {}
    cues_out, edits_out, chartmaps = {}, {}, {}
    song_map_out = None
    for k, ref in enumerate(refs):
        if cancel and cancel():
            raise Cancelled()
        t0 = time.perf_counter()
        sm = songmap if songmap is not None else maps.get(ref.chart)
        song_map_out = song_map_out or sm
        lo = 0.3 + 0.7 * k / len(refs)
        run = Run(ref.chart, sm, cfg, bible, pass_objs, song_hash=doc.sha256, log=say, cancel=cancel,
                  progress=lambda step, f, lo=lo, slot=ref.slot: tell(f"{slot}: {step}", lo + 0.7 * f / len(refs)))
        before_map = chartmap_dump(run.cm)
        m_before = bible_metrics(run.base, run.model, cfg, run.bible, sm, profile=cfg["profile"])
        base_cov = run.base_terms["coverage"]
        run.run()
        accepted = [e for e in run.edits if e["accepted"]]
        if accepted and not run.stats["hard_check"]["fell_back_to_base"]:
            changed[ref.index] = run.chart
        m_after = bible_metrics(run.chart, run.model, cfg, run.bible, sm, analysis=run.analysis, profile=cfg["profile"])
        m_before["cue_coverage"], m_after["cue_coverage"] = round(base_cov, 4), round(run.terms["coverage"], 4)
        public = {k2: round(v, 5) for k2, v in run.terms.items() if not k2.startswith("_")}
        charts.append({
            "slot": ref.slot, "meter": ref.meter, "description": ref.description, "index": ref.index,
            "status": "polished" if ref.index in changed else "unchanged",
            "score_before": round(run.base_score, 4), "score_after": round(run.score, 4),
            "terms_before": {k2: round(v, 5) for k2, v in run.base_terms.items() if not k2.startswith("_")},
            "terms_after": public, "metrics_before": m_before, "metrics_after": m_after,
            "edits_proposed": len(run.edits), "edits_accepted": len(accepted),
            "notes_before": len(run.base.notes), "notes_after": len(run.chart.notes),
            "rounds": run.round, "stop_reason": run.stop_reason, "pass_stats": run.stats.get("passes", {}),
            "round_stats": run.stats.get("rounds", []), "hard_check": run.stats.get("hard_check", {}),
            "cue_counts": _cue_counts(run.cues), "unavailable": run.unavailable,
            "warnings": list(ref.warnings or []), "seconds": round(time.perf_counter() - t0, 3),
            "sections": [{"id": s["id"], "start_tick": s["start_tick"], "end_tick": s["end_tick"],
                          "label": s.get("label"), "energy": float(s.get("energy", 0.5) or 0.0)}
                         for s in run.song.sections],
            "n_ticks": run.song.n_ticks, "seconds_at": [round(float(run.chart.grid.time(t)), 3)
                                                        for t in (0, run.song.n_ticks)],
        })
        live[ref.slot] = {"base": run.base, "polished": run.chart, "songmap": sm}
        cues_out[ref.slot] = _public_cues(run.cues)
        edits_out[ref.slot] = run.edits
        chartmaps[ref.slot] = {"before": before_map, "after": chartmap_dump(run.cm)}
        say(f"{ref.slot}: score {run.base_score:.3f} -> {run.score:.3f}, {len(accepted)} of {len(run.edits)} "
            f"edits accepted in {run.round} round(s) ({run.stop_reason}), {charts[-1]['seconds']:.2f} s")
    # ---- 7 write ------------------------------------------------------------------------------
    out_path = out_dir / doc.path.name
    if not write:
        return {"polisher": __version__, "song": {"title": doc.title, "artist": doc.artist, "sha256": doc.sha256},
                "profile": cfg["profile"], "bible_version": bible.version, "config_digest": config_mod.digest(cfg),
                "unsafe": bool(cfg.get("unsafe")), "charts": charts, "skipped": skipped,
                "rendered": doc.render(changed), "live": live,
                "seconds": round(time.perf_counter() - t_run, 3)}
    same = out_path.resolve() == doc.path.resolve()
    if cfg["output"].get("keep_base_chart", True) or same:
        base_dir = out_dir / "base"
        base_dir.mkdir(exist_ok=True)
        kept = base_dir / doc.path.name
        if kept.resolve() != doc.path.resolve() and (not kept.exists() or not same):
            shutil.copyfile(doc.path, kept)
    data = doc.render(changed)
    out_path.write_bytes(data)
    twin = None
    if cfg["output"].get("write_sibling", True) and not same:
        twin = _write_sibling(doc, {r.index: r for r in refs}, changed, out_dir,
                              cfg["output"].get("keep_base_chart", True), say)
    summary = {
        "polisher": __version__, "song": {"title": doc.title, "artist": doc.artist, "simfile": str(doc.path),
                                         "audio": str(audio_path), "sha256": doc.sha256},
        "profile": cfg["profile"], "preset": cfg.get("preset"), "seed": cfg["seed"],
        "bible_version": bible.version, "config_digest": config_mod.digest(cfg), "unsafe": bool(cfg.get("unsafe")),
        "backends": dict(cfg["backends"]), "charts": charts, "skipped": skipped,
        "audio": (song_map_out or {}).get("meta", {}), "output": str(out_path), "sibling": twin,
        "seconds": round(time.perf_counter() - t_run, 3),
    }
    if (cfg.get("sliders") or {}).get("told"):          # what the sliders had the polisher do (sliders.py)
        summary["sliders"] = list(cfg["sliders"]["told"])
    _dump(out_dir / "cues.json", cues_out)
    _dump(out_dir / "edits.json", {"config": cfg, "config_digest": summary["config_digest"],
                                   "bible_version": bible.version, "charts": edits_out})
    if cfg["output"].get("write_maps", True):
        _dump(out_dir / "songmap.json", song_map_out or {})
        _dump(out_dir / "chartmap.json", chartmaps)
        # the polished charts as data: every note with its origin (base, or the pass that made it) and its cue
        _dump(out_dir / "charts.json", {slot: both["polished"].to_dict() for slot, both in live.items()})
    _dump(out_dir / "summary.json", summary)
    if cfg["output"].get("write_report", True):
        from .report import write_report
        write_report(out_dir / "report.html", summary, cfg, cues_out, edits_out, song_map_out or {})
    tell("done", 1.0)
    say(f"wrote {out_path} ({len(changed)} of {len(refs)} charts changed) in {summary['seconds']:.1f} s")
    return summary


def analyze(audio, simfile, cfg: dict, out_dir, difficulty="all", cache_dir=None, log=None, progress=None,
            bible=None) -> dict:
    """Detectors and chart analysis only: writes the song map, the chart map and the cue sheet as
    the base chart stands, and changes nothing."""
    say = log or (lambda line: None)
    doc, audio_path = _open(audio, simfile)
    refs = _wanted(doc, difficulty)
    if not refs:
        raise PolishError(f"nothing to analyse in {doc.path.name}")
    bible = bible or load_bible_for(cfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    maps = _SongMaps(audio_path, cfg, cache_dir, say, progress)
    pass_objs = passes_mod.build()
    cues_out, chartmaps, sm = {}, {}, None
    for ref in refs:
        sm = maps.get(ref.chart)
        run = Run(ref.chart, sm, cfg, bible, pass_objs, song_hash=doc.sha256, log=say)
        cues_out[ref.slot] = _public_cues(run.cues)
        chartmaps[ref.slot] = {"before": chartmap_dump(run.cm)}
        say(f"{ref.slot}: {len(run.cues)} cues, {sum(1 for c in run.cues if c['status'] == 'unmet')} unmet")
    _dump(out_dir / "songmap.json", sm or {})
    _dump(out_dir / "chartmap.json", chartmaps)
    _dump(out_dir / "cues.json", cues_out)
    return {"song": doc.title, "charts": {slot: _cue_counts(c) for slot, c in cues_out.items()},
            "out": str(out_dir)}


def measure(simfile, cfg: dict, difficulty="all", bible=None, songmap: dict | None = None) -> dict:
    """Bible metrics for every dance-single chart of any simfile: {slot: {metric: value}}."""
    from .engine import model_for
    try:
        doc = simio.load(simfile)
    except simio.SimfileError as e:
        raise PolishError(str(e)) from e
    bible = bible or load_bible_for(cfg)
    out = {}
    for ref in _wanted(doc, difficulty):
        slot = ref.slot if ref.slot != "edit" else "challenge"
        model = model_for(cfg, bible, slot)
        name = ref.slot if ref.slot not in out else f"{ref.slot}#{ref.index}"
        view = bible.for_slot(slot) if isinstance(bible, config_mod.BibleView) else bible
        out[name] = {"meter": ref.meter, **bible_metrics(ref.chart, model, cfg, view, songmap, profile=cfg["profile"])}
    return out
