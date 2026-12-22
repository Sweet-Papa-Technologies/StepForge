"""The optional last stage of `beatforge stepforge --polish`: the StepForge Polisher
(tools/polisher, docs/v4) over a song folder the engine has just exported.

It has the semantics of `python -m polisher polish <song folder> --in-place`
because it IS that command, called in this process: the exported chart is saved
to `<song folder>/polisher/base/`, the polished .ssc/.sm replace it in the song
folder, and `<song folder>/polisher/report.html` says what changed and why.

In process on purpose. The desktop app cancels a job by killing the engine, and
a polish that is part of the engine stops with it; a child process would be
left running.

Two things differ from running the command by hand:

  * The chart just exported is the original. The command keeps the first base
    chart it saved and polishes from that one on every later run, so polishing
    twice never stacks. After a NEW export that saved chart is the previous
    export's, so it is dropped before the command runs.
  * Progress is printed as engine lines (`    [polish] hard: round 2: P09_feel
    (72%)`), which is what the desktop app's stage list reads. The command's
    JSON events never reach stdout.

A polish that fails never fails the export: one `[polish] <track>: FAILED — …`
line (or `skipped — …` when the polisher cannot be loaded at all), and the
exported chart stays in the folder as it was.

The polisher is told the sliders the charts were made with (polisher 0.3.1,
its sliders.py). Told nothing it has budgets and tastes of its own and pulls a
slider chart back to them: a no-jumps chart got jumps back, footswitches were
taken out again. `sliders_of` reads what each difficulty was asked for off the
engine's own report of the export, and the polisher works to those numbers.
With every slider left to the model nothing is passed and the polish is the
one it always was. `--polish-sliders ignore` is that polish whatever was asked.

Once the charts are polished, `report.json` and the previews are the polished
charts' (`refresh_report`). The engine wrote them from the chart it generated,
and the polisher changes that chart: the desktop app's counters, gates,
notefield picture and assist-tick audio would otherwise go on describing a
chart that is no longer in the folder. Each changed chart is read back out of
the .ssc and its row rebuilt the way a section re-roll rebuilds one; what the
chart was before is kept beside it (`polish.base`), and so is the polisher's
own count of its crossovers, footswitches, jacks and the rest (`tech`).

A polished chart is then judged by the rulebook it was polished to. The
engine's held-note and foot-flow gates carry the generator's own limits, and a
polished chart measured with them failed for doing what its profile asked. So
those two gates of every chart the polisher looked at are the Step Bible's, as
the run's profile and slider rules read it (bible_gates.py); `metrics.gate_rules`
has the numbers and what the generator's own gate said. An unpolished chart
(Flow v1.6 — Classic, or a polish that did not happen) keeps the engine's.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import sys
from pathlib import Path

from . import config

#: The profiles the polisher ships (its FR-40), the default first.
#: `--polish-profile` and the desktop app offer exactly these.
PROFILES = ("sm_casual", "ddr", "itg_tech", "itg_stamina", "keyboard")
#: Model backends, `backends.stems` and `backends.notes` in the polisher's
#: config. `off` is the DSP analysis, which needs nothing downloaded.
STEMS = ("off", "demucs")
NOTES = ("off", "basic_pitch")

#: `--polish-sliders`: hand the polisher the sliders the charts were made with, or not.
SLIDERS = ("follow", "ignore")
#: What the polisher has a rule for (its sliders.py): these style sliders, as
#: shares of the chart's rows, and these decoder options.
SLIDER_FIELDS = ("jump_share", "hold_share", "crossover_share", "jack_share", "footswitch_share")
SLIDER_OPTIONS = ("max_subdivision", "crossovers")

#: A progress line is printed when the run moves on to something else (the
#: audio, then each difficulty) or has advanced this many percent. A run
#: reports a couple of hundred steps; the app keeps a few hundred log lines.
PROGRESS_EVERY = 5

UNCHANGED = "the exported chart is unchanged"

#: A chart's tech counters in report.json (`charts.<difficulty>.tech`), and the
#: polisher metric each one is. The polisher counts them the way ITGmania's
#: step statistics do, off the foot path it reads the chart with.
TECH_COUNTERS = {"crossovers": "n_crossover", "footswitches": "n_footswitch",
                 "sideswitches": "n_sideswitch", "jacks": "n_jack",
                 "brackets": "n_bracket", "doublesteps": "n_doublestep"}
#: What a row keeps of the chart as it was before the polish (`polish.base`).
BASE_COUNTS = ("notes", "meter", "jumps", "holds")


def polisher_argv(folder, profile: str | None = None, stems: str = "off",
                  notes: str = "off", sliders: dict | None = None) -> list:
    """The `python -m polisher` arguments that polish `folder` in place.
    `sliders` is what `sliders_of` returns for the export."""
    argv = ["polish", str(folder), "--in-place", "--progress-json", "--quiet",
            "--profile", profile or PROFILES[0],
            "--set", f"backends.stems={stems}", "--set", f"backends.notes={notes}"]
    if sliders:
        argv += ["--sliders", json.dumps(sliders, sort_keys=True)]
    return argv


def sliders_of(report: dict | None) -> dict | None:
    """What each chart of an export was asked for, read off the engine's report
    of it (`build_song`'s return), in the shape `python -m polisher --sliders`
    takes: {"charts": {difficulty: {"style", "options", "rows", "jumps"}}}.

    `style` is the sliders as the chart was made with them, after the preset
    and each difficulty's ceiling; `rows` and `jumps` are the exported chart's
    own counts. None when no chart was asked for anything the polisher has a
    rule for: every slider left to the model, or an engine without sliders."""
    charts, asked = {}, False
    for slot, row in ((report or {}).get("charts") or {}).items():
        engine = row.get("engine") if isinstance(row, dict) else None
        if not isinstance(engine, dict):
            continue
        style = {f: v for f, v in (engine.get("style") or {}).items()
                 if f in SLIDER_FIELDS and v is not None}
        given = engine.get("options") or {}
        options = {}
        if given.get("max_subdivision"):
            options["max_subdivision"] = int(given["max_subdivision"])
        if given.get("crossovers") is False:
            options["crossovers"] = False
        asked = asked or bool(style or options)
        charts[str(slot).lower()] = {"style": style, "options": options,
                                     "rows": row.get("notes"), "jumps": row.get("jumps")}
    return {"charts": charts} if asked else None


def _told(sliders: dict | None, profile: str) -> list:
    """In plain words, what the sliders will have the polisher do ([] for
    nothing, and for anything wrong with them: the run itself says that)."""
    if not sliders:
        return []
    try:
        from polisher import config as polisher_config
        cfg = polisher_config.resolve(profile=profile, sliders=sliders)
        return list((cfg.get("sliders") or {}).get("told") or ())
    except Exception:  # noqa: BLE001
        return []


class _Relay(io.TextIOBase):
    """Stands in for stdout while the polisher's command runs: its progress
    events become engine lines, and what it said last (done, error, cancelled)
    is kept for the caller. Anything that is not an event is passed on."""

    def __init__(self, say):
        super().__init__()
        self._say = say
        self._pending = ""
        self._phase, self._percent = None, 0
        self.done: dict | None = None
        self.error: str | None = None
        self.cancelled = False

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self._pending += text
        *lines, self._pending = self._pending.split("\n")
        for line in lines:
            self._line(line.strip())
        return len(text)

    def close_line(self) -> None:
        """Whatever was written without a newline at the end."""
        rest, self._pending = self._pending.strip(), ""
        self._line(rest)

    def _line(self, line: str) -> None:
        if not line:
            return
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        kind = event.get("event") if isinstance(event, dict) else None
        if kind == "progress":
            self._progress(str(event.get("step") or ""), event.get("fraction"))
        elif kind == "done":
            self.done = event
        elif kind == "error":
            self.error = str(event.get("message") or "").strip() or None
        elif kind == "cancelled":
            self.cancelled = True
        else:
            self._say(f"    [polish] {line}")

    def _progress(self, step: str, fraction) -> None:
        try:
            percent = int(100 * min(1.0, max(0.0, float(fraction))))
        except (TypeError, ValueError):
            percent = self._percent
        phase = step.split(":", 1)[0]
        if phase == self._phase and percent < self._percent + PROGRESS_EVERY:
            return
        self._phase, self._percent = phase, percent
        self._say(f"    [polish] {step} ({percent}%)")


def _describe(e: BaseException) -> str:
    msg = " ".join(str(e).split())
    return f"{type(e).__name__}: {msg}" if msg else type(e).__name__


def _shown(path) -> str:
    """A path as the engine prints its outputs: from the repo root when it is inside it."""
    try:
        return str(Path(path).relative_to(config.REPO_ROOT))
    except ValueError:
        return str(path)


def _forget_saved_base(folder: Path) -> None:
    """Drop the base charts an earlier in-place polish saved in this folder:
    they are the previous export's, not the one that was just written."""
    base = folder / "polisher" / "base"
    if base.is_dir():
        for p in sorted(base.iterdir()):
            if p.is_file() and p.suffix.lower() in (".ssc", ".sm"):
                p.unlink()


def _signal_handlers() -> dict:
    """The handlers the polisher's command is about to replace (it turns Ctrl-C
    and SIGTERM into a clean cancel and does not put the old ones back)."""
    saved = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            saved[sig] = signal.getsignal(sig)
        except (ValueError, OSError):
            pass
    return saved


def _restore(handlers: dict) -> None:
    for sig, handler in handlers.items():
        if handler is None:                 # not set from Python: nothing to hand back
            continue
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):       # not the main thread
            pass


# --------------------------------------------------------------------------- #
# report.json and the previews, from the polished charts
# --------------------------------------------------------------------------- #
def _read_json(path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _tech(metrics) -> dict | None:
    """The tech counters out of one of the polisher's metric sets."""
    if not isinstance(metrics, dict):
        return None
    out = {name: int(metrics[key]) for name, key in TECH_COUNTERS.items()
           if isinstance(metrics.get(key), (int, float))}
    return out or None


def _plain_placements(chart) -> list:
    """Placements read straight off a simfile chart, for one the neural codec
    cannot hold (three panels at once, which the keyboard profile may write).
    Notes on one beat that share a kind and a hold length are one placement."""
    from simfile.notes import NoteData
    from .adapters.stepmania.quantize import Placement
    heads, rows, mines = {}, {}, []
    for n in NoteData(chart):
        col, ch = int(n.column), n.note_type.value
        if col >= 4:
            continue
        if ch in ("1", "L"):
            rows.setdefault(n.beat, {})[col] = ["tap", None]
        elif ch in ("2", "4"):
            cell = ["hold" if ch == "2" else "roll", None]
            rows.setdefault(n.beat, {})[col] = cell
            heads[col] = (n.beat, cell)
        elif ch == "3" and col in heads:
            start, cell = heads.pop(col)
            cell[1] = float(n.beat - start)
        elif ch == "M":
            mines.append((float(n.beat), col))
    out = []
    for beat in sorted(rows):
        row = rows[beat]
        for cell in row.values():
            if cell[0] != "tap" and cell[1] is None:       # a head with no tail
                cell[0] = "tap"
        kinds = {tuple(cell) for cell in row.values()}
        if len(kinds) == 1:
            kind, length = next(iter(kinds))
            out.append(Placement(float(beat), tuple(sorted(row)), kind, length, {}))
        else:
            out += [Placement(float(beat), (col,), row[col][0], row[col][1], {"jump_part": True})
                    for col in sorted(row)]
    out += [Placement(beat, (col,), "mine", None, {}) for beat, col in mines]
    out.sort(key=lambda p: (p.beat, p.panels))
    return out


class _Song:
    """What every chart of one exported song folder is re-read against: its
    .ssc, its audio, how long that is, and the DSP analysis cached for it."""

    def __init__(self, folder: Path, report: dict, track_id: str):
        import simfile
        from .analyze import load_cached
        self.folder, self.report = folder, report
        files = report.get("files") if isinstance(report.get("files"), dict) else {}
        named = folder / Path(str(files.get("ssc") or "")).name if files.get("ssc") else None
        found = sorted(folder.glob("*.ssc"))
        self.ssc = named if named is not None and named.is_file() else (found[0] if found else None)
        if self.ssc is None:
            raise FileNotFoundError(f"no .ssc in {folder.name}")
        self.sf = simfile.open(str(self.ssc), strict=False)
        self.audio = folder / (self.sf.music or f"{folder.name}.ogg")
        if not self.audio.is_file():
            raise FileNotFoundError(f"audio for the chart not found: {self.audio.name}")
        self.cached = load_cached(track_id) or load_cached(folder.name)
        self._duration = None

    @property
    def duration(self) -> float:
        if self._duration is None:
            from .adapters.stepmania.neural import grid_features as GF
            self._duration = len(GF.load_audio(str(self.audio))) / GF.SR
        return self._duration


def _reread_chart(song: _Song, difficulty: str, old: dict) -> dict:
    """The report row of one chart as it now is in the song folder: what the
    engine's own report says of a chart, measured on the chart that is there.
    The previews (and, for the neural engine, `<difficulty>.qa.json`) are
    written again from it. `old` is the row it replaces: what the chart was
    generated with (`engine`), and everything that is not a measure of its
    notes, are kept from it."""
    import numpy as np
    from simfile.timing import TimingData
    from .adapters.stepmania import qa as sm_qa
    from .adapters.stepmania.neural import codec as C, conditioning as cond
    from .adapters.stepmania.neural import infer, pipeline
    from .adapters.stepmania.timing import TimingMap

    chart = pipeline._find_chart(song.sf, difficulty)
    td = TimingData(song.sf, chart)
    timing = TimingMap(-float(td.offset), [(float(b.beat), float(b.value)) for b in td.bpms],
                       [(float(x.beat), float(x.value)) for x in td.stops])
    try:
        meter = int(float(chart.meter))
    except (TypeError, ValueError):
        meter = old.get("meter")
    neural = song.report.get("mode") == pipeline.ENGINE_NAME

    triples, dropped, _ = C.simfile_chart_to_ticks(chart, timing.bpm_at)
    events, st = C.events_from_notes(triples)
    if len(events) == 0:
        raise ValueError("the chart has no notes")
    fits = not (dropped or st.hands or st.dropped)       # what the neural codec can hold
    read = None
    if fits:
        n_ticks = max(timing.ticks_for_duration(song.duration),
                      int(np.ceil((int(events.tick[-1]) + 1) / C.G)) * C.G)
        tick_times = timing.tick_times(n_ticks)
        encoded, _ = C.encode(events, tick_times[np.minimum(events.tick, n_ticks - 1)] * 1000.0)
        read = infer.NeuralChart(events, encoded, {})
        placements = infer.to_placements(read)
    else:
        placements = _plain_placements(chart)

    if neural:
        main_bpm = float(timing.dominant_bpm(song.duration))
        mapped = None if timing.is_constant else timing
        analysis = pipeline._analysis_on_grid(song.cached, song.report.get("engine") or {},
                                              main_bpm, -float(td.offset), song.duration, mapped)
        true_frame = dict(analysis, bpm=main_bpm, offset=-float(td.offset))
        if read is not None:
            keep = dict(old.get("engine") or {})
            return pipeline._chart_report(
                placements, analysis, difficulty, meter, read, tick_times, song.folder,
                str(song.audio), [-1.0] * len(cond.FIELDS), keep.get("preset"),
                preview_analysis=true_frame, engine_keep=keep)
        previews = pipeline.render_previews(placements, true_frame, str(song.audio),
                                            song.folder / difficulty)
    else:
        # the older engines chart on the DSP's own grid, and score against it
        if not song.cached:
            raise FileNotFoundError("no cached analysis of the song to measure the chart against")
        analysis = song.cached
        previews = sm_qa.render_previews(placements, analysis, str(song.audio),
                                         song.folder / difficulty)
    metrics = sm_qa.chart_metrics(placements, analysis, difficulty)
    row = dict(old)
    row.update(notes=len(placements), meter=meter,
               jumps=sum(1 for p in placements if len(p.panels) > 1),
               holds=sum(1 for p in placements if p.hold_beats),
               previews=previews, metrics=metrics,
               density_energy_spearman=metrics.get("density_energy_spearman"))
    return row


#: the two gates a profile judges, as the engine's lines name them
PROFILE_GATES = {"hold_share": "held notes", "flow_ceiling": "pad flow"}
GENERATOR_GATES = "the generator's own limits stand"


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)                              # whole, or not at all


def _profile_rules(folder: Path, summary: dict, profile: str, stems: str, notes: str,
                   sliders: dict | None, say):
    """(rules, simfile) to judge the polished charts of `folder` by: the Step
    Bible as the run's profile read it (bible_gates.Rules) and the polished
    simfile as the polisher reads it. (None, None), with one line that says
    why, when the profile as resolved here is not the one the run used, or it
    cannot be read: the gates are then the generator's, as they were."""
    try:
        from polisher import simio
        from . import bible_gates
        rules = bible_gates.Rules(profile, sliders, stems, notes)
        ran = summary.get("config_digest")
        if ran and ran != rules.digest:
            say(f"    [polish] gates: the profile as read here ({rules.digest}) is not the one "
                f"the charts were polished to ({ran}); {GENERATOR_GATES}")
            return None, None
        found = simio.find_simfile(folder)
        if found is None:
            raise FileNotFoundError(f"no simfile in {folder.name}")
        return rules, simio.load(found)
    except Exception as e:  # noqa: BLE001 — the report is still written, with the gates it had
        say(f"    [polish] gates not judged by the profile — {_describe(e)}; {GENERATOR_GATES}")
        return None, None


def _judge_by_profile(folder: Path, difficulty: str, row: dict, rules, doc, polisher, say) -> dict:
    """`row` with its held-note and pad-flow gates judged by the profile the
    chart was polished to (bible_gates.py), and `<difficulty>.qa.json` with
    it. A chart that cannot be judged keeps the gates it has, and says so."""
    from . import bible_gates
    if not isinstance(row.get("metrics"), dict):
        return row
    try:
        verdict = bible_gates.judge(rules, doc.ref(difficulty).chart, difficulty)
    except Exception as e:  # noqa: BLE001
        say(f"    [polish] {difficulty}: gates not judged by the profile — {_describe(e)}; "
            f"{GENERATOR_GATES}")
        return row
    row = dict(row, metrics=bible_gates.lay(row["metrics"], verdict, rules, polisher))
    qa_path = folder / f"{difficulty}.qa.json"
    qa = _read_json(qa_path)
    if qa is not None and isinstance(qa.get("metrics"), dict):
        qa["metrics"] = row["metrics"]
        _write_json(qa_path, qa)
    for gate, words in PROFILE_GATES.items():
        for line in verdict[gate]["why"]:
            say(f"    [polish] {difficulty}: {words} outside the profile — {line}")
    return row


def refresh_report(folder, track_id: str, *, profile: str | None = None, stems: str = "off",
                   notes: str = "off", told=(), sliders: dict | None = None,
                   say=print) -> dict:
    """Make `report.json` and the previews in the polished song folder `folder`
    describe the charts that are now in it.

    For each chart the polisher changed: its row is rebuilt from the .ssc
    (`_reread_chart`), and the row it replaces leaves its counts behind as
    `polish.base`. Every chart the polisher looked at gets a `polish` entry
    (status, edits accepted) and its `tech` counters; `report["polish"]` says
    what polished the folder and with which settings. A later section re-roll
    replaces that chart's row, and its `polish` entry goes with it.

    The polished charts are judged by the profile they were polished to, not
    by the generator's own limits: the held-note and pad-flow gates of every
    chart the polisher looked at are the Step Bible's for `profile`, with the
    slider rules of `sliders` (what `polish_song_folder` gave the run), and
    `metrics.gate_rules` says so with the numbers (bible_gates.py).

    A chart that cannot be re-read keeps its old row, marked
    `polish.refreshed: false`, and says so on a line of its own. Returns
    {"refreshed": [difficulty, …], "not_refreshed": {difficulty: why}}.
    Raises only when there is no report.json to rewrite."""
    folder = Path(folder)
    report_path = folder / "report.json"
    report = json.loads(report_path.read_text())
    if not isinstance(report, dict):
        raise ValueError("report.json is not an object")
    summary = _read_json(folder / "polisher" / "summary.json") or {}
    seen = {str(c.get("slot")).lower(): c for c in summary.get("charts") or []
            if isinstance(c, dict)}
    rows = report.get("charts") if isinstance(report.get("charts"), dict) else {}
    refreshed, failed, song = [], {}, None
    rules, doc = _profile_rules(folder, summary, profile or PROFILES[0], stems, notes,
                                sliders, say) if seen else (None, None)
    judged = False
    for difficulty, old in list(rows.items()):
        c = seen.get(str(difficulty).lower())
        if c is None or not isinstance(old, dict):
            continue                                   # not a chart the polisher looked at
        row = dict(old)
        entry = {"status": c.get("status"), "edits_accepted": c.get("edits_accepted")}
        if c.get("status") == "polished":
            entry["base"] = {k: old[k] for k in BASE_COUNTS if k in old}
            before = _tech(c.get("metrics_before"))
            if before:
                entry["base"]["tech"] = before
            say(f"    [polish] {difficulty}: report and previews from the polished chart")
            try:
                song = song or _Song(folder, report, track_id)
                row = _reread_chart(song, difficulty, old)
                refreshed.append(difficulty)
            except Exception as e:  # noqa: BLE001 — the polished chart stands either way
                failed[difficulty] = _describe(e)
                entry["refreshed"] = False
                say(f"    [polish] {difficulty}: report not refreshed — {failed[difficulty]}; "
                    f"its numbers and previews are the chart's before the polish")
        if rules is not None and difficulty not in failed:   # the numbers are the chart's now
            row = _judge_by_profile(folder, difficulty, row, rules, doc,
                                    summary.get("polisher"), say)
            judged = judged or "gate_rules" in (row.get("metrics") or {})
        tech = _tech(c.get("metrics_after"))
        if tech:
            row["tech"] = tech
        row["polish"] = entry
        rows[difficulty] = row

    report["polish"] = {"polisher": summary.get("polisher"), "profile": profile or PROFILES[0],
                        "stems": stems, "notes": notes, "sliders": list(told or ()),
                        "report": "polisher/report.html", "base": "polisher/base"}
    if judged:
        from . import bible_gates
        report["polish"]["gates"] = {"rulebook": bible_gates.RULEBOOK, "bible": rules.version,
                                     "profile": rules.profile,
                                     "judged": list(bible_gates.GATES)}
    if rows:
        from .adapters.stepmania.grammar import ALL_DIFFICULTIES
        meters = [rows[d].get("meter") for d in ALL_DIFFICULTIES
                  if isinstance(rows.get(d), dict)]
        if all(isinstance(m, (int, float)) for m in meters):
            report["meter_monotonic"] = all(a < b for a, b in zip(meters, meters[1:]))
    _write_json(report_path, report)
    return {"refreshed": refreshed, "not_refreshed": failed}


def polish_song_folder(folder, track_id: str, *, profile: str | None = None,
                       stems: str = "off", notes: str = "off",
                       sliders: dict | None = None, refresh: bool = True,
                       on_polished=None) -> dict | None:
    """Polish the exported song folder `folder` in place and print what happened.
    `sliders` (from `sliders_of`) is what the charts were asked for; the
    polisher then works to those numbers. Unless `refresh` is off, report.json
    and the previews are then written again from the polished charts
    (`refresh_report`).

    `on_polished()` is called once the polished charts are in the folder and
    before the report is written again. Rendering the previews takes seconds,
    and the app's Cancel is a kill: whatever must be true of a folder that
    holds polished charts (its credit) is done there, not after this returns.

    Returns {"report", "base", "charts", "refreshed", "not_refreshed"} when the
    charts were polished, None
    when they were not (the one line printed says why). Raises SystemExit(130)
    when the polish was cancelled (Ctrl-C, SIGTERM): the export stands, and the
    engine stops as it would have without a polish stage."""
    folder = Path(folder)
    profile = profile or PROFILES[0]
    out = sys.stdout

    def say(line: str) -> None:
        print(line, file=out, flush=True)

    def not_polished(word: str, why: str) -> None:
        say(f"[polish] {track_id}: {word} — {why}; {UNCHANGED}")

    try:
        import yaml  # noqa: F401 — the polisher reads its config and Bible data with it
    except Exception as e:  # noqa: BLE001 — whatever stops it loading, the export stands
        return not_polished("skipped", f"PyYAML is not installed ({_describe(e)})")
    try:
        from polisher.__main__ import main as polisher_main
    except Exception as e:  # noqa: BLE001
        return not_polished("skipped", f"the polisher cannot be loaded ({_describe(e)})")

    say(f"[polish] {track_id}: profile {profile}, stems {stems}, notes {notes}…")
    told = _told(sliders, profile)
    if told:
        say(f"    [polish] following the sliders: {'; '.join(told)}")
    relay, errors = _Relay(say), io.StringIO()
    code, failure = 0, None
    handlers = _signal_handlers()
    try:
        _forget_saved_base(folder)
        with contextlib.redirect_stdout(relay), contextlib.redirect_stderr(errors):
            code = polisher_main(polisher_argv(folder, profile, stems, notes, sliders))
        relay.close_line()
    except SystemExit as e:                 # argparse, or the command's own early exit
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
        failure = str(e.code) if isinstance(e.code, str) else None
    except Exception as e:  # noqa: BLE001 — a polisher bug must not cost the user the export
        code, failure = 1, _describe(e)
    finally:
        _restore(handlers)

    if relay.cancelled or code == 130:
        say(f"[polish] {track_id}: cancelled — {UNCHANGED}")
        raise SystemExit(130)
    if code:
        said = [l.strip() for l in errors.getvalue().splitlines() if l.strip()]
        why = failure or relay.error or (said[-1] if said else f"the polisher exited with code {code}")
        return not_polished("FAILED", why[len("error: "):] if why.startswith("error: ") else why)

    done = relay.done or {}
    charts = [{"slot": c.get("slot"), "status": c.get("status"),
               "edits_accepted": c.get("edits_accepted")} for c in done.get("charts") or []]
    report = done.get("report") or str(folder / "polisher" / "report.html")
    if on_polished is not None:
        on_polished()
    described = {"refreshed": [], "not_refreshed": {}}
    if refresh:
        try:
            described = refresh_report(folder, track_id, profile=profile, stems=stems,
                                       notes=notes, told=told, sliders=sliders, say=say)
        except Exception as e:  # noqa: BLE001 — the charts are polished; only the report is behind
            described["not_refreshed"] = {"*": _describe(e)}
            say(f"    [polish] report.json not refreshed — {_describe(e)}; "
                f"it describes the charts before the polish")
    edits = ", ".join(f"{c['slot']} {c['edits_accepted']}" for c in charts) or "none"
    say(f"[polish] {track_id}: edits accepted: {edits} -> {_shown(report)}")
    return {"report": report, "base": done.get("base"), "charts": charts, **described}
