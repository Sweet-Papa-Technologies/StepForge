"""`beatforge stepforge --polish`: the optional last stage (polish_stage.py).

The StepForge Polisher (tools/polisher) has its own tests; these are about the
hook: the flags, that a song folder is polished in place the way the polisher's
own `--in-place` does it, that a NEW export is the new original, the progress
lines the desktop app reads, and that nothing the polisher does can fail the
export. The song is a 24-second synthetic click track with hand-written charts;
the exporter is a stand-in, so no model runs.
"""
from __future__ import annotations

import json
import re
import signal
import sys

import numpy as np
import pytest
import simfile
import soundfile as sf

pytest.importorskip("yaml")
pytest.importorskip("polisher")

from beatforge import config, polish_stage  # noqa: E402
from beatforge.__main__ import build_parser, main  # noqa: E402

TRACK = "polish_click"
BPM, BARS, SR = 120.0, 12, 22050
PANELS = ("1000", "0100", "0010", "0001")

#: `    [polish] hard: round 2: P09_feel (72%)`
PROGRESS_LINE = re.compile(r"^    \[polish\] .+ \((\d{1,3})%\)$")


def click_song(path) -> None:
    """Kick on every beat, a hat between them that gets louder half way, and a
    held tone over bars 4 to 8: enough for every detector to have an answer."""
    rng = np.random.default_rng(5)
    beat = 60.0 / BPM
    n = int((BARS * 4 * beat + 1.0) * SR)
    y = np.zeros(n, np.float32)
    for b in range(BARS * 4):
        k, length = int(b * beat * SR), int(0.09 * SR)
        y[k:k + length] += (np.sin(2 * np.pi * 70 * np.arange(length) / SR)
                            * np.exp(-np.linspace(0, 9, length))).astype(np.float32)
        h, length = int((b + 0.5) * beat * SR), int(0.03 * SR)
        loud = 0.5 if b >= BARS * 2 else 0.25
        y[h:h + length] += (loud * rng.standard_normal(length)
                            * np.exp(-np.linspace(0, 7, length))).astype(np.float32)
    a, z = int(16 * beat * SR), int(32 * beat * SR)
    y[a:z] += (0.2 * np.sin(2 * np.pi * 440 * np.arange(a, z) / SR)).astype(np.float32)
    sf.write(str(path), y / np.abs(y).max(), SR)


def measures(rows_per_bar: int, shift: int = 0) -> str:
    """BARS measures walking the four panels: quarters (4 rows, every other one
    a rest) or 8ths (8 rows). `shift` starts the walk on another panel."""
    out = []
    for m in range(BARS):
        rows = [PANELS[(m + i + shift) % 4] for i in range(rows_per_bar)]
        if rows_per_bar == 4:
            rows = [r if i % 2 == 0 else "0000" for i, r in enumerate(rows)]
        out.append("\n".join(rows))
    return "\n,\n".join(out)


def write_song(folder, shift: int = 0, audio: bool = True):
    """What an export leaves in a song folder: the music, an .ssc and an .sm
    holding the same Easy and Hard charts, and report.json."""
    folder.mkdir(parents=True, exist_ok=True)
    if audio:
        click_song(folder / f"{TRACK}.wav")
    head = (f"#TITLE:Polish Click;\n#ARTIST:Tests;\n#MUSIC:{TRACK}.wav;\n#OFFSET:0.000;\n"
            "#SAMPLESTART:0.000;\n#SAMPLELENGTH:10.000;\n#BPMS:0.000=120.000;\n#STOPS:;\n")
    ssc, sm = "#VERSION:0.83;\n" + head, head
    for diff, meter, rows in (("Easy", 2, 4), ("Hard", 7, 8)):
        notes = measures(rows, shift)
        ssc += ("#NOTEDATA:;\n#STEPSTYPE:dance-single;\n#DESCRIPTION:hand-written;\n"
                f"#DIFFICULTY:{diff};\n#METER:{meter};\n#RADARVALUES:0,0,0,0,0;\n#NOTES:\n{notes}\n;\n")
        sm += (f"#NOTES:\n     dance-single:\n     hand-written:\n     {diff}:\n     {meter}:\n"
               f"     0,0,0,0,0:\n{notes}\n;\n")
    (folder / f"{TRACK}.ssc").write_text(ssc)
    (folder / f"{TRACK}.sm").write_text(sm)
    (folder / "report.json").write_text(json.dumps({"mode": "deterministic", "charts": {}}))
    return folder


def simfiles(folder) -> dict:
    return {ext: (folder / f"{TRACK}.{ext}").read_bytes() for ext in ("ssc", "sm")}


def polish_lines(text: str) -> list:
    return [l for l in text.splitlines() if "[polish]" in l]


@pytest.fixture
def song(tmp_path):
    return write_song(tmp_path / "stepmania" / TRACK)


# --------------------------------------------------------------------------- #
# The flags
# --------------------------------------------------------------------------- #
def test_polish_is_off_unless_asked_for():
    a = build_parser().parse_args(["stepforge", "--track", "t"])
    assert a.polish is False
    assert (a.polish_profile, a.polish_stems, a.polish_notes) == ("sm_casual", "off", "off")
    a = build_parser().parse_args(["stepforge", "--track", "t", "--polish", "--polish-profile",
                                   "itg_tech", "--polish-stems", "demucs", "--polish-notes",
                                   "basic_pitch"])
    assert a.polish is True
    assert (a.polish_profile, a.polish_stems, a.polish_notes) == ("itg_tech", "demucs", "basic_pitch")


@pytest.mark.parametrize("bad", [["--polish-profile", "casual"], ["--polish-stems", "spleeter"],
                                 ["--polish-notes", "on"], ["--polish-profile"]])
def test_an_unknown_polish_choice_is_refused_before_anything_runs(bad, capsys):
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["stepforge", "--track", "t", "--polish", *bad])
    assert e.value.code == 2
    assert "--polish-" in capsys.readouterr().err


def test_the_profiles_offered_are_the_ones_the_polisher_ships():
    from polisher import config as polisher_config
    shipped = {p.stem for p in (polisher_config.DATA / "profiles").glob("*.yaml")}
    assert set(polish_stage.PROFILES) == shipped
    assert polish_stage.PROFILES[0] == polisher_config.defaults()["profile"] == "sm_casual"


@pytest.mark.parametrize("stems,notes", [("off", "off"), ("demucs", "off"), ("demucs", "basic_pitch")])
def test_the_backend_choice_reaches_the_polisher_config(stems, notes, tmp_path):
    """The three choices the app offers. Checked against the polisher's own
    argument parser and config, without running a model backend."""
    from polisher import config as polisher_config
    argv = polish_stage.polisher_argv(tmp_path, "ddr", stems, notes)
    assert argv[:5] == ["polish", str(tmp_path), "--in-place", "--progress-json", "--quiet"]
    assert argv[5:7] == ["--profile", "ddr"]
    sets = [argv[i + 1] for i, x in enumerate(argv) if x == "--set"]
    cfg = polisher_config.resolve(profile="ddr", sets=sets)
    assert cfg["profile"] == "ddr"
    assert cfg["backends"] == {"stems": stems, "notes": notes}
    # no profile named: the polisher's default, said explicitly
    assert polish_stage.polisher_argv(tmp_path)[5:7] == ["--profile", "sm_casual"]


# --------------------------------------------------------------------------- #
# Polishing a song folder in place
# --------------------------------------------------------------------------- #
def test_a_song_folder_is_polished_in_place(song, capsys):
    exported = simfiles(song)
    report_json = (song / "report.json").read_bytes()
    res = polish_stage.polish_song_folder(song, TRACK)
    out = capsys.readouterr()

    # the export is kept, byte for byte, and the song folder holds the polished charts
    base = song / "polisher" / "base"
    assert (base / f"{TRACK}.ssc").read_bytes() == exported["ssc"]
    assert (base / f"{TRACK}.sm").read_bytes() == exported["sm"]
    polished = simfiles(song)
    assert polished["ssc"] != exported["ssc"] and polished["sm"] != exported["sm"]
    for name in ("report.html", "summary.json", "edits.json", "cues.json", "polish.log"):
        assert (song / "polisher" / name).is_file(), name

    # still the same song: both files load, with the charts and the timing they had
    for ext in ("ssc", "sm"):
        was, now = simfile.loads(exported[ext].decode()), simfile.loads(polished[ext].decode())
        assert [c.difficulty for c in now.charts] == [c.difficulty for c in was.charts] == ["Easy", "Hard"]
        assert (now.bpms, now.offset, now.music) == (was.bpms, was.offset, was.music)
        assert any(str(n.notes) != str(w.notes) for n, w in zip(now.charts, was.charts))

    # what the caller is told is what the polisher recorded
    summary = json.loads((song / "polisher" / "summary.json").read_text())
    assert summary["profile"] == "sm_casual"
    assert summary["backends"] == {"stems": "off", "notes": "off"}
    assert res["report"] == str(song / "polisher" / "report.html")
    assert res["base"] == str(base / f"{TRACK}.ssc")
    assert res["charts"] == [{"slot": c["slot"], "status": c["status"], "edits_accepted": c["edits_accepted"]}
                             for c in summary["charts"]]
    assert [c["slot"] for c in res["charts"]] == ["easy", "hard"]
    assert sum(c["edits_accepted"] for c in res["charts"]) > 0

    # the export's own report now says what polished the folder, and keeps what it said
    report = json.loads((song / "report.json").read_text())
    assert report.pop("polish") == {"polisher": summary["polisher"], "profile": "sm_casual",
                                    "stems": "off", "notes": "off", "sliders": [],
                                    "report": "polisher/report.html", "base": "polisher/base"}
    assert report == json.loads(report_json)
    assert res["refreshed"] == [] and res["not_refreshed"] == {}       # it had no chart rows
    assert not (song / "report.json.tmp").exists()
    assert out.err == ""


def test_the_report_can_be_left_as_the_export_wrote_it(song, capsys):
    report_json = (song / "report.json").read_bytes()
    res = polish_stage.polish_song_folder(song, TRACK, refresh=False)
    assert res["refreshed"] == [] and res["not_refreshed"] == {}
    assert (song / "report.json").read_bytes() == report_json


def test_progress_is_printed_as_engine_lines(song, capsys):
    polish_stage.polish_song_folder(song, TRACK, profile="ddr")
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines and all("[polish]" in l for l in lines), "only the stage's own lines"
    assert not any(l.lstrip().startswith("{") for l in lines), "the polisher's JSON events leaked"
    assert lines[0] == f"[polish] {TRACK}: profile ddr, stems off, notes off…"
    edits = json.loads((song / "polisher" / "summary.json").read_text())["charts"]
    assert lines[-1] == (f"[polish] {TRACK}: edits accepted: easy {edits[0]['edits_accepted']}, "
                         f"hard {edits[1]['edits_accepted']} -> {song / 'polisher' / 'report.html'}")

    progress = lines[1:-1]
    percents = [int(PROGRESS_LINE.match(l).group(1)) for l in progress]     # every one matches
    assert percents == sorted(percents) and percents[0] == 0 and percents[-1] == 100
    # the audio, then each difficulty, then done: each is announced, and a couple
    # of hundred steps are thinned to a line every few percent
    seen = [l.split("] ", 1)[1].split(":", 1)[0] for l in progress]
    assert list(dict.fromkeys(seen)) == ["audio", "easy", "hard", "done (100%)"]
    assert len(progress) <= 4 + 100 // polish_stage.PROGRESS_EVERY


def test_the_report_path_is_shown_from_the_repo_root(song, capsys, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", song.parent.parent)
    polish_stage.polish_song_folder(song, TRACK)
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.endswith(f" -> stepmania/{TRACK}/polisher/report.html")


def test_a_new_export_is_the_new_original(song, capsys):
    """The polisher's `--in-place` keeps the first chart it saved and polishes
    from it on every later run. After a new export that chart is the old one."""
    polish_stage.polish_song_folder(song, TRACK)
    first_base = (song / "polisher" / "base" / f"{TRACK}.ssc").read_bytes()
    first_polished = simfiles(song)

    write_song(song, shift=2)                       # the engine exports the song again
    exported = simfiles(song)
    assert exported["ssc"] != first_base
    res = polish_stage.polish_song_folder(song, TRACK)
    assert res is not None
    base = song / "polisher" / "base"
    assert (base / f"{TRACK}.ssc").read_bytes() == exported["ssc"]
    assert (base / f"{TRACK}.sm").read_bytes() == exported["sm"]
    polished = simfiles(song)
    assert polished["ssc"] not in (exported["ssc"], first_polished["ssc"])
    # and it is a polish of the new export: unchanged measures are the new export's
    was = simfile.loads(exported["ssc"].decode())
    now = simfile.loads(polished["ssc"].decode())
    same = sum(a.strip() == b.strip() for w, n in zip(was.charts, now.charts)
               for a, b in zip(str(w.notes).split(","), str(n.notes).split(",")))
    assert same >= BARS, same


def test_the_same_export_polishes_to_the_same_chart(tmp_path, capsys):
    a = write_song(tmp_path / "a" / TRACK)
    polish_stage.polish_song_folder(a, TRACK)
    once = simfiles(a)
    write_song(a)                                   # exported again, the same charts
    polish_stage.polish_song_folder(a, TRACK)
    assert simfiles(a) == once, "a second run polished the polished chart, or is not deterministic"


# --------------------------------------------------------------------------- #
# A polish that cannot happen never costs the export
# --------------------------------------------------------------------------- #
def assert_not_polished(folder, exported, out, word):
    lines = polish_lines(out)
    last = lines[-1]
    assert last.startswith(f"[polish] {TRACK}: {word} — ") and last.endswith("; the exported chart is unchanged")
    assert sum(word in l for l in lines) == 1, "one line says so"
    assert simfiles(folder) == exported
    return last


def test_a_failed_polish_leaves_the_export_alone(tmp_path, capsys):
    folder = write_song(tmp_path / TRACK, audio=False)          # the music is missing
    exported = simfiles(folder)
    assert polish_stage.polish_song_folder(folder, TRACK) is None
    captured = capsys.readouterr()
    last = assert_not_polished(folder, exported, captured.out, "FAILED")
    assert "no audio file" in last
    assert captured.err == ""


def test_a_folder_with_no_simfile_fails_in_one_line(tmp_path, capsys):
    folder = tmp_path / TRACK
    folder.mkdir()
    assert polish_stage.polish_song_folder(folder, TRACK) is None
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "FAILED — no .ssc or .sm file in" in lines[-1]


def test_a_polisher_bug_does_not_fail_the_export(song, capsys, monkeypatch):
    from polisher import pipeline

    def broken(*a, **k):
        raise ZeroDivisionError("float division\nby zero")
    monkeypatch.setattr(pipeline, "polish", broken)
    exported = simfiles(song)
    assert polish_stage.polish_song_folder(song, TRACK) is None
    last = assert_not_polished(song, exported, capsys.readouterr().out, "FAILED")
    assert "ZeroDivisionError: float division by zero" in last


@pytest.mark.parametrize("module,said", [("yaml", "PyYAML is not installed"),
                                         ("polisher.__main__", "the polisher cannot be loaded")])
def test_a_missing_polisher_or_pyyaml_is_said_in_one_line(song, capsys, monkeypatch, module, said):
    monkeypatch.setitem(sys.modules, module, None)              # importing it now raises ImportError
    exported = simfiles(song)
    assert polish_stage.polish_song_folder(song, TRACK) is None
    captured = capsys.readouterr()
    assert captured.out.count("\n") == 1 and captured.err == ""
    assert said in assert_not_polished(song, exported, captured.out, "skipped")
    assert not (song / "polisher").exists()


def test_a_missing_backend_says_what_to_install(song, capsys, monkeypatch):
    """Picking a model backend that is not installed fails the polish, not the
    export, and the line carries the polisher's own advice."""
    from polisher.audio import backends

    def unavailable(kind, name):
        raise backends.BackendUnavailable(f"the {name} backend needs the Python package(s) {name}")
    monkeypatch.setattr(backends, "create", unavailable)
    exported = simfiles(song)
    assert polish_stage.polish_song_folder(song, TRACK, stems="demucs") is None
    last = assert_not_polished(song, exported, capsys.readouterr().out, "FAILED")
    assert "the demucs backend needs" in last


def test_cancelling_the_polish_stops_the_engine_and_keeps_the_export(song, capsys, monkeypatch):
    """Ctrl-C / SIGTERM: the polisher stops between steps and writes nothing;
    the engine then exits the way it would have without a polish stage."""
    from polisher import pipeline

    def cancelled(*a, **k):
        raise pipeline.Cancelled()
    monkeypatch.setattr(pipeline, "polish", cancelled)
    exported = simfiles(song)
    with pytest.raises(SystemExit) as e:
        polish_stage.polish_song_folder(song, TRACK)
    assert e.value.code == 130
    assert simfiles(song) == exported
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"[polish] {TRACK}: cancelled — the exported chart is unchanged")


def test_the_engines_signal_handlers_are_put_back(song, capsys):
    """The polisher's command takes over SIGINT and SIGTERM to cancel cleanly
    and leaves its handlers installed; an engine with more songs to export
    would then ignore Ctrl-C."""
    def mine(signum, frame):
        raise AssertionError("not called")
    before = {s: signal.signal(s, mine) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        polish_stage.polish_song_folder(song, TRACK)
        assert signal.getsignal(signal.SIGINT) is mine
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        for s, h in before.items():
            signal.signal(s, h)


# --------------------------------------------------------------------------- #
# The command line, with a stand-in exporter
# --------------------------------------------------------------------------- #
@pytest.fixture
def exporter(tmp_path, monkeypatch):
    """`stepforge` with both chart engines replaced by one that writes the
    hand-written song folder, so the command runs with no model and no DSP."""
    from beatforge import __main__ as cli
    from beatforge.adapters.stepmania import adapter
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "STEPMANIA_DIR", tmp_path / "stepmania")
    monkeypatch.setitem(config.TRACK_CATALOGUE, TRACK, TRACK)
    monkeypatch.delenv("BEATFORGE_ENGINE", raising=False)
    calls = {"audio": True, "exports": 0}

    def build_song(track_id, opts, difficulties=None, **kwargs):
        out_dir = config.STEPMANIA_DIR / config.TRACK_CATALOGUE.get(track_id, track_id)
        write_song(out_dir, shift=calls["exports"], audio=calls["audio"])
        calls["exports"] += 1
        chart = {"notes": 1, "meter": 1, "metrics": {"gates": {"ok": True}}}
        return {"mode": "stand-in", "meter_monotonic": True, "charts": {"easy": chart, "hard": chart},
                "out": str(out_dir.relative_to(config.REPO_ROOT))}
    monkeypatch.setattr(adapter, "build_song", build_song)
    # the neural path: the same stand-in, and no model to load
    from beatforge.adapters.stepmania.neural import pipeline as neural_pipeline
    monkeypatch.setattr(neural_pipeline, "build_song", build_song)
    monkeypatch.setattr(cli, "_neural_engine", lambda a, tag="stepforge": object())
    calls["folder"] = tmp_path / "stepmania" / TRACK
    return calls


@pytest.mark.parametrize("engine", ["deterministic", "neural"])
def test_cli_polishes_what_it_just_exported(exporter, capsys, engine):
    main(["stepforge", "--track", TRACK, "--engine", engine, "--polish",
          "--polish-profile", "itg_tech"])
    folder = exporter["folder"]
    lines = capsys.readouterr().out.splitlines()
    # the export is announced first (the app's "Previews & save" stage), then the polish
    assert lines[0].startswith(f"[stepforge] {TRACK} (stand-in, mono=True) -> stepmania/{TRACK}")
    assert lines[1] == f"[polish] {TRACK}: profile itg_tech, stems off, notes off…"
    assert all("[polish]" in l for l in lines[1:])
    assert lines[-1].endswith(f" -> stepmania/{TRACK}/polisher/report.html")
    summary = json.loads((folder / "polisher" / "summary.json").read_text())
    assert summary["profile"] == "itg_tech"
    assert (folder / "polisher" / "report.html").is_file()
    assert (folder / f"{TRACK}.ssc").read_bytes() != (folder / "polisher" / "base" / f"{TRACK}.ssc").read_bytes()


def test_cli_without_the_flag_exports_as_it_always_did(exporter, capsys):
    main(["stepforge", "--track", TRACK, "--engine", "deterministic",
          "--polish-profile", "ddr"])                   # a profile alone asks for nothing
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith("[stepforge] ")
    assert not (exporter["folder"] / "polisher").exists()


def test_cli_a_second_export_is_polished_from_itself(exporter, capsys):
    argv = ["stepforge", "--track", TRACK, "--engine", "deterministic", "--polish"]
    main(argv)
    folder = exporter["folder"]
    first_base = (folder / "polisher" / "base" / f"{TRACK}.ssc").read_bytes()
    main(argv)                                          # the stand-in exports a different chart
    second_base = (folder / "polisher" / "base" / f"{TRACK}.ssc").read_bytes()
    assert second_base != first_base
    probe = write_song(folder.parent / "probe", shift=1)
    assert second_base == (probe / f"{TRACK}.ssc").read_bytes()


def test_cli_a_failed_polish_still_exits_cleanly(exporter, capsys):
    exporter["audio"] = False                           # the export has no music to analyse
    main(["stepforge", "--track", TRACK, "--engine", "deterministic", "--polish"])     # no SystemExit
    folder = exporter["folder"]
    out = capsys.readouterr().out
    assert out.startswith("[stepforge] ")
    assert f"[polish] {TRACK}: FAILED — no audio file" in out
    probe = write_song(folder.parent / "probe", audio=False)
    assert simfiles(folder) == simfiles(probe), "the exported chart is what is left in the folder"


# --------------------------------------------------------------------------- #
# The sliders the charts were made with reach the polisher (polisher 0.3.1)
# --------------------------------------------------------------------------- #
def engine_row(notes: int, jumps: int, options: dict | None = None, **style) -> dict:
    """One chart of the neural engine's report: its counts, and what it was
    asked for (a slider left to the model is None)."""
    asked = {f: None for f in ("meter_norm", "nps_norm", "stream_share", "jump_share", "hold_share",
                               "crossover_share", "jack_share", "footswitch_share", "mine_share",
                               "has_stems")}
    asked.update(meter_norm=0.5, **style)
    return {"notes": notes, "jumps": jumps, "meter": 7, "metrics": {"gates": {"ok": True}},
            "engine": {"name": "neural", "preset": None, "style": asked, "options": options or {}}}


def test_the_sliders_are_read_off_the_engines_report():
    report = {"charts": {
        "easy": engine_row(96, 0, {"max_subdivision": 8}, jump_share=0.0, crossover_share=0.0, mine_share=0.02),
        "hard": engine_row(400, 0, {"max_subdivision": 8, "stream": True}, jump_share=0.0,
                           crossover_share=0.15, footswitch_share=0.06)}}
    assert polish_stage.sliders_of(report) == {"charts": {
        "easy": {"style": {"jump_share": 0.0, "crossover_share": 0.0},
                 "options": {"max_subdivision": 8}, "rows": 96, "jumps": 0},
        "hard": {"style": {"jump_share": 0.0, "crossover_share": 0.15, "footswitch_share": 0.06},
                 "options": {"max_subdivision": 8}, "rows": 400, "jumps": 0}}}
    off = {"charts": {"hard": engine_row(400, 30, {"crossovers": False})}}
    assert polish_stage.sliders_of(off)["charts"]["hard"]["options"] == {"crossovers": False}


def test_every_slider_left_to_the_model_passes_nothing():
    report = {"charts": {"easy": engine_row(96, 4), "hard": engine_row(400, 30, mine_share=0.05)}}
    assert polish_stage.sliders_of(report) is None          # mines need no rule: the polisher keeps them
    # an engine with no sliders (the LLM and DSP paths), and no report at all
    assert polish_stage.sliders_of({"charts": {"easy": {"notes": 1, "meter": 1}}}) is None
    assert polish_stage.sliders_of(None) is None and polish_stage.sliders_of({}) is None
    assert "--sliders" not in polish_stage.polisher_argv("x", sliders=None)


def test_the_sliders_reach_the_polisher_config(tmp_path):
    from polisher import config as polisher_config
    sliders = polish_stage.sliders_of({"charts": {"hard": engine_row(400, 0, jump_share=0.0, jack_share=0.0)}})
    argv = polish_stage.polisher_argv(tmp_path, sliders=sliders)
    assert argv[-2] == "--sliders" and json.loads(argv[-1]) == sliders
    sets = [argv[i + 1] for i, x in enumerate(argv) if x == "--set"]
    cfg = polisher_config.resolve(profile="sm_casual", sets=sets, sliders=argv[-1])
    assert cfg["budgets"]["jump"]["per_100_notes"]["hard"] == 0.0
    assert cfg["sliders"]["told"] == ["jump budget from the slider (Hard 0 per 100 arrows)",
                                      "no jacks from the repeats pass"]


def test_a_polish_that_follows_the_sliders_says_so(song, capsys):
    sliders = {"charts": {"easy": {"style": {"jump_share": 0.0}, "options": {}, "rows": 24, "jumps": 0},
                          "hard": {"style": {"jump_share": 0.0}, "options": {"max_subdivision": 8},
                                   "rows": 96, "jumps": 0}}}
    assert polish_stage.polish_song_folder(song, TRACK, sliders=sliders)
    lines = polish_lines(capsys.readouterr().out)
    assert lines[0] == f"[polish] {TRACK}: profile sm_casual, stems off, notes off…"
    assert lines[1] == ("    [polish] following the sliders: jump budget from the slider "
                        "(Easy 0, Hard 0 per 100 arrows); nothing finer than 8ths")
    summary = json.loads((song / "polisher" / "summary.json").read_text())
    assert summary["sliders"] == ["jump budget from the slider (Easy 0, Hard 0 per 100 arrows)",
                                  "nothing finer than 8ths"]
    for path in (song / f"{TRACK}.ssc", song / f"{TRACK}.sm"):      # asked for no jumps: none written
        for chart in simfile.open(str(path)).charts:
            rows = [r for r in str(chart.notes).replace(",", "\n").split() if len(r) == 4]
            assert all(sum(c in "124" for c in r) <= 1 for r in rows)
            if chart.difficulty == "Hard":                          # and nothing finer than 8ths
                assert all(len(m.split()) <= 8 for m in str(chart.notes).split(","))


def test_sliders_the_polisher_refuses_do_not_fail_the_export(song, capsys):
    before = simfiles(song)
    assert polish_stage.polish_song_folder(song, TRACK, sliders={"charts": {"expert": {}}}) is None
    out = capsys.readouterr().out
    assert f"[polish] {TRACK}: FAILED — " in out and "unknown difficulty 'expert'" in out
    assert simfiles(song) == before


@pytest.fixture
def slider_exporter(exporter, monkeypatch):
    """The stand-in exporter, reporting charts that were asked for no jumps."""
    from beatforge.adapters.stepmania import adapter
    from beatforge.adapters.stepmania.neural import pipeline as neural_pipeline
    plain = adapter.build_song

    def build_song(track_id, opts, difficulties=None, **kwargs):
        r = plain(track_id, opts, difficulties, **kwargs)
        r["charts"] = {"easy": engine_row(24, 0, jump_share=0.0), "hard": engine_row(96, 0, jump_share=0.0)}
        return r
    monkeypatch.setattr(adapter, "build_song", build_song)
    monkeypatch.setattr(neural_pipeline, "build_song", build_song)
    return exporter


def test_cli_hands_the_polisher_the_sliders_of_the_export(slider_exporter, capsys):
    main(["stepforge", "--track", TRACK, "--engine", "neural", "--polish"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == ("    [polish] following the sliders: jump budget from the slider "
                        "(Easy 0, Hard 0 per 100 arrows)")
    edits = json.loads((slider_exporter["folder"] / "polisher" / "edits.json").read_text())
    assert edits["config"]["budgets"]["jump"]["per_100_notes"]["hard"] == 0.0
    assert edits["config"]["sliders"]["asked"]["hard"] == {"style": {"jump_share": 0.0}, "options": {},
                                                           "rows": 96, "jumps": 0}


def test_cli_can_be_told_to_ignore_the_sliders(slider_exporter, capsys):
    assert build_parser().parse_args(["stepforge", "--polish"]).polish_sliders == "follow"
    main(["stepforge", "--track", TRACK, "--engine", "neural", "--polish", "--polish-sliders", "ignore"])
    assert "following the sliders" not in capsys.readouterr().out
    edits = json.loads((slider_exporter["folder"] / "polisher" / "edits.json").read_text())
    assert "sliders" not in edits["config"]
    assert edits["config"]["budgets"]["jump"]["per_100_notes"]["hard"] == 7.5



# --------------------------------------------------------------------------- #
# report.json and the previews, from the polished charts
# --------------------------------------------------------------------------- #
#: The hand-written charts: Easy is 2 quarter notes a bar, Hard 8 8ths a bar.
EXPORTED = {"easy": BARS * 2, "hard": BARS * 8}
ENGINE_BLOCK = {"name": "neural", "preset": "casual_flow", "seed": 7, "tau": 0.9,
                "style": {"jump_share": 0.0, "hold_share": None},
                "options": {"max_subdivision": 8}, "rhythm": {"stream": None}}


def rows_of(chart) -> dict:
    """Counts read off a simfile chart's rows, without the engine."""
    rows = [r.strip() for r in str(chart.notes).replace(",", "\n").splitlines() if len(r.strip()) == 4]
    stepped = [r for r in rows if any(c in "124" for c in r)]
    return {"rows": len(stepped), "jumps": sum(sum(c in "124" for c in r) > 1 for r in stepped),
            "heads": sum(c in "24" for r in stepped for c in r)}


def charts_of(folder) -> dict:
    return {c.difficulty.lower(): c for c in simfile.open(str(folder / f"{TRACK}.ssc")).charts}


def with_rows(folder, mode: str, analysis_dir=None):
    """Give the hand-written export the report an engine writes: a row per
    chart, deliberately stale previews and metrics, and (for the older
    engines, which are scored on the DSP's own grid) a cached analysis."""
    rows = {}
    for diff, meter in (("easy", 2), ("hard", 7)):
        rows[diff] = {"notes": EXPORTED[diff], "meter": meter, "jumps": 0, "holds": 0,
                      "repaired": 0, "repair_ok": True, "critic": {"score": 8},
                      "previews": {"png": "from the export"},
                      "metrics": {"gates": {"from_the_export": True}}}
        if mode == "neural":
            rows[diff]["engine"] = dict(ENGINE_BLOCK, difficulty=diff)
    report = {"track_id": TRACK, "mode": mode, "bpm": BPM, "offset": 0.0, "charts": rows,
              "meter_monotonic": True, "files": {"ssc": str(folder / f"{TRACK}.ssc")}}
    if mode == "neural":
        report["engine"] = {"name": "neural", "grid_shift_ms": 0.0, "sync_lead_ms": 0.0}
    (folder / "report.json").write_text(json.dumps(report))
    if analysis_dir is not None:
        from beatforge import dsp
        analysis_dir.mkdir(parents=True, exist_ok=True)
        (analysis_dir / f"{TRACK}.analysis.json").write_text(
            json.dumps(dsp.analyze_signal(str(folder / f"{TRACK}.wav"))))
    return report


@pytest.fixture
def analyses(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BUILD_DIR", tmp_path / "analysis")
    return tmp_path / "analysis"


@pytest.mark.parametrize("mode", ["neural", "deterministic"])
def test_the_report_describes_the_polished_charts(song, analyses, capsys, mode):
    before = with_rows(song, mode, analyses)
    res = polish_stage.polish_song_folder(song, TRACK)
    out = capsys.readouterr().out
    report = json.loads((song / "report.json").read_text())
    summary = {c["slot"]: c for c in json.loads((song / "polisher" / "summary.json").read_text())["charts"]}
    touched = [d for d in ("easy", "hard") if summary[d]["status"] == "polished"]
    assert "hard" in touched
    assert res["refreshed"] == touched and res["not_refreshed"] == {}
    polished, exported = charts_of(song), charts_of(song / "polisher" / "base")
    changed = 0
    for diff in touched:
        assert f"    [polish] {diff}: report and previews from the polished chart" in out
        row, was = report["charts"][diff], before["charts"][diff]
        now = rows_of(polished[diff])
        assert rows_of(exported[diff])["rows"] == EXPORTED[diff]
        # the counters are the polished chart's, counted the engine's way
        # (a jump is one note; so is one whose two panels differ in kind, twice)
        assert now["rows"] <= row["notes"] <= now["rows"] + now["jumps"]
        assert row["jumps"] <= now["jumps"] and row["jumps"] + row["notes"] - now["rows"] == now["jumps"]
        assert row["holds"] >= (now["heads"] > 0)
        assert row["meter"] == was["meter"]
        changed += row["notes"] != was["notes"] or row["holds"] != was["holds"]
        # ... and so are the gates and the previews
        assert "from_the_export" not in row["metrics"]["gates"] and row["metrics"]["gates"]
        # two of the gates are the profile's, not the generator's (bible_gates.py)
        judged = row["metrics"]["gate_rules"]
        assert (judged["rulebook"], judged["profile"], judged["polisher"]) == (
            "step_bible", "sm_casual", report["polish"]["polisher"])
        for gate in ("hold_share", "flow_ceiling"):
            assert row["metrics"]["gates"][gate] is judged[gate]["pass"]
            assert isinstance(judged["generator"][gate], bool) and judged[gate]["rule"]
            assert bool(judged[gate]["why"]) is not judged[gate]["pass"]
        assert judged["hold_share"]["limit"] == {"easy": 11, "hard": 8}[diff]
        assert judged["hold_share"]["holds"] == now["heads"]
        assert judged["hold_share"]["arrows"] == now["rows"] + now["jumps"]
        assert set(row["metrics"]["gates"]) == {"onset_alignment", "panel_balance", "hold_share",
                                                "flow_ceiling", "density_energy"}
        assert row["previews"] != was["previews"]
        for path in row["previews"].values():
            assert (song / path).is_file() and (song / path).parent == song
        # what the chart was before, and what the polisher did to it
        assert row["polish"] == {"status": "polished", "edits_accepted": summary[diff]["edits_accepted"],
                                 "base": {"notes": was["notes"], "meter": was["meter"], "jumps": 0,
                                          "holds": 0, "tech": row["polish"]["base"]["tech"]}}
        assert set(row["tech"]) == set(polish_stage.TECH_COUNTERS) == set(row["polish"]["base"]["tech"])
        assert row["tech"]["crossovers"] == summary[diff]["metrics_after"]["n_crossover"]
        assert row["repair_ok"] is True
        if mode == "deterministic":
            # an older engine's row: everything that is not a measure of the notes is kept
            assert row["critic"] == {"score": 8}
        if mode == "neural":
            assert row["engine"] == dict(ENGINE_BLOCK, difficulty=diff), "what it was generated with"
            assert row["metrics"]["neural"]["notes"] == now["rows"]
            qa = json.loads((song / f"{diff}.qa.json").read_text())
            assert qa["metrics"] == row["metrics"] and qa["engine"] == row["engine"]
    assert changed, "the polish changed no count: the test would pass on a report that was never rewritten"
    assert report["polish"]["profile"] == "sm_casual" and report["mode"] == mode
    assert report["polish"]["gates"] == {"rulebook": "step_bible", "profile": "sm_casual",
                                         "bible": report["polish"]["gates"]["bible"],
                                         "judged": ["hold_share", "flow_ceiling"]}
    assert report["meter_monotonic"] is True and report["track_id"] == TRACK


def test_rereading_a_chart_that_was_not_changed_gives_the_same_counts(song, analyses):
    """The row is rebuilt from the chart in the folder and nothing else: read
    before any polish, it counts the hand-written charts."""
    report = with_rows(song, "neural", analyses)
    reread = polish_stage._Song(song, report, TRACK)
    for diff in ("easy", "hard"):
        row = polish_stage._reread_chart(reread, diff, report["charts"][diff])
        assert (row["notes"], row["jumps"], row["holds"]) == (EXPORTED[diff], 0, 0)
        assert row["bars"] == BARS and row["engine"] == report["charts"][diff]["engine"]


def test_a_chart_the_polisher_left_alone_keeps_its_row(song, analyses, capsys):
    before = with_rows(song, "deterministic", analyses)
    polish_stage.polish_song_folder(song, TRACK, refresh=False)
    summary_path = song / "polisher" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["charts"][0].update(status="unchanged", edits_accepted=0)       # easy
    summary["charts"][1].update(status="polished")
    summary_path.write_text(json.dumps(summary))
    res = polish_stage.refresh_report(song, TRACK, say=lambda line: None)
    assert res == {"refreshed": ["hard"], "not_refreshed": {}}
    easy = json.loads((song / "report.json").read_text())["charts"]["easy"]
    assert easy.pop("polish") == {"status": "unchanged", "edits_accepted": 0}
    assert set(easy.pop("tech")) == set(polish_stage.TECH_COUNTERS)
    # its numbers and previews are the export's; its held-note and pad-flow
    # gates are the profile's, as its polished siblings' are
    metrics = easy.pop("metrics")
    judged = metrics.pop("gate_rules")
    assert judged["profile"] == "sm_casual" and judged["hold_share"]["limit"] == 11
    assert metrics.pop("gates") == {"from_the_export": True, "hold_share": judged["hold_share"]["pass"],
                                    "flow_ceiling": judged["flow_ceiling"]["pass"]}
    assert metrics == {} and before["charts"]["easy"].pop("metrics") == {"gates": {"from_the_export": True}}
    assert easy == before["charts"]["easy"]


def test_the_gates_are_the_generators_when_the_profile_read_is_not_the_runs(song, analyses, capsys):
    """A chart is never judged by limits it was not polished to. The run
    followed a slider; read back without it, the profile is another one, the
    engine says so in one line and leaves the gates it measured."""
    with_rows(song, "neural", analyses)
    asked = {"charts": {d: {"style": {"hold_share": 0.02}, "options": {}, "rows": EXPORTED[d], "jumps": 0}
                        for d in ("easy", "hard")}}
    res = polish_stage.polish_song_folder(song, TRACK, sliders=asked, refresh=False)
    assert res is not None
    capsys.readouterr()
    said = []
    polish_stage.refresh_report(song, TRACK, say=said.append)            # no sliders given
    assert sum("is not the one the charts were polished to" in line for line in said) == 1
    assert any(line.endswith("the generator's own limits stand") for line in said)
    report = json.loads((song / "report.json").read_text())
    assert "gates" not in report["polish"]
    for row in report["charts"].values():
        assert "gate_rules" not in row["metrics"]
    # with what the run was given, the same folder is judged by the profile
    said.clear()
    polish_stage.refresh_report(song, TRACK, sliders=asked, say=said.append)
    report = json.loads((song / "report.json").read_text())
    assert not any("generator's own limits stand" in line for line in said)
    assert report["polish"]["gates"]["profile"] == "sm_casual"
    assert all(row["metrics"]["gate_rules"]["hold_share"]["limit"] != 8 or d != "hard"
               for d, row in report["charts"].items())


def test_a_chart_that_cannot_be_reread_keeps_its_row_and_says_so(song, analyses, capsys):
    """An older engine's chart with no cached analysis to score it against:
    the polished chart stands, the row is the export's, and both say so."""
    before = with_rows(song, "deterministic", analyses)
    for cached in analyses.glob("*.json"):
        cached.unlink()
    exported = simfiles(song)
    res = polish_stage.polish_song_folder(song, TRACK)
    out = capsys.readouterr().out
    assert simfiles(song) != exported
    touched = [c["slot"] for c in res["charts"] if c["status"] == "polished"]
    assert "hard" in touched
    assert sorted(res["not_refreshed"]) == touched and res["refreshed"] == []
    assert out.count("report not refreshed — FileNotFoundError: no cached analysis") == len(touched)
    assert out.splitlines()[-1].startswith(f"[polish] {TRACK}: edits accepted: ")
    report = json.loads((song / "report.json").read_text())
    for diff in touched:
        row = report["charts"][diff]
        assert row["polish"]["refreshed"] is False and row["polish"]["status"] == "polished"
        assert row["notes"] == before["charts"][diff]["notes"]
        assert row["metrics"] == before["charts"][diff]["metrics"]


def test_a_missing_report_does_not_fail_the_polish(song, capsys):
    (song / "report.json").unlink()
    exported = simfiles(song)
    res = polish_stage.polish_song_folder(song, TRACK)
    lines = capsys.readouterr().out.splitlines()
    assert simfiles(song) != exported and list(res["not_refreshed"]) == ["*"]
    assert "report.json not refreshed — FileNotFoundError" in lines[-2]
    assert not (song / "report.json").exists()


def test_the_caller_is_told_when_the_polished_charts_are_in_the_folder(song, analyses, capsys):
    """Once, after the charts are replaced and before the report is written
    again: what a caller stamps there holds even if the run is killed while
    the previews render."""
    with_rows(song, "neural", analyses)
    exported, seen = simfiles(song), []

    def polished():
        seen.append({"charts": simfiles(song),
                     "report": json.loads((song / "report.json").read_text())})
    res = polish_stage.polish_song_folder(song, TRACK, on_polished=polished)
    assert len(seen) == 1
    assert seen[0]["charts"] == simfiles(song) != exported        # the polished charts, already
    assert "polish" not in seen[0]["report"]                       # the report, not yet
    assert "polish" in json.loads((song / "report.json").read_text()) and res["refreshed"]


def test_the_caller_is_not_told_of_a_polish_that_did_not_happen(tmp_path, capsys):
    folder, seen = write_song(tmp_path / "song", audio=False), []
    assert polish_stage.polish_song_folder(folder, TRACK, on_polished=lambda: seen.append(1)) is None
    assert seen == [] and f"[polish] {TRACK}: FAILED" in capsys.readouterr().out


def test_a_rerolled_chart_loses_its_polish_entry():
    """What the app relies on: a section re-roll replaces the chart's whole
    row (pipeline.inpaint_song), so the `polish` entry the refresh put in it
    cannot outlive the chart it was about."""
    import inspect
    from beatforge.adapters.stepmania.neural import pipeline
    source = inspect.getsource(pipeline.inpaint_song)
    assert 'report.setdefault("charts", {})[difficulty] = row' in source
    assert "polish" not in source


def test_three_panels_at_once_are_read_without_the_neural_codec(tmp_path):
    """The keyboard profile may write hands; the codec holds two panels a row."""
    folder = write_song(tmp_path / TRACK, audio=False)
    ssc = folder / f"{TRACK}.ssc"
    text = ssc.read_text()
    first = measures(8).split("\n,\n")[0]
    hand = "\n".join(["1110", "2000", "0001", "3000", "M000", "0110", "0000", "0204\n,\n0300\n0003\n0000\n0000"])
    assert text.count(first) >= 1
    ssc.write_text(text.replace(first, hand, 2))
    chart = charts_of(folder)["hard"]
    placements = polish_stage._plain_placements(chart)
    head = [(p.beat, p.panels, p.kind, p.hold_beats) for p in placements[:7]]
    assert head == [(0.0, (0, 1, 2), "tap", None), (0.5, (0,), "hold", 1.0), (1.0, (3,), "tap", None),
                    (2.0, (0,), "mine", None), (2.5, (1, 2), "tap", None),
                    (3.5, (1,), "hold", 0.5), (3.5, (3,), "roll", 1.5)]
