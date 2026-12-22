"""`beatforge stepforge --chart-model`: the Flow release that charts a song
(chart_model.py). Flow v1.9 is the Flow v1.6 model followed by the polisher,
Flow v1.6 the model's chart as it wrote it; the folder is stamped with the one
that made it. The exporter is the stand-in test_polish_stage.py uses, so no
model runs; the stamps it writes are the engine's own.
"""
from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("yaml")
pytest.importorskip("polisher")

from beatforge import chart_model, config  # noqa: E402
from beatforge.__main__ import build_parser, main  # noqa: E402
from beatforge.adapters.stepmania.serialize import CHART_CREDIT  # noqa: E402
from beatforge.chart_model import FLOW_V16, FLOW_V19  # noqa: E402

from test_polish_stage import TRACK, simfiles, write_song  # noqa: E402

FIELD = re.compile(rb"#(?:CREDIT|DESCRIPTION):[^;]*;")
SM_DESCRIPTION = re.compile(rb"#NOTES:\s*dance-single:\s*([^:]*):")


def engine_song(folder, shift: int = 0, audio: bool = True):
    """The hand-written song folder, stamped the way the engine stamps one."""
    write_song(folder, shift=shift, audio=audio)
    for ext in ("ssc", "sm"):
        path = folder / f"{TRACK}.{ext}"
        text = path.read_text().replace("hand-written", CHART_CREDIT)
        text = text.replace("#MUSIC:", f"#CREDIT:{CHART_CREDIT};\n#MUSIC:", 1)
        if ext == "ssc":
            text = text.replace("#DIFFICULTY:", f"#CREDIT:{CHART_CREDIT};\n#DIFFICULTY:")
        path.write_text(text)
    return folder


def stamps(folder) -> dict:
    """{"song": the #CREDIT of each file's header, "charts": every chart stamp}."""
    ssc = (folder / f"{TRACK}.ssc").read_bytes()
    sm = (folder / f"{TRACK}.sm").read_bytes()
    head, charts = ssc.split(b"#NOTEDATA:", 1)
    return {"song": {FIELD.findall(head)[0].decode(), FIELD.findall(sm)[0].decode()},
            "charts": {m.decode().split(":", 1)[1].rstrip(";") for m in FIELD.findall(charts)}
            | {m.decode() for m in SM_DESCRIPTION.findall(sm)}}


def unstamped(data: bytes) -> bytes:
    """A simfile with every stamp of ours blanked: what must not differ."""
    for stamp in sorted({CHART_CREDIT, FLOW_V16.label, FLOW_V19.label, FLOW_V16.song_credit,
                         FLOW_V19.song_credit}, key=len, reverse=True):
        data = data.replace(stamp.encode(), b"<stamp>")
    return data


# --------------------------------------------------------------------------- #
# The stamp
# --------------------------------------------------------------------------- #
def test_the_two_releases_and_the_default():
    assert list(chart_model.CHART_MODELS) == ["flow-v1.9", "flow-v1.6"]
    assert chart_model.DEFAULT is FLOW_V19 and chart_model.BASE is FLOW_V16
    assert (FLOW_V19.label, FLOW_V19.polish) == ("StepForge Flow v1.9", True)
    assert (FLOW_V16.label, FLOW_V16.polish) == ("StepForge Flow v1.6", False)
    assert FLOW_V19.song_credit == "StepForge Flow v1.9 (AI-generated)"


@pytest.mark.parametrize("model", [FLOW_V19, FLOW_V16])
def test_a_folder_is_stamped_and_nothing_else_changes(tmp_path, model):
    folder = engine_song(tmp_path / TRACK, audio=False)
    exported = simfiles(folder)
    assert stamps(folder) == {"song": {f"#CREDIT:{CHART_CREDIT};"}, "charts": {CHART_CREDIT}}
    changed = chart_model.stamp_folder(folder, model)
    assert [p.name for p in changed] == [f"{TRACK}.sm", f"{TRACK}.ssc"]
    assert stamps(folder) == {"song": {f"#CREDIT:{model.song_credit};"}, "charts": {model.label}}
    assert chart_model.stamps_in(folder) == {model.label}
    stamped = simfiles(folder)
    for ext in ("ssc", "sm"):
        assert unstamped(stamped[ext]) == unstamped(exported[ext]), "a byte outside the stamps moved"
        was, now = exported[ext].split(b"\n"), stamped[ext].split(b"\n")
        assert len(was) == len(now)
        moved = [(a, b) for a, b in zip(was, now) if a != b]
        assert moved and all(CHART_CREDIT.encode() in a and model.label.encode() in b for a, b in moved)
    # every chart: its description in both files, and its own #CREDIT in the .ssc
    assert stamped["ssc"].count(f"#DESCRIPTION:{model.label};".encode()) == 2
    assert stamped["ssc"].count(f"#CREDIT:{model.label};".encode()) == 2
    assert stamped["ssc"].count(f"#CREDIT:{model.song_credit};".encode()) == 1
    assert not list(folder.glob("*.tmp"))
    assert chart_model.stamp_folder(folder, model) == [], "stamping twice changes nothing"


def test_one_stamp_replaces_the_other_and_back(tmp_path):
    folder = engine_song(tmp_path / TRACK, audio=False)
    chart_model.stamp_folder(folder, FLOW_V16)
    as_v16 = simfiles(folder)
    chart_model.stamp_folder(folder, FLOW_V19)
    assert stamps(folder)["charts"] == {FLOW_V19.label}
    chart_model.stamp_folder(folder, FLOW_V16)
    assert simfiles(folder) == as_v16


def test_a_field_someone_else_wrote_is_left_alone(tmp_path):
    folder = write_song(tmp_path / TRACK, audio=False)          # described "hand-written", no #CREDIT
    exported = simfiles(folder)
    assert chart_model.stamp_folder(folder, FLOW_V19) == []
    assert simfiles(folder) == exported
    ssc = folder / f"{TRACK}.ssc"
    ssc.write_bytes(exported["ssc"].replace(b"#MUSIC:", b"#CREDIT:A. Stepper;\r\n#MUSIC:", 1)
                    .replace(b"#DESCRIPTION:hand-written;", f"#DESCRIPTION:{CHART_CREDIT};".encode(), 1))
    chart_model.stamp_folder(folder, FLOW_V19)
    data = ssc.read_bytes()
    assert b"#CREDIT:A. Stepper;\r\n" in data, "a person's credit, and its line ending"
    assert data.count(b"#DESCRIPTION:StepForge Flow v1.9;") == 1
    assert data.count(b"#DESCRIPTION:hand-written;") == 1


def test_the_polishers_saved_chart_is_not_stamped(tmp_path):
    folder = engine_song(tmp_path / TRACK, audio=False)
    base = folder / "polisher" / "base"
    base.mkdir(parents=True)
    (base / f"{TRACK}.ssc").write_bytes((folder / f"{TRACK}.ssc").read_bytes())
    chart_model.stamp_folder(folder, FLOW_V19)
    assert CHART_CREDIT.encode() in (base / f"{TRACK}.ssc").read_bytes()


# --------------------------------------------------------------------------- #
# The command line
# --------------------------------------------------------------------------- #
def test_the_flag_is_optional_and_takes_the_two_releases(capsys):
    a = build_parser().parse_args(["stepforge", "--track", "t"])
    assert a.chart_model is None and a.polish is False
    for model in ("flow-v1.9", "flow-v1.6"):
        assert build_parser().parse_args(["stepforge", "--track", "t", "--chart-model", model]).chart_model == model
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["stepforge", "--track", "t", "--chart-model", "flow-v2"])
    assert e.value.code == 2 and "--chart-model" in capsys.readouterr().err


@pytest.fixture
def flow(tmp_path, monkeypatch):
    """`stepforge` with the chart engines replaced by one that writes the
    hand-written song folder with the engine's stamps and reports itself the
    way the neural engine does, on a Flow model whose version can be set."""
    from beatforge import __main__ as cli
    from beatforge.adapters.stepmania import adapter
    from beatforge.adapters.stepmania.neural import pipeline as neural_pipeline
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "STEPMANIA_DIR", tmp_path / "stepmania")
    monkeypatch.setitem(config.TRACK_CATALOGUE, TRACK, TRACK)
    monkeypatch.delenv("BEATFORGE_ENGINE", raising=False)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    state = {"audio": True, "exports": 0, "mode": "neural", "folder": tmp_path / "stepmania" / TRACK}

    def set_model(version, name=None):
        (model_dir / "model_meta.json").write_text(json.dumps(
            {"version": version, "display_name": name or f"StepForge Flow v{version}"}))
    state["set_model"] = set_model
    set_model("1.6")

    def build_song(track_id, opts, difficulties=None, **kwargs):
        out_dir = config.STEPMANIA_DIR / config.TRACK_CATALOGUE.get(track_id, track_id)
        engine_song(out_dir, audio=state["audio"])
        state["exports"] += 1
        chart = {"notes": 1, "meter": 1, "metrics": {"gates": {"ok": True}}}
        return {"mode": state["mode"], "meter_monotonic": True,
                "charts": {"easy": chart, "hard": chart}, "engine": {"model_dir": str(model_dir)},
                "out": str(out_dir.relative_to(config.REPO_ROOT))}
    monkeypatch.setattr(adapter, "build_song", build_song)
    monkeypatch.setattr(neural_pipeline, "build_song", build_song)
    monkeypatch.setattr(cli, "_neural_engine", lambda a, tag="stepforge": object())
    return state


def recorded(folder) -> dict:
    return json.loads((folder / "report.json").read_text()).get("chart_model")


def test_flow_v19_is_the_model_then_the_polisher(flow, capsys):
    main(["stepforge", "--track", TRACK, "--engine", "neural", "--chart-model", "flow-v1.9",
          "--polish-profile", "ddr"])
    folder = flow["folder"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == f"[polish] {TRACK}: profile ddr, stems off, notes off…"     # no --polish needed
    assert lines[-1].endswith(f" -> stepmania/{TRACK}/polisher/report.html")
    assert stamps(folder) == {"song": {"#CREDIT:StepForge Flow v1.9 (AI-generated);"},
                              "charts": {"StepForge Flow v1.9"}}
    # the chart it was polished from is the v1.6 chart, and says so
    base = folder / "polisher" / "base"
    assert chart_model.stamps_in(base) == {"StepForge Flow v1.6"}
    probe = engine_song(folder.parent / "probe")
    for ext in ("ssc", "sm"):
        assert unstamped((base / f"{TRACK}.{ext}").read_bytes()) == unstamped((probe / f"{TRACK}.{ext}").read_bytes())
    report = json.loads((folder / "report.json").read_text())
    assert report["chart_model"] == {"asked": "flow-v1.9", "id": "flow-v1.9",
                                     "label": "StepForge Flow v1.9", "polished": True}
    assert report["polish"]["profile"] == "ddr"


def test_flow_v16_is_the_models_chart_with_its_name_on_it(flow, capsys):
    main(["stepforge", "--track", TRACK, "--engine", "neural", "--chart-model", "flow-v1.6",
          "--polish-profile", "ddr"])                   # a profile alone asks for nothing
    folder = flow["folder"]
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith("[stepforge] ") and "[polish]" not in out
    assert not (folder / "polisher").exists()
    assert stamps(folder) == {"song": {"#CREDIT:StepForge Flow v1.6 (AI-generated);"},
                              "charts": {"StepForge Flow v1.6"}}
    # byte for byte the export without the flag, the stamps apart
    plain = engine_song(folder.parent / "plain")
    for ext in ("ssc", "sm"):
        stamped, exported = (folder / f"{TRACK}.{ext}").read_bytes(), (plain / f"{TRACK}.{ext}").read_bytes()
        assert stamped != exported and unstamped(stamped) == unstamped(exported)
    assert recorded(folder) == {"asked": "flow-v1.6", "id": "flow-v1.6",
                                "label": "StepForge Flow v1.6", "polished": False}


def test_without_the_flag_nothing_is_stamped(flow, capsys):
    main(["stepforge", "--track", TRACK, "--engine", "neural", "--polish"])
    folder = flow["folder"]
    assert stamps(folder) == {"song": {f"#CREDIT:{CHART_CREDIT};"}, "charts": {CHART_CREDIT}}
    assert recorded(folder) is None
    main(["stepforge", "--track", TRACK, "--engine", "neural"])
    plain = engine_song(folder.parent / "plain")
    assert simfiles(folder) == simfiles(plain)


def test_classic_and_polish_together_are_refused_before_anything_is_charted(flow, capsys):
    with pytest.raises(SystemExit) as e:
        main(["stepforge", "--track", TRACK, "--engine", "neural", "--chart-model", "flow-v1.6", "--polish"])
    assert "--chart-model flow-v1.6" in str(e.value.code) and "drop --polish" in str(e.value.code)
    assert flow["exports"] == 0 and not flow["folder"].exists()


def test_a_polish_that_fails_leaves_a_v16_chart_stamped_v16(flow, capsys):
    flow["audio"] = False                               # the polisher finds no music
    main(["stepforge", "--track", TRACK, "--engine", "neural", "--chart-model", "flow-v1.9"])
    folder = flow["folder"]
    out = capsys.readouterr().out
    assert f"[polish] {TRACK}: FAILED — " in out
    assert stamps(folder)["charts"] == {"StepForge Flow v1.6"}
    assert recorded(folder) == {"asked": "flow-v1.9", "id": "flow-v1.6",
                                "label": "StepForge Flow v1.6", "polished": False}


@pytest.mark.parametrize("stop", [KeyboardInterrupt, RuntimeError])
def test_polished_charts_say_so_before_the_report_is_written_again(flow, capsys, monkeypatch, stop):
    """Writing the report and the previews again takes seconds, and the app's
    Cancel is a kill. Stopped there (or failing there), the folder holds
    polished charts: they are stamped v1.9 by then, and report.json says so."""
    from beatforge import polish_stage
    seen = {}

    def stopped(folder, track_id, **kwargs):
        seen["charts"], seen["model"] = stamps(folder)["charts"], recorded(folder)
        raise stop("stopped")
    monkeypatch.setattr(polish_stage, "refresh_report", stopped)
    argv = ["stepforge", "--track", TRACK, "--engine", "neural", "--chart-model", "flow-v1.9"]
    if stop is KeyboardInterrupt:                       # as close to a kill as a test gets
        with pytest.raises(KeyboardInterrupt):
            main(argv)
    else:
        main(argv)
        assert "report.json not refreshed — RuntimeError: stopped" in capsys.readouterr().out
    folder = flow["folder"]
    v19 = {"asked": "flow-v1.9", "id": "flow-v1.9", "label": "StepForge Flow v1.9", "polished": True}
    assert seen == {"charts": {"StepForge Flow v1.9"}, "model": v19}
    assert stamps(folder) == {"song": {"#CREDIT:StepForge Flow v1.9 (AI-generated);"},
                              "charts": {"StepForge Flow v1.9"}}
    report = json.loads((folder / "report.json").read_text())
    assert report["chart_model"] == v19 and "polish" not in report
    assert chart_model.stamps_in(folder / "polisher" / "base") == {"StepForge Flow v1.6"}


@pytest.mark.parametrize("how,said", [("engine", "the deterministic engine"),
                                      ("model", "StepForge Flow v1.5"),
                                      ("meta", "a Flow model with no readable model_meta.json")])
def test_a_chart_another_engine_or_model_wrote_keeps_its_own_credit(flow, capsys, how, said):
    """The stamp names the Flow v1.6 model. Anything else is polished as
    asked and says once why it carries no release name."""
    argv = ["stepforge", "--track", TRACK, "--chart-model", "flow-v1.9", "--engine"]
    if how == "engine":
        flow["mode"] = "deterministic"
        argv.append("deterministic")
    else:
        argv.append("neural")
        if how == "model":
            flow["set_model"]("1.5")
        else:
            (flow["folder"].parents[1] / "model" / "model_meta.json").unlink()
    main(argv)
    folder = flow["folder"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == (f"[stepforge] {TRACK}: --chart-model flow-v1.9 names StepForge Flow v1.6, and "
                        f"this chart is from {said}; its credit is left as the engine wrote it")
    assert lines[2].startswith(f"[polish] {TRACK}: profile sm_casual")
    assert stamps(folder) == {"song": {f"#CREDIT:{CHART_CREDIT};"}, "charts": {CHART_CREDIT}}
    assert (folder / "polisher" / "report.html").is_file()
    assert recorded(folder) == {"asked": "flow-v1.9", "id": None, "label": None, "polished": False}
