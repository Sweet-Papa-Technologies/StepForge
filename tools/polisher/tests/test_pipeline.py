"""The whole pipeline and the command line on a small made-up song (design: Properties that must
always hold; build-order checks 1, 8, 14 and 15)."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile

import audio_synth as S
from helpers import plain_chart, sig
from polisher import config, pipeline, simio
from polisher.__main__ import main

BPM = 150.0
TOOLS = str(Path(__file__).resolve().parents[2])
_SONG: dict = {}


def _notes(slot: str, bars: int) -> str:
    return simio.notes_text(plain_chart(bars, slot, seed=7 if slot == "hard" else 8))


def ssc(bars: int, warps: str = "") -> str:
    head = (f"#VERSION:0.83;\n#TITLE:Demo;\n#ARTIST:Nobody;\n#MUSIC:demo.wav;\n#OFFSET:0.000000;\n"
            f"#BPMS:0.000000={BPM:.6f};\n#STOPS:;\n#WARPS:{warps};\n// a comment that must survive\n")
    charts = "".join(
        f"\n#NOTEDATA:;\n#STEPSTYPE:dance-single;\n#DESCRIPTION:test;\n#DIFFICULTY:{slot.capitalize()};\n"
        f"#METER:{meter};\n#RADARVALUES:0,0,0,0,0;\n#NOTES:\n{_notes(slot, bars)}\n;\n"
        for slot, meter in (("easy", 3), ("hard", 8)))
    return head + charts


def sm(bars: int) -> str:
    head = f"#TITLE:Demo;\n#ARTIST:Nobody;\n#MUSIC:demo.wav;\n#OFFSET:0.000000;\n#BPMS:0.000000={BPM:.6f};\n#STOPS:;\n"
    charts = "".join(
        f"\n#NOTES:\n     dance-single:\n     test:\n     {slot.capitalize()}:\n     {meter}:\n     0,0,0,0,0:\n"
        f"{_notes(slot, bars)}\n;\n" for slot, meter in (("easy", 3), ("hard", 8)))
    return head + charts


@pytest.fixture()
def song(tmp_path):
    """A song folder: demo.wav, Demo.ssc and Demo.sm with the same Easy and Hard charts."""
    if not _SONG:
        _SONG["mix"] = S.demo_song(BPM)[0] if isinstance(S.demo_song(BPM), tuple) else S.demo_song(BPM)
    mix = _SONG["mix"]
    bars = int(len(mix) / S.SR / (240.0 / BPM)) - 1
    folder = tmp_path / "Demo"
    folder.mkdir()
    soundfile.write(folder / "demo.wav", mix, S.SR)
    (folder / "Demo.ssc").write_text(ssc(bars), encoding="utf-8")
    (folder / "Demo.sm").write_text(sm(bars), encoding="utf-8")
    return folder


def polish(song, out, **kw):
    cfg = config.resolve(profile=kw.pop("profile", None), preset=kw.pop("preset", None), sets=kw.pop("sets", []))
    return pipeline.polish(None, song, cfg, out, kw.pop("difficulty", "all"), cache_dir=song.parent / "cache", **kw)


def test_a_file_read_and_written_with_no_edits_is_the_same_bytes(song):
    for name in ("Demo.ssc", "Demo.sm"):
        doc = simio.load(song / name)
        assert doc.render({}) == (song / name).read_bytes()
        assert [r.slot for r in doc.dance_single()] == ["easy", "hard"]


def test_passthrough_returns_the_input_unchanged(song, tmp_path):
    res = polish(song, tmp_path / "out", preset="passthrough")
    assert Path(res["output"]).read_bytes() == (song / "Demo.ssc").read_bytes()
    assert (tmp_path / "out" / "Demo.sm").read_bytes() == (song / "Demo.sm").read_bytes()
    assert all(c["status"] == "unchanged" and c["edits_accepted"] == 0 for c in res["charts"])


def test_a_run_changes_steps_and_nothing_else(song, tmp_path):
    out = tmp_path / "out"
    res = polish(song, out)
    assert [c["slot"] for c in res["charts"]] == ["easy", "hard"]
    assert any(c["status"] == "polished" for c in res["charts"])
    before, after = simio.load(song / "Demo.ssc"), simio.load(out / "Demo.ssc")
    src, dst = (song / "Demo.ssc").read_text(), (out / "Demo.ssc").read_text()
    assert src.split("#NOTEDATA")[0] == dst.split("#NOTEDATA")[0]              # tags, timing and the comment
    for a, b in zip(before.dance_single(), after.dance_single()):
        assert pipeline._timing_key(a.chart) == pipeline._timing_key(b.chart)
        assert (a.slot, a.meter, a.description) == (b.slot, b.meter, b.description)
        assert b.chart.collisions() == []
    for name in ("summary.json", "cues.json", "edits.json", "songmap.json", "chartmap.json", "report.html",
                 "base/Demo.ssc", "base/Demo.sm", "Demo.sm"):
        assert (out / name).is_file(), name
    assert (out / "base" / "Demo.ssc").read_bytes() == (song / "Demo.ssc").read_bytes()
    assert (song / "Demo.ssc").read_text() == ssc(int(len(_SONG["mix"]) / S.SR / (240.0 / BPM)) - 1)   # input untouched


def test_the_edit_log_explains_the_written_file(song, tmp_path):
    out = tmp_path / "out"
    polish(song, out)
    edits = json.loads((out / "edits.json").read_text())
    before, after = simio.load(song / "Demo.ssc"), simio.load(out / "Demo.ssc")
    for slot in ("easy", "hard"):
        chart = before.ref(slot).chart.copy()
        log = edits["charts"][slot]
        for e in log:
            assert {"id", "cue_id", "pass", "bible_id", "ops", "score_before", "score_after", "accepted", "gates",
                    "reject_reason"} <= set(e)
            if e["accepted"]:
                chart.apply(copy.deepcopy(e["ops"]))
        assert sig(chart) == sig(after.ref(slot).chart)
    cues = json.loads((out / "cues.json").read_text())
    assert {c["status"] for c in cues["hard"]} <= {"unmet", "applied", "rejected", "expressed", "skipped"}
    # every note says where it came from: the base chart, or the pass that added or changed it
    dumped = json.loads((out / "charts.json").read_text())
    for slot in ("easy", "hard"):
        base_keys = set(before.ref(slot).chart.keys())
        notes = dumped[slot]["notes"]
        assert len(notes) == len(after.ref(slot).chart.notes)
        passes = {e["pass"] for e in edits["charts"][slot] if e["accepted"]}
        assert {n["origin"] for n in notes} <= {"base"} | passes
        made = [n for n in notes if n["origin"] != "base"]
        assert made or not passes
        for n in notes:
            if (n["tick"], n["column"], n["type"], n["length_ticks"]) not in base_keys:
                assert n["origin"] != "base", n                # a note the base lacked names its pass
    html = (out / "report.html").read_text()
    assert "<html" in html and "Hard" in html and "http" not in html.replace("http://www.w3.org", "")   # self-contained


def test_one_difficulty_leaves_the_others_byte_for_byte(song, tmp_path):
    out = tmp_path / "out"
    res = polish(song, out, difficulty="hard")
    assert [c["slot"] for c in res["charts"]] == ["hard"]
    easy = lambda text: text.split("#NOTEDATA")[1]
    assert easy((out / "Demo.ssc").read_text()) == easy((song / "Demo.ssc").read_text())


def test_the_sm_twin_gets_the_same_charts(song, tmp_path):
    out = tmp_path / "out"
    res = polish(song, out)
    a, b = simio.load(out / "Demo.ssc"), simio.load(out / "Demo.sm")
    for slot in ("easy", "hard"):
        assert sig(a.ref(slot).chart) == sig(b.ref(slot).chart)
    assert res["sibling"]["charts_changed"] == sum(1 for c in res["charts"] if c["status"] == "polished")


def test_two_runs_write_the_same_bytes_whatever_the_hash_seed(song, tmp_path):
    outs = []
    for seed in ("1", "2"):
        out = tmp_path / f"out{seed}"
        env = {**os.environ, "PYTHONPATH": TOOLS, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "polisher", "polish", str(song), "--out", str(out),
                            "--cache", str(tmp_path / f"cache{seed}"), "--quiet"], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        outs.append(out)
    for name in ("Demo.ssc", "Demo.sm", "edits.json", "cues.json"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes(), name


def test_a_second_polish_changes_little(song, tmp_path):
    first = polish(song, tmp_path / "one")
    again = pipeline.polish(str(song / "demo.wav"), tmp_path / "one" / "Demo.ssc", config.resolve(), tmp_path / "two",
                            cache_dir=song.parent / "cache")
    for a, b in zip(first["charts"], again["charts"]):
        assert b["edits_accepted"] <= max(3, a["edits_accepted"] // 2), (a["slot"], a["edits_accepted"], b["edits_accepted"])


@pytest.mark.parametrize("profile", ["ddr", "itg_tech", "itg_stamina", "sm_casual", "keyboard"])
def test_every_profile_runs_clean(song, tmp_path, profile):
    res = polish(song, tmp_path / "out", profile=profile, write=False)
    assert res["profile"] == profile
    for c in res["charts"]:
        assert not c["hard_check"]["fell_back_to_base"]
        assert c["metrics_after"]["hard_faults"] <= c["metrics_before"]["hard_faults"]
        if profile in ("ddr", "sm_casual", "itg_stamina"):
            assert c["metrics_after"]["mines"] == 0


def test_a_chart_with_warps_is_refused(song, tmp_path):
    (song / "Demo.ssc").write_text(ssc(8, warps="4.000=2.000"), encoding="utf-8")
    (song / "Demo.sm").unlink()
    with pytest.raises(pipeline.PolishError, match="warp"):
        polish(song, tmp_path / "out")


def test_measure_reads_any_simfile(song):
    got = pipeline.measure(song / "Demo.sm", config.resolve())
    assert set(got) == {"easy", "hard"} and got["hard"]["notes"] > got["easy"]["notes"] > 0


# ---- the command line -------------------------------------------------------------------------- #
def test_cli_polish_in_place_keeps_the_original_and_never_stacks(song, tmp_path, capsys):
    original = (song / "Demo.ssc").read_bytes()
    args = ["polish", str(song), "--in-place", "--cache", str(tmp_path / "cache"), "--progress-json", "--quiet"]
    assert main(args) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    done = lines[-1]
    assert done["event"] == "done" and Path(done["report"]).is_file() and Path(done["base"]).read_bytes() == original
    fractions = [e["fraction"] for e in lines if e["event"] == "progress"]
    assert fractions and fractions == sorted(fractions) and fractions[-1] == 1.0
    once = (song / "Demo.ssc").read_bytes()
    assert once != original and (song / "polisher" / "base" / "Demo.sm").is_file()
    assert main(args) == 0                                   # again: from the saved original, not from the output
    capsys.readouterr()
    assert (song / "Demo.ssc").read_bytes() == once
    a, b = simio.load(song / "Demo.ssc"), simio.load(song / "Demo.sm")
    assert sig(a.ref("hard").chart) == sig(b.ref("hard").chart)


def test_cli_in_place_takes_a_chart_made_again_as_the_new_base(song, tmp_path, capsys):
    args = ["polish", str(song), "--in-place", "--cache", str(tmp_path / "cache"), "--quiet"]
    assert main(args) == 0
    first_base = (song / "polisher" / "base" / "Demo.ssc").read_bytes()
    bars = int(len(_SONG["mix"]) / S.SR / (240.0 / BPM)) - 1
    fresh = ssc(bars).replace("#TITLE:Demo;", "#TITLE:Demo again;").encode()      # the generator wrote the song again
    (song / "Demo.ssc").write_bytes(fresh)
    assert main(args) == 0
    capsys.readouterr()
    base = song / "polisher" / "base"
    assert (base / "Demo.ssc").read_bytes() == fresh and (base / "Demo.ssc.previous").read_bytes() == first_base
    assert "#TITLE:Demo again;" in (song / "Demo.ssc").read_text() and (song / "Demo.ssc").read_bytes() != fresh
    assert "changed since the last polish" in (song / "polisher" / "polish.log").read_text()
    assert not list(song.glob("*.polisher-tmp")) and not list(base.glob("*.polisher-tmp"))


def test_cli_hands_back_the_signal_handlers_it_took(song, tmp_path, capsys):
    import signal
    mine = lambda signum, frame: None
    old = signal.signal(signal.SIGTERM, mine)
    try:
        assert main(["polish", str(song), "--out", str(tmp_path / "o"), "--difficulty", "easy",
                     "--cache", str(tmp_path / "cache"), "--quiet"]) == 0
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, old)
    capsys.readouterr()


def test_cli_says_what_is_wrong_and_exits_with_the_right_code(song, tmp_path, capsys):
    assert main(["polish", str(song), "--out", str(tmp_path / "o"), "--set", "pass.P99_nope.state=off"]) == 2
    assert "P99_nope" in capsys.readouterr().err
    assert main(["polish", str(song), "--out", str(tmp_path / "o"), "--profile", "nobody"]) == 2
    capsys.readouterr()
    assert main(["polish", str(tmp_path / "missing"), "--out", str(tmp_path / "o")]) == 1
    capsys.readouterr()
    assert main(["check-bible"]) == 0
    assert "OK" in capsys.readouterr().out
    assert main(["measure", str(song / "Demo.ssc")]) == 0
    assert "flow_cost_per_row" in capsys.readouterr().out


def test_cli_analyze_and_ablate_and_bench_and_blind_pack(song, tmp_path, capsys):
    cache = ["--cache", str(tmp_path / "cache"), "--quiet"]
    assert main(["analyze", str(song), "--out", str(tmp_path / "an"), *cache]) == 0
    assert (tmp_path / "an" / "songmap.json").is_file() and (tmp_path / "an" / "cues.json").is_file()
    assert main(["ablate", str(song), "--difficulty", "hard", "--matrix", "passes,detectors,profiles",
                 "--out", str(tmp_path / "ab"), *cache]) == 0
    rows = json.loads((tmp_path / "ab" / "ablation.json").read_text())["rows"]
    assert {r["variant"] for r in rows} >= {"full", "passthrough", "no P07_accents", "no onsets", "profile keyboard"}
    # one ruler for every row: a variant that wrote the same chart as the full run reads the same,
    # whatever it heard and whichever profile wrote it
    from polisher.ablate import KEY_METRICS
    full = next(r for r in rows if r["variant"] == "full")
    same = [r for r in rows if r["chart_sig"] == full["chart_sig"] and r["variant"] != "full"]
    assert same and any(r["chart_sig"] != full["chart_sig"] for r in rows)
    for r in same:
        assert all(r[k] == full[k] for k in KEY_METRICS), r["variant"]
    off = next(r for r in rows if r["variant"] == "passthrough")
    assert off["cue_coverage"] < full["cue_coverage"] and off["edits_accepted"] == 0
    assert (tmp_path / "ab" / "ablation.html").is_file() and (tmp_path / "ab" / "ablation.csv").is_file()
    assert main(["bench", str(song.parent), "--out", str(tmp_path / "be"), "--workers", "1", *cache]) == 0
    summary = json.loads((tmp_path / "be" / "bench.json").read_text())["summary"]
    assert summary["charts"] == 2 and summary["fell_back"] == 0 and summary["more_hard_faults"] == 0
    pairs = tmp_path / "pairs.txt"
    pairs.write_text("Demo hard bland\nDemo easy\n")
    capsys.readouterr()
    assert main(["blind-pack", str(song.parent), "--pairs", str(pairs), "--out", str(tmp_path / "pk"), "--pack-id", "t1", *cache]) == 0
    key = json.loads((tmp_path / "pk" / "t1.key.json").read_text())
    assert [k["tier"] for k in key] == ["hard", "easy"] and {key[0]["system_a"], key[0]["system_b"]} == {"polished", "base"}
    folders = sorted(p.name for p in (tmp_path / "pk" / "t1").iterdir())
    assert folders == ["01 Hard - Demo [A]", "01 Hard - Demo [B]", "02 Easy - Demo [A]", "02 Easy - Demo [B]"]
    for f in (tmp_path / "pk" / "t1").iterdir():
        doc = simio.load(f)
        assert len(doc.dance_single()) == 1 and "polish" not in (f / "chart.ssc").read_text().lower()
        assert (f / "audio.wav").is_file()
    assert (tmp_path / "pk" / "t1.sheet.csv").read_text().splitlines()[0].startswith("pack_id,player_id,n,title,tier,more_fun")
    # a rebuilt pack can be given a fresh draw of which side is A, with the same polished charts
    import random
    draws = {}
    for seed in range(1, 12):
        rng, got = random.Random(f"t1|{seed}"), []
        for _ in key:
            sides = ["polished", "base"]
            rng.shuffle(sides)
            got.append(sides[0])
        draws[seed] = got
    other = next(sd for sd, got in draws.items() if got != draws[1])
    assert [k["system_a"] for k in key] == draws[1]
    capsys.readouterr()
    assert main(["blind-pack", str(song.parent), "--pairs", str(pairs), "--out", str(tmp_path / "pk2"), "--pack-id", "t1",
                 "--draw-seed", str(other), *cache]) == 0
    key2 = json.loads((tmp_path / "pk2" / "t1.key.json").read_text())
    assert [k["system_a"] for k in key2] == draws[other]
    assert [k["config_digest"] for k in key2] == [k["config_digest"] for k in key]
    assert [sorted((k["notes_a"], k["notes_b"])) for k in key2] == [sorted((k["notes_a"], k["notes_b"])) for k in key]
