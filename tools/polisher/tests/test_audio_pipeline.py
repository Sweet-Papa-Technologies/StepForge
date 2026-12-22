"""The audio stage as a whole: the song-map contract, determinism, the cache, detector states,
failures, config errors and the optional backends (design: Correctness tests; FR-12 to FR-15)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from polisher.audio import (REGISTRY, AudioContext, BackendUnavailable, FakeNotes, FakeStems, analyze_audio,
                            detector_defaults, register_backend, songmap, stable_view, timing_digest,
                            unregister_backend)
from polisher.audio import backends as backends_mod
from polisher.audio import settings
from polisher.audio.detectors import by_id
from polisher.model import TPB, default_grid

try:
    from . import audio_synth as S
except ImportError:                                    # tests collected without a package
    import audio_synth as S

BPM = 150.0
BAR = 4 * TPB
IDS = [d.id for d in REGISTRY]
_DEMO: dict = {}


def demo():
    if not _DEMO:
        _DEMO["mix"], _DEMO["parts"] = S.demo_song(BPM, stems=True)
    return _DEMO["mix"]


def ctx():
    return AudioContext.from_array(demo(), S.SR)


def grid(offset_s: float = 0.0):
    return default_grid(BPM, offset_s)


@pytest.fixture(scope="module")
def full():
    """One run with everything on, shared by the tests that only read it."""
    return analyze_audio(ctx(), grid())


@pytest.fixture
def backend():
    made = []

    def make(name, factory, kind="stems"):
        register_backend(name, factory, kind)
        made.append((name, kind))
        return name

    yield make
    for name, kind in made:
        unregister_backend(name, kind)


# ------------------------------------------------------------------------------------------------
# the contract
# ------------------------------------------------------------------------------------------------
def test_registry_matches_the_song_map_contract():
    assert len(IDS) == 14 and set(IDS) == set(songmap.DETECTORS) and IDS[0] == "grid"
    for i, det in enumerate(REGISTRY):
        assert all(n in IDS[:i] for n in det.needs), det.id       # what it needs runs before it
        if det.id != "grid":
            assert tuple(det.fields) == songmap.DETECTOR_FIELDS[det.id]
    defaults = detector_defaults()
    assert set(defaults) == set(IDS) and all(defaults[i]["state"] == "on" for i in IDS)
    defaults["sustain"]["min_beats"] = 99                            # a copy: the next call is unchanged
    assert detector_defaults()["sustain"]["min_beats"] == 2.0


def test_song_map_has_every_field_and_every_item_its_keys(full):
    sm = full
    assert set(sm) == {"meta", "energy"} | set(songmap.LIST_FIELDS)
    meta = sm["meta"]
    assert meta["failures"] == [] and list(meta["detectors"]) == IDS
    assert meta["backends"] == {"stems": "off", "notes": "off"}
    assert meta["sample_rate"] == 22050 and meta["n_beats"] == 41 and meta["n_ticks"] == 41 * TPB
    assert meta["grid"]["bpm_min"] == meta["grid"]["bpm_max"] == BPM
    for det_id, entry in meta["detectors"].items():
        assert entry["state"] == "on" and entry["backend"] == "dsp" and entry["cached"] is False
        assert set(entry) == {"state", "backend", "version", "seconds", "cached", "items"}
    g = grid()
    n_ticks = meta["n_ticks"]
    for name in songmap.LIST_FIELDS:
        assert sm[name] or name == "motifs", name                    # the demo song has some of everything else
        assert meta["detectors"][{"silences": "silence", "sustains": "sustain", "notes": "pitch"}.get(name, name)]["items"] == len(sm[name])
        for item in sm[name]:
            assert 0.0 <= item["confidence"] <= 1.0 and item["backend"] == "dsp"
            if "strength" in item:
                assert 0.0 <= item["strength"] <= 1.0
            if "tick" in item:
                assert 0 <= item["tick"] <= n_ticks and abs(item["time_s"] - g.time(item["tick"])) < 1e-4
            if "start_tick" in item:
                assert 0 <= item["start_tick"] < item["end_tick"] <= n_ticks
                if "start_s" in item:
                    assert abs(item["start_s"] - g.time(item["start_tick"])) < 1e-4
                    assert abs(item["end_s"] - g.time(item["end_tick"])) < 1e-4
    for o in sm["onsets"] + sm["drums"]:
        assert "snap_error_s" in o and o["tick"] % 4 == 0             # on a 16th or a triplet line
    assert json.loads(json.dumps(sm)) == sm                          # plain JSON data, nothing numpy


def test_the_demo_song_is_heard_right(full):
    sm = full
    assert [(f["start_tick"], f["end_tick"], f["rate_snap"]) for f in sm["fills"]] == [(14 * TPB, 4 * BAR, 16)]
    assert [(s["kind"], s["start_tick"], s["end_tick"]) for s in sm["silences"]][0] == ("silence", 8 * BAR, 9 * BAR)
    assert [d["tick"] for d in sm["drums"] if d["kind"] == "crash"] == [4 * BAR]
    assert (4 * BAR, "crash") in {(a["tick"], a["kind"]) for a in sm["accents"]}
    lead = [s for s in sm["sustains"] if s["layer"] == "lead"]
    assert [(s["start_tick"], s["end_tick"], round(s["pitch"])) for s in lead] == [(20 * TPB, 24 * TPB, 72)]
    kicks = {d["tick"] for d in sm["drums"] if d["kind"] == "kick"}
    assert {b * TPB for b in (0, 2, 4, 6, 16, 17, 18, 19)} <= kicks
    assert sm["sections"][0]["start_tick"] == 0 and sm["sections"][-1]["end_tick"] == sm["meta"]["n_ticks"]
    assert (36 * TPB, "hit") in {(a["tick"], a["kind"]) for a in sm["accents"]}   # the first hit after the silence
    assert all(f["grid"] == "straight" and f["swing"] == 0.0 for f in sm["feel"])
    e = sm["energy"]["per_beat"]
    assert len(e) == sm["meta"]["n_beats"] and max(e[32:36]) < min(e[:30])   # the silent bar ranks lowest


# ------------------------------------------------------------------------------------------------
# determinism and the cache
# ------------------------------------------------------------------------------------------------
def test_same_audio_grid_and_config_give_the_same_song_map(full):
    again = analyze_audio(ctx(), grid())
    assert json.dumps(stable_view(again), sort_keys=True) == json.dumps(stable_view(full), sort_keys=True)
    order = {"detectors": {i: {"state": "on"} for i in reversed(IDS)}}     # config order does not matter
    assert stable_view(analyze_audio(ctx(), grid(), order)) == stable_view(full)


def test_audio_from_a_file(tmp_path, full):
    import scipy.signal
    import soundfile as sf
    path = tmp_path / "demo.wav"
    stereo = scipy.signal.resample_poly(demo(), 2, 1).astype(np.float32)     # 44.1 kHz stereo on disk
    sf.write(str(path), np.stack([stereo, stereo], axis=1) * 0.5, 2 * S.SR, subtype="PCM_16")
    sm = analyze_audio(str(path), grid())
    assert sm["meta"]["audio_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert sm["meta"]["sample_rate"] == 22050 and abs(sm["meta"]["duration_s"] - full["meta"]["duration_s"]) < 0.01
    assert stable_view(analyze_audio(str(path), grid())) == stable_view(sm)
    # the same music at another level and sample rate is heard the same way
    for name in ("fills", "silences", "sections"):
        assert [(x["start_tick"], x["end_tick"]) for x in sm[name]] == [(x["start_tick"], x["end_tick"]) for x in full[name]]
    kinds = lambda m: sorted((d["tick"], d["kind"]) for d in m["drums"] if d["kind"] in ("kick", "snare", "crash"))
    assert kinds(sm) == kinds(full)


def cached(sm) -> dict:
    return {i: e["cached"] for i, e in sm["meta"]["detectors"].items()}


def test_cache_is_keyed_on_audio_timing_and_config(tmp_path, full):
    cache = tmp_path / "cache"
    first = analyze_audio(ctx(), grid(), cache_dir=cache)
    assert not any(cached(first).values()) and stable_view(first) == stable_view(full)
    files = sorted(cache.rglob("*.json.gz"))
    assert len(files) == 14 and sum(f.stat().st_size for f in files) < 200_000
    assert {f.parent.name for f in files} == {first["meta"]["audio_sha256"][:16]}

    second = analyze_audio(ctx(), grid(), cache_dir=cache)
    assert all(cached(second).values())
    assert stable_view(second) == stable_view(first)

    # one threshold changed: that detector and whatever needs it run again, the rest is reused
    third = analyze_audio(ctx(), grid(), {"detectors": {"sections": {"max_bars": 8}}}, cache_dir=cache)
    needs_sections = {d.id for d in REGISTRY if "sections" in d.needs}
    assert needs_sections == {"fills", "feel"}
    assert {i for i, hit in cached(third).items() if not hit} == {"sections"} | needs_sections

    # another timing: nothing is reused
    moved = analyze_audio(ctx(), grid(0.01), cache_dir=cache)
    assert not any(cached(moved).values())
    assert moved["meta"]["timing_digest"] != first["meta"]["timing_digest"]

    # other audio: nothing is reused
    other = analyze_audio(AudioContext.from_array(demo()[::-1].copy(), S.SR), grid(), cache_dir=cache)
    assert not any(cached(other).values())

    # a damaged entry is a miss, not an error
    for f in cache.rglob("sustain-*.json.gz"):
        f.write_bytes(b"not gzip")
    healed = analyze_audio(ctx(), grid(), cache_dir=cache)
    assert cached(healed)["sustain"] is False and cached(healed)["onsets"] is True
    assert stable_view(healed) == stable_view(first)


def test_timing_digest():
    a = timing_digest(default_grid(150.0, 0.0), 960)
    assert a == timing_digest(default_grid(150.0, 0.0), 960) and len(a) == 16 and int(a, 16) >= 0
    assert a != timing_digest(default_grid(150.0, 0.002), 960)       # the offset
    assert a != timing_digest(default_grid(150.1, 0.0), 960)         # the tempo
    assert a != timing_digest(default_grid(150.0, 0.0), 1008)        # the length


# ------------------------------------------------------------------------------------------------
# detector states and failures
# ------------------------------------------------------------------------------------------------
def test_off_writes_nothing_and_does_not_run(full):
    sm = analyze_audio(ctx(), grid(), {"detectors": {"sustain": {"state": "off"}, "motifs": "off", "pitch": False}})
    for det_id, field in (("sustain", "sustains"), ("motifs", "motifs"), ("pitch", "notes")):
        assert sm[field] == []
        entry = sm["meta"]["detectors"][det_id]
        assert entry["state"] == "off" and entry["items"] == 0 and entry["seconds"] == 0.0
    for field in ("onsets", "drums", "sections", "fills", "silences", "energy"):
        assert sm[field] == full[field]                              # the others are untouched


def test_bypass_runs_and_measures_but_writes_nothing(full):
    lines = []
    sm = analyze_audio(ctx(), grid(), {"detectors": {"onsets": {"state": "bypass"}}}, log=lines.append)
    entry = sm["meta"]["detectors"]["onsets"]
    assert sm["onsets"] == [] and entry["state"] == "bypass" and entry["items"] == len(full["onsets"])
    assert any("onsets bypassed" in ln and "none written" in ln for ln in lines)
    # what needs onsets runs with nothing to read
    assert sm["motifs"] == [] and {a["kind"] for a in sm["accents"]} == {"crash"}
    assert [(d["tick"], d["kind"]) for d in sm["drums"]] == [(d["tick"], d["kind"]) for d in full["drums"]]
    assert sm["meta"]["failures"] == []


def test_a_failing_detector_is_logged_writes_nothing_and_the_run_goes_on(monkeypatch, tmp_path, full):
    def boom(ctx, grid, cfg, songmap):
        raise RuntimeError("boom")

    monkeypatch.setattr(by_id("onsets"), "run", boom)
    monkeypatch.setattr(by_id("sustain"), "run", lambda ctx, grid, cfg, songmap: {"sustains": [{"start_tick": 0}]})
    lines = []
    cache = tmp_path / "cache"
    sm = analyze_audio(ctx(), grid(), log=lines.append, cache_dir=cache)
    assert [f["detector"] for f in sm["meta"]["failures"]] == ["onsets", "sustain"]
    assert sm["meta"]["failures"][0]["error"] == "RuntimeError: boom"
    assert "confidence" in sm["meta"]["failures"][1]["error"]       # an item without its keys is a failure too
    assert sm["onsets"] == [] and sm["sustains"] == []
    assert sm["meta"]["detectors"]["onsets"]["failed"] is True and sm["meta"]["detectors"]["onsets"]["items"] == 0
    assert sum("FAILED" in ln for ln in lines) == 2
    for field in ("sections", "silences", "fills", "notes"):          # everything independent of them is as usual
        assert sm[field] == full[field]
    assert sm["drums"]                                               # drums needs onsets, and still ran
    assert json.loads(json.dumps(sm)) == sm

    monkeypatch.undo()                                               # a failure is never cached
    good = analyze_audio(ctx(), grid(), cache_dir=cache)
    assert good["meta"]["failures"] == [] and stable_view(good) == stable_view(full)
    assert cached(good)["onsets"] is False and cached(good)["sections"] is True


def test_progress_and_log(full):
    steps, lines = [], []
    analyze_audio(ctx(), grid(), log=lines.append, progress=lambda step, frac: steps.append((step, frac)))
    assert [s for s, _ in steps] == ["load"] + IDS + ["done"]
    fracs = [f for _, f in steps]
    assert fracs == sorted(fracs) and fracs[0] == 0.0 and fracs[-1] == 1.0
    assert sum(ln.startswith("audio: ") for ln in lines) == len(lines) >= 14


# ------------------------------------------------------------------------------------------------
# config
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("config,message", [
    ({"detectors": {"sustains": {"state": "on"}}}, "unknown detector 'sustains'"),
    ({"detectors": {"sustain": {"min_beat": 2}}}, "unknown key 'min_beat'"),
    ({"detectors": {"sustain": {"min_beats": "two"}}}, "sustain.min_beats"),
    ({"detectors": {"sustain": {"state": "maybe"}}}, "state must be one of"),
    ({"detectors": {"grid": {"state": "off"}}}, "cannot be switched off"),
    ({"detectors": {"grid": "bypass"}}, "cannot be switched off"),
    ({"detectors": ["sustain"]}, "config.detectors"),
    ({"genre": "polka"}, "unknown genre 'polka'"),
    ({"backends": {"stems": "spleeter"}}, "unknown backend 'spleeter'"),
    ({"backends": {"lyrics": "off"}}, "unknown backend kind 'lyrics'"),
])
def test_a_wrong_config_is_an_error_before_anything_runs(config, message):
    steps = []
    with pytest.raises(ValueError, match=message):
        analyze_audio(ctx(), grid(), config, progress=lambda step, frac: steps.append(step))
    assert steps == []


def test_thresholds_come_from_defaults_then_genre_then_the_run_config():
    assert settings.resolve(None, IDS)["detectors"]["sustain"]["min_beats"] == 2.0
    assert settings.resolve({"genre": "ambient"}, IDS)["detectors"]["sustain"]["min_beats"] == 4.0
    both = settings.resolve({"genre": "ambient", "detectors": {"sustain": {"min_beats": 3}}}, IDS)
    assert both["detectors"]["sustain"]["min_beats"] == 3 and both["detectors"]["sections"]["max_bars"] == 32
    assert both["backends"] == {"stems": "off", "notes": "off"}
    assert set(settings.genres()) >= {"edm", "rock", "swing", "ambient"}
    for genre in settings.genres():                                  # every genre block names real keys
        assert settings.resolve({"genre": genre}, IDS)["genre"] == genre
    # keys the audio stage does not own are someone else's
    assert settings.resolve({"passes": {"P01": {}}, "seed": 3}, IDS)["genre"] is None


# ------------------------------------------------------------------------------------------------
# optional backends
# ------------------------------------------------------------------------------------------------
def test_a_selected_backend_that_is_not_installed_is_a_clear_error(monkeypatch):
    real = backends_mod.importlib.util.find_spec
    monkeypatch.setattr(backends_mod.importlib.util, "find_spec",
                        lambda name, *a: None if name in ("demucs", "basic_pitch", "torch") else real(name, *a))
    steps = []
    with pytest.raises(BackendUnavailable, match="pip install demucs") as err:
        analyze_audio(ctx(), grid(), {"backends": {"stems": "demucs"}}, progress=lambda s, f: steps.append(s))
    assert steps == [] and isinstance(err.value, RuntimeError)       # before any analysis
    with pytest.raises(BackendUnavailable, match="pip install basic-pitch"):
        analyze_audio(ctx(), grid(), {"backends": {"notes": "basic_pitch"}})
    # "off", False and nothing at all mean the same: the default path asks for no model
    assert analyze_audio(ctx(), grid(), {"backends": {"stems": "off", "notes": False}, "detectors": {
        i: "off" for i in IDS if i != "grid"}})["meta"]["backends"] == {"stems": "off", "notes": "off"}


def test_the_default_path_imports_no_model_library():
    code = ("import sys, polisher.audio; heavy = {'librosa', 'torch', 'numba', 'demucs', 'basic_pitch', 'tensorflow'}"
            " & set(sys.modules); assert not heavy, heavy")
    tools = str(__import__("pathlib").Path(__file__).resolve().parents[2])
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=tools, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_a_run_on_a_stems_backend(backend, tmp_path, full):
    demo()
    made = []

    def factory():
        made.append(FakeStems(_DEMO["parts"]))
        return made[-1]

    name = backend("fake-stems", factory)
    cache = tmp_path / "cache"
    analyze_audio(ctx(), grid(), cache_dir=cache)                    # the DSP run fills the cache first
    sm = analyze_audio(ctx(), grid(), {"backends": {"stems": name}}, cache_dir=cache)
    meta = sm["meta"]
    assert meta["failures"] == [] and meta["backends"] == {"stems": name, "notes": "off"}
    assert made[-1].calls == 1                                       # separated once, for all detectors
    uses = {d.id for d in REGISTRY if d.uses_stems}
    assert {"drums", "sustain", "pitch", "phrases"} <= uses
    for det in REGISTRY:
        entry = meta["detectors"][det.id]
        assert entry["backend"] == (name if det.id in uses else "dsp")
        # a detector on another backend, or reading one, is not served from the DSP run's cache
        reads_stems = det.id in uses or any(n in uses for n in det.needs)
        assert entry["cached"] is (not reads_stems), det.id
    assert {d["backend"] for d in sm["drums"]} == {name}
    assert {o["backend"] for o in sm["onsets"]} == {"dsp"}
    # each stem is its own layer
    assert {"vocal", "bass"} <= {n["layer"] for n in sm["notes"]} <= {"vocal", "lead", "bass"}
    assert {p["layer"] for p in sm["phrases"]} == {"vocal", "lead"}
    vocal = [s for s in sm["sustains"] if s["layer"] == "vocal"]
    assert [(s["start_tick"], s["end_tick"], round(s["pitch"])) for s in vocal] == [(20 * TPB, 24 * TPB, 72)]
    bass = [n for n in sm["notes"] if n["layer"] == "bass"]
    assert [n["start_tick"] for n in bass] == [b * BAR for b in (0, 1, 2, 3, 4, 5, 6, 7, 9)]
    assert [round(n["pitch"]) for n in bass] == [45, 43, 41, 40, 45, 43, 41, 40, 45]
    # the drum stem gives the same kit as the mix did (the fill's toms have no kind of their own)
    kinds = lambda m: sorted((d["tick"], d["kind"]) for d in m["drums"]
                             if d["kind"] in ("kick", "snare", "crash") and d["tick"] % TPB == 0)
    assert kinds(sm) == kinds(full)
    backbeat = {(bar * BAR + beat * TPB, "snare") for bar in (0, 1, 2, 4, 5, 6, 7, 9) for beat in (1, 3)}
    assert backbeat <= set(kinds(sm))
    assert [(f["start_tick"], f["end_tick"]) for f in sm["fills"]] == [(14 * TPB, 4 * BAR)]

    again = analyze_audio(ctx(), grid(), {"backends": {"stems": name}}, cache_dir=cache)
    assert all(cached(again).values()) and stable_view(again) == stable_view(sm)
    assert made[-1].calls == 0                                       # all from the cache: nothing separated


def test_a_run_on_a_notes_backend(backend):
    b = 60.0 / BPM
    notes = [{"start_s": 4 * b + 0.004, "end_s": 8 * b - 0.006, "pitch": 64.0, "layer": "lead", "confidence": 0.9},
             {"start_s": 8 * b, "end_s": 8.5 * b, "pitch": 67.0, "layer": "lead", "confidence": 0.8},
             {"start_s": 12 * b, "end_s": 15 * b, "pitch": 40.0, "layer": "bass", "confidence": 0.6}]
    name = backend("fake-notes", lambda: FakeNotes(notes), kind="notes")
    sm = analyze_audio(ctx(), grid(), {"backends": {"notes": name}, **{"detectors": {
        i: "off" for i in IDS if i not in ("grid", "pitch", "sustain")}}})
    assert sm["meta"]["failures"] == [] and sm["meta"]["backends"]["notes"] == name
    assert [(n["start_tick"], n["end_tick"], n["pitch"], n["layer"], n["confidence"], n["backend"]) for n in sm["notes"]] == [
        (4 * TPB, 8 * TPB, 64.0, "lead", 0.9, name), (8 * TPB, 8 * TPB + 24, 67.0, "lead", 0.8, name),
        (12 * TPB, 15 * TPB, 40.0, "bass", 0.6, name)]
    # the sustain detector takes its lengths from the notes: the two that last two beats or more
    assert [(s["start_tick"], s["end_tick"], s["layer"], s["backend"]) for s in sm["sustains"]] == [
        (4 * TPB, 8 * TPB, "lead", name), (12 * TPB, 15 * TPB, "bass", name)]
