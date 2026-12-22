"""Detectors against synthetic audio with known answers (design: Correctness tests, Detectors row)."""
from __future__ import annotations

import numpy as np
import pytest

from polisher.audio import REGISTRY, AudioContext, FakeStems, analyze_audio, register_backend, unregister_backend
from polisher.audio.detectors import by_id
from polisher.model import TPB, Grid, default_grid

try:
    from . import audio_synth as S
except ImportError:                                    # tests collected without a package
    import audio_synth as S

BAR = 4 * TPB


def only(*ids, **overrides) -> dict:
    """A config that runs just these detectors and what they need."""
    need: set = set()

    def add(det_id):
        if det_id not in need:
            need.add(det_id)
            for n in by_id(det_id).needs:
                add(n)

    for det_id in ids:
        add(det_id)
    dets = {d.id: {"state": "on" if d.id in need else "off"} for d in REGISTRY if d.id != "grid"}
    for det_id, over in overrides.items():
        dets[det_id].update(over)
    return {"detectors": dets}


def run(buf, bpm, *ids, offset_s: float = 0.0, grid: Grid | None = None, backends=None, **overrides) -> dict:
    cfg = only(*ids, **overrides)
    if backends:
        cfg["backends"] = backends
    return analyze_audio(AudioContext.from_array(buf, S.SR), grid or default_grid(bpm, offset_s), cfg)


# ------------------------------------------------------------------------------------------------
# onsets
# ------------------------------------------------------------------------------------------------
def test_click_track_onsets_sit_on_the_grid():
    bpm, offset = 120.0, 0.25
    beats = [b / 2 for b in range(32)]                              # every 8th for 16 beats
    sm = run(S.click_track(bpm, beats, 16, offset), bpm, "onsets", offset_s=offset)
    full = [o for o in sm["onsets"] if o["band"] == "full"]
    assert [o["tick"] for o in full] == [int(b * TPB) for b in beats]
    assert all(o["on_grid"] for o in full)
    errs = np.array([o["snap_error_s"] for o in full])
    assert np.abs(errs).max() <= 0.012 and np.abs(errs).mean() <= 0.006
    assert min(o["confidence"] for o in full) >= 0.6
    assert all(o["backend"] == "dsp" and 0.0 <= o["strength"] <= 1.0 for o in sm["onsets"])
    # seconds and ticks agree with the grid
    grid = default_grid(bpm, offset)
    assert all(abs(o["time_s"] - grid.time(o["tick"])) < 1e-4 for o in full)


def test_triplet_clicks_snap_to_the_triplet_grid():
    bpm = 120.0
    beats = [b / 3 for b in range(36)]                              # 12th notes for 12 beats
    sm = run(S.click_track(bpm, beats, 12), bpm, "onsets")
    full = [o for o in sm["onsets"] if o["band"] == "full"]
    assert [o["tick"] for o in full] == [int(round(b * TPB)) for b in beats]
    assert {o["snap"] for o in full if o["tick"] % TPB} == {12}      # recorded as 12th-note lines


def test_an_onset_on_no_line_is_reported_with_low_confidence_not_moved_silently():
    bpm = 120.0
    on = [float(b) for b in range(12)]
    off = [b + 28 / 48 for b in (2, 5, 8)]                          # 42 ms after the 8th line, 42 ms before a 12th
    sm = run(S.click_track(bpm, on + off, 12), bpm, "onsets")
    full = [o for o in sm["onsets"] if o["band"] == "full"]
    stray = [o for o in full if not o["on_grid"]]
    assert len(stray) == 3
    for o in stray:
        assert o["confidence"] <= 0.25 and 0.03 < abs(o["snap_error_s"]) < 0.05
    assert all(o["confidence"] >= 0.6 for o in full if o["on_grid"])


def test_onsets_follow_the_simfile_timing_through_a_tempo_change():
    from beatforge.adapters.stepmania.timing import TimingMap
    grid = Grid(TimingMap(0.1, [(0.0, 120.0), (8.0, 160.0)]))
    beats = list(range(20))
    buf = S.buffer(grid.time(20 * TPB) + 0.5)
    for b in beats:
        S.add(buf, S.click(), grid.time(b * TPB))
    sm = run(buf, 0, "onsets", grid=grid)
    full = [o for o in sm["onsets"] if o["band"] == "full"]
    assert [o["tick"] for o in full] == [b * TPB for b in beats]     # never re-estimated: every click on its beat
    assert sm["meta"]["grid"]["bpm_min"] == 120.0 and sm["meta"]["grid"]["bpm_max"] == 160.0


# ------------------------------------------------------------------------------------------------
# drums
# ------------------------------------------------------------------------------------------------
def drum_song(bpm=125.0):
    buf = S.buffer(S.beat_s(32, bpm) + 1.0)
    for bar in range(8):
        S.drum_bar(buf, bar, bpm, hats=(0.5, 1.5, 2.5, 3.5))
    S.add(buf, S.crash(), S.beat_s(16, bpm))
    return buf


@pytest.fixture
def fake_stems():
    names = []

    def make(name, stems):
        register_backend(name, lambda: FakeStems(stems))
        names.append(name)
        return {"stems": name}

    yield make
    for name in names:
        unregister_backend(name)


@pytest.mark.parametrize("backend", ["dsp", "stems"])
def test_drum_kinds(backend, fake_stems):
    bpm = 125.0
    buf = drum_song(bpm)
    backends = None
    if backend == "stems":                                           # the same test on the stems backend
        bass = S.buffer(len(buf) / S.SR)
        S.add(bass, S.sine(55.0, 12.0, 0.5), 0.5)                    # a bass the drum stem does not contain
        backends = fake_stems("fake-drums", {"drums": buf, "bass": bass})
        buf = buf + bass
    sm = run(buf, bpm, "drums", backends=backends)
    at = {}
    for d in sm["drums"]:
        at.setdefault(d["tick"], set()).add(d["kind"])
        assert d["backend"] == ("dsp" if backend == "dsp" else "fake-drums")
    for bar in range(8):
        for beat, kind in ((0, "kick"), (1, "snare"), (2, "kick"), (3, "snare")):
            assert kind in at.get(bar * BAR + beat * TPB, set()), (bar, beat, kind)
    hat_ticks = [bar * BAR + int(b * TPB) for bar in range(8) for b in (0.5, 1.5, 2.5, 3.5)]
    assert sum("hat" in at.get(t, set()) for t in hat_ticks) >= 0.85 * len(hat_ticks)
    assert "crash" in at[4 * BAR]
    assert [d["tick"] for d in sm["drums"] if d["kind"] == "crash"] == [4 * BAR]
    # nothing on a beat is called a hat, nothing off the beat a kick or a snare
    assert not any(k in at.get(t, set()) for t in hat_ticks for k in ("kick", "snare"))
    assert all(0.0 <= d["confidence"] <= 1.0 for d in sm["drums"])


# ------------------------------------------------------------------------------------------------
# energy and sections
# ------------------------------------------------------------------------------------------------
def test_energy_ranks_follow_loudness_and_density():
    bpm = 150.0
    buf = S.buffer(S.beat_s(32, bpm))
    for b in range(16):                                              # quiet half: soft clicks on the beat
        S.add(buf, S.click(), S.beat_s(b, bpm), 0.2)
    for bar in range(4, 8):                                          # loud half: full kit and a bass
        S.drum_bar(buf, bar, bpm, kicks=(0, 1, 2, 3))
        S.add(buf, S.sine(55.0, S.beat_s(4, bpm), 0.5), S.beat_s(4 * bar, bpm))
    sm = run(buf, bpm, "energy")
    e = sm["energy"]
    assert len(e["per_beat"]) == len(e["raw"]) == sm["meta"]["n_beats"] == 32
    ranks = np.array(e["per_beat"])
    assert ranks.min() >= 0.0 and ranks.max() <= 1.0 and abs(ranks.mean() - 0.5) < 0.02
    assert ranks[18:].min() > ranks[:14].max()                       # every loud beat outranks every quiet one
    assert np.mean(e["raw"][16:]) > np.mean(e["raw"][:16]) + 6.0     # raw is loudness in dB
    assert 0.5 <= e["confidence"] <= 1.0 and e["backend"] == "dsp"


def aaba_song(bpm=240.0):
    a = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]     # Am F C G
    b = [[50, 54, 57], [52, 56, 59], [49, 52, 56], [54, 57, 61]]     # D E C#m F#m
    buf = S.buffer(S.beat_s(64, bpm))

    def part(bar0, chords, **drums):
        for i in range(4):
            S.add(buf, S.chord([S.midi_hz(m) for m in chords[i]], 4 * 60 / bpm * 0.95, 0.35), S.beat_s(4 * (bar0 + i), bpm))
            S.drum_bar(buf, bar0 + i, bpm, **drums)

    part(0, a, hats=(0, 1, 2, 3))
    part(4, a, hats=(0, 1, 2, 3))
    part(8, b, hats=(), kicks=(0, 1, 2, 3), snares=())
    part(12, a, hats=(0, 1, 2, 3))
    return buf


def test_sections_on_an_aaba_song():
    bpm = 240.0
    sm = run(aaba_song(bpm), bpm, "sections")
    secs = sm["sections"]
    # tiling: from tick 0 to the end, no gap, no overlap
    assert secs[0]["start_tick"] == 0 and secs[-1]["end_tick"] == sm["meta"]["n_ticks"]
    assert all(x["end_tick"] == y["start_tick"] for x, y in zip(secs, secs[1:]))
    # the two changes are found, on their 4-bar lines; the two A parts in a row are one section
    assert [s["start_tick"] for s in secs] == [0, 8 * BAR, 12 * BAR]
    assert [s["label"] for s in secs] == ["A", "B", "A"]
    assert [s["repeats"] for s in secs] == [None, None, "S0"]
    assert [s["id"] for s in secs] == ["S0", "S1", "S2"]
    assert all(0.0 <= s["energy_rank"] <= 1.0 and 0.0 <= s["energy"] <= 1.0 for s in secs)
    assert secs[1]["energy_rank"] == 1.0                             # the B part is the loudest (four kicks a bar)


def test_sections_split_at_max_bars_keep_their_label():
    bpm = 240.0
    sm = run(aaba_song(bpm), bpm, "sections", sections={"max_bars": 4})
    secs = sm["sections"]
    assert [s["start_tick"] for s in secs] == [0, 4 * BAR, 8 * BAR, 12 * BAR]
    assert [s["label"] for s in secs] == ["A", "A", "B", "A"]
    assert [s["repeats"] for s in secs] == [None, "S0", None, "S0"]


# ------------------------------------------------------------------------------------------------
# silence
# ------------------------------------------------------------------------------------------------
def test_silence_and_percussion_dropout():
    bpm = 120.0
    buf = S.buffer(S.beat_s(32, bpm))
    S.add(buf, S.chord([220.0, 277.2, 329.6], S.beat_s(16, bpm), 0.3, attack_s=0.3), 0.0)   # a pad, beats 0-16
    for b in list(range(0, 8)) + list(range(12, 16)):                # clicks stop for beats 8-12
        S.add(buf, S.click(), S.beat_s(b, bpm))
    for b in range(20, 32):                                          # nothing at all for beats 16-20
        S.add(buf, S.click(), S.beat_s(b, bpm))
        S.add(buf, S.sine(330.0, 0.2, 0.3), S.beat_s(b, bpm))
    sm = run(buf, bpm, "silence")
    got = {(s["kind"], s["start_tick"], s["end_tick"]) for s in sm["silences"]}
    assert got == {("dropout", 8 * TPB, 12 * TPB), ("silence", 16 * TPB, 20 * TPB)}
    for s in sm["silences"]:
        assert s["confidence"] >= 0.5
        assert abs(s["start_s"] - s["start_tick"] / TPB * 0.5) < 1e-3


def test_no_silence_in_continuous_music_and_no_dropout_before_the_drums_come_in():
    bpm = 120.0
    buf = S.buffer(S.beat_s(24, bpm))
    S.add(buf, S.chord([220.0, 277.2, 329.6], S.beat_s(24, bpm), 0.3), 0.0)
    for b in range(8, 24):                                           # the drums only enter at beat 8
        S.add(buf, S.click(), S.beat_s(b, bpm))
    assert run(buf, bpm, "silence")["silences"] == []


# ------------------------------------------------------------------------------------------------
# sustain and pitch
# ------------------------------------------------------------------------------------------------
def tone_song(bpm=120.0):
    buf = S.buffer(S.beat_s(24, bpm))
    for b in range(24):
        S.add(buf, S.click(), S.beat_s(b, bpm))
    S.add(buf, S.sine(440.0, S.beat_s(4, bpm), 0.4, harmonics=(1, 0.5, 0.25)), S.beat_s(4, bpm))    # A4, beats 4-8
    S.add(buf, S.sine(110.0, S.beat_s(3, bpm), 0.5, harmonics=(1, 0.3)), S.beat_s(12, bpm))         # A2, beats 12-15
    S.add(buf, S.sine(660.0, S.beat_s(1, bpm), 0.4), S.beat_s(18, bpm))                             # one beat: too short
    return buf


def test_a_held_sine_is_a_sustain_at_the_right_ticks_and_pitch():
    bpm = 120.0
    sm = run(tone_song(bpm), bpm, "sustain")
    got = {(s["start_tick"], s["end_tick"], s["layer"]): s for s in sm["sustains"]}
    assert set(got) == {(4 * TPB, 8 * TPB, "lead"), (12 * TPB, 15 * TPB, "bass")}
    assert abs(got[(4 * TPB, 8 * TPB, "lead")]["pitch"] - 69.0) < 0.2
    assert abs(got[(12 * TPB, 15 * TPB, "bass")]["pitch"] - 45.0) < 0.2
    assert all(s["confidence"] >= 0.7 and s["backend"] == "dsp" for s in sm["sustains"])


def test_sustain_min_beats_comes_from_config():
    bpm = 120.0
    assert run(tone_song(bpm), bpm, "sustain", sustain={"min_beats": 3.5})["sustains"][0]["end_tick"] == 8 * TPB
    assert len(run(tone_song(bpm), bpm, "sustain", sustain={"min_beats": 3.5})["sustains"]) == 1
    assert len(run(tone_song(bpm), bpm, "sustain", sustain={"min_beats": 1.0})["sustains"]) == 3


def test_three_tones_held_together_are_one_pad():
    bpm = 120.0
    buf = S.buffer(S.beat_s(12, bpm))
    S.add(buf, S.chord([S.midi_hz(m) for m in (57, 60, 64)], S.beat_s(6, bpm), 0.5, attack_s=0.02), S.beat_s(2, bpm))
    sm = run(buf, bpm, "sustain")
    assert [(s["start_tick"], s["end_tick"], s["layer"], s["pitch"]) for s in sm["sustains"]] == [(2 * TPB, 8 * TPB, "pad", None)]


def test_pitch_tracker_follows_a_melody():
    bpm = 120.0
    melody = [60, 62, 64, 65, 67, 65, 64, 62, 60, 60, 67, 67, 72, 71, 69, 67]
    buf = S.buffer(S.beat_s(12, bpm))
    for b in range(12):
        S.add(buf, S.click(), S.beat_s(b, bpm))
    for i, m in enumerate(melody):                                   # 8th notes from beat 2
        S.add(buf, S.sine(S.midi_hz(m), 0.23, 0.4, harmonics=(1, 0.4, 0.2)), S.beat_s(2 + i * 0.5, bpm))
    S.add(buf, S.sine(S.midi_hz(40), S.beat_s(2, bpm), 0.5, harmonics=(1, 0.3)), S.beat_s(0, bpm))   # a bass note
    sm = run(buf, bpm, "pitch")
    lead = [n for n in sm["notes"] if n["layer"] == "lead"]
    assert [n["start_tick"] for n in lead] == [int((2 + i * 0.5) * TPB) for i in range(len(melody))]
    assert [round(n["pitch"]) for n in lead] == melody
    assert all(n["end_tick"] - n["start_tick"] == TPB // 2 and n["confidence"] >= 0.5 for n in lead)
    bass = [n for n in sm["notes"] if n["layer"] == "bass"]
    assert [(n["start_tick"], n["end_tick"], round(n["pitch"])) for n in bass] == [(0, 2 * TPB, 40)]


# ------------------------------------------------------------------------------------------------
# fills and builds
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bpm,rate", [(120.0, 16), (120.0, 24), (120.0, 32), (160.0, 16), (160.0, 24)])
def test_a_programmed_drum_fill(bpm, rate):
    buf = S.buffer(S.beat_s(16, bpm) + 0.5)
    for bar in range(4):
        S.drum_bar(buf, bar, bpm)
    step = 4.0 / rate
    k = 1
    while k * step <= 2.0 + 1e-9:                                    # two beats of strokes into the bar-2 line
        S.add(buf, S.tom(seed=5 + k % 3), S.beat_s(8 - k * step, bpm), 0.9)
        k += 1
    fills = run(buf, bpm, "fills")["fills"]
    assert [(f["start_tick"], f["end_tick"], f["target_tick"], f["rate_snap"]) for f in fills] == [(6 * TPB, 2 * BAR, 2 * BAR, rate)]
    assert fills[0]["confidence"] >= 0.5 and 0.0 < fills[0]["strength"] <= 1.0


def test_a_steady_groove_has_no_fill():
    bpm = 120.0
    buf = S.buffer(S.beat_s(16, bpm) + 0.5)
    for bar in range(4):
        S.drum_bar(buf, bar, bpm)
        for q in range(16):                                          # 16th toms all the way through: a groove
            S.add(buf, S.tom(), S.beat_s(4 * bar + q * 0.25, bpm), 0.6)
    assert run(buf, bpm, "fills")["fills"] == []


def build_song(bpm=160.0):
    buf = S.buffer(S.beat_s(48, bpm) + 0.5)
    for bar in range(2):
        S.drum_bar(buf, bar, bpm)
    dur = S.beat_s(32, bpm)                                          # beats 8-40: noise growing louder and brighter
    nz = S.noise(dur, seed=11)
    w = np.arange(len(nz)) / len(nz)
    dark = S.noise(dur, seed=11, high=600.0)
    S.add(buf, ((0.05 + 0.5 * w ** 1.5) * ((1 - w) * dark * 3 + w * nz)).astype(np.float32), S.beat_s(8, bpm))
    b = 8.0
    while b < 40:                                                    # ... under a snare that speeds up
        frac = (b - 8) / 32
        S.add(buf, S.snare(), S.beat_s(b, bpm), 0.3 + 0.5 * frac)
        b += 1.0 if frac < 0.5 else (0.5 if frac < 0.75 else 0.25)
    for bar in range(10, 12):                                        # the drop: four on the floor and a bass
        S.drum_bar(buf, bar, bpm, kicks=(0, 1, 2, 3))
        S.add(buf, S.sine(55.0, S.beat_s(4, bpm), 0.6, harmonics=(1, 0.5)), S.beat_s(4 * bar, bpm))
    return buf


def test_a_build_into_a_drop():
    bpm = 160.0
    builds = run(build_song(bpm), bpm, "builds")["builds"]
    assert [(b["start_tick"], b["end_tick"], b["resolves"]) for b in builds] == [(8 * TPB, 40 * TPB, "drop")]
    assert builds[0]["confidence"] >= 0.7 and builds[0]["strength"] >= 0.5


def test_a_build_into_silence_resolves_as_a_dropout():
    bpm = 160.0
    buf = build_song(bpm)
    buf[int(S.beat_s(40, bpm) * S.SR):] = 0.0                        # cut the drop off
    builds = run(buf, bpm, "builds")["builds"]
    assert [(b["start_tick"], b["end_tick"], b["resolves"]) for b in builds] == [(8 * TPB, 40 * TPB, "dropout")]


# ------------------------------------------------------------------------------------------------
# accents, motifs, phrases, feel
# ------------------------------------------------------------------------------------------------
def test_accents_mark_the_crash_and_the_hit_that_stands_out():
    bpm = 125.0
    buf = drum_song(bpm)
    S.add(buf, S.snare(seed=7), S.beat_s(9.5, bpm), 3.0)             # one very loud off-beat hit
    acc = run(buf, bpm, "accents")["accents"]
    kinds = {(a["tick"], a["kind"]) for a in acc}
    assert (4 * BAR, "crash") in kinds
    assert (int(9.5 * TPB), "hit") in kinds
    assert sum(a["kind"] == "hit" for a in acc) <= 3                 # not every onset is an accent
    assert all(a["kind"] in ("crash", "hit", "phrase_start", "phrase_end") for a in acc)


def motif_song(bpm=120.0):
    bar_a = (0, 3, 6, 8, 11, 14)                                     # 16th slots of the two bars of the figure
    bar_b = (0, 2, 3, 8, 10, 12, 13)
    buf = S.buffer(S.beat_s(32, bpm))
    for bar in range(8):
        for beat in range(4):
            S.add(buf, S.kick(), S.beat_s(4 * bar + beat, bpm), 0.8)
        for slot in (bar_a, bar_b)[bar % 2]:
            S.add(buf, S.tom(), S.beat_s(4 * bar + slot * 0.25, bpm))
    return buf, bar_a, bar_b


def test_a_repeated_two_bar_motif():
    bpm = 120.0
    buf, bar_a, bar_b = motif_song(bpm)
    motifs = run(buf, bpm, "motifs")["motifs"]
    two = [m for m in motifs if m["bars"] == 2 and m["layer"] in ("mid", "full")]
    assert len(two) == 1
    m = two[0]
    assert m["occurrences"] == [0, 2 * BAR, 4 * BAR, 6 * BAR]
    beats = (0, 4, 8, 12)                                            # the kick is heard in the mid band too
    assert m["signature"] == [[int(i in bar_a or i in beats) for i in range(16)],
                              [int(i in bar_b or i in beats) for i in range(16)]]
    assert m["confidence"] >= 0.5 and 0.0 < m["strength"] <= 1.0
    # four on the floor is not a motif
    assert not any(m["signature"][0] == [1, 0, 0, 0] * 4 for m in motifs)
    assert all(m["occurrences"] == sorted(m["occurrences"]) and len(m["occurrences"]) >= 3 for m in motifs)
    assert [m["id"] for m in motifs] == [f"M{i}" for i in range(len(motifs))]


def test_phrases_and_a_call_and_response():
    bpm = 120.0
    buf = S.buffer(S.beat_s(32, bpm))
    for b in range(32):
        S.add(buf, S.click(), S.beat_s(b, bpm))
    call = [60, 62, 64, 65, 67, 65, 64, 62]
    answer = [70, 68, 66, 63, 61, 63, 66, 68]
    for start, notes in ((2, call), (8, answer), (18, call), (24, answer)):
        for i, m in enumerate(notes):                                # four beats of 8th notes each
            S.add(buf, S.sine(S.midi_hz(m), 0.23, 0.4, harmonics=(1, 0.4, 0.2)), S.beat_s(start + i * 0.5, bpm))
    ph = run(buf, bpm, "phrases")["phrases"]
    assert [(p["start_tick"], p["end_tick"]) for p in ph] == [(2 * TPB, 6 * TPB), (8 * TPB, 12 * TPB),
                                                              (18 * TPB, 22 * TPB), (24 * TPB, 28 * TPB)]
    assert [p["answers"] for p in ph] == [None, "P0", None, "P2"]
    assert [p["id"] for p in ph] == ["P0", "P1", "P2", "P3"]
    assert all(p["confidence"] >= 0.5 and p["layer"] == "harmonic" for p in ph)


def hat_song(bpm, off_beat: float):
    buf = S.buffer(S.beat_s(32, bpm))
    for b in range(32):
        S.add(buf, S.kick(), S.beat_s(b, bpm), 0.8)
        S.add(buf, S.hat(), S.beat_s(b, bpm))
        S.add(buf, S.hat(seed=8), S.beat_s(b + off_beat, bpm), 0.8)
    return buf


def test_a_swung_hat_pattern_is_a_triplet_feel():
    bpm = 120.0
    swung = run(hat_song(bpm, 2 / 3), bpm, "feel")["feel"]
    assert len(swung) == 1 and swung[0]["grid"] == "triplet" and swung[0]["swing"] > 0.8
    assert swung[0]["start_tick"] == 0 and swung[0]["confidence"] >= 0.5
    straight = run(hat_song(bpm, 0.5), bpm, "feel")["feel"]
    assert straight[0]["grid"] == "straight" and straight[0]["swing"] == 0.0
    half = run(hat_song(bpm, 0.58), bpm, "feel")["feel"]             # a light swing: between the two
    assert 0.2 < half[0]["swing"] < 0.8


def test_syncopation_is_the_share_of_onset_weight_off_the_beat():
    bpm = 120.0

    def song(slots):
        buf = S.buffer(S.beat_s(16, bpm))
        for bar in range(4):
            for slot in slots:
                S.add(buf, S.snare(), S.beat_s(4 * bar + slot * 0.25, bpm))
        return buf

    on_beat = run(song((0, 4, 8, 12)), bpm, "feel")["feel"][0]["syncopation"]
    mixed = run(song((0, 3, 6, 8, 11, 14)), bpm, "feel")["feel"][0]["syncopation"]
    assert on_beat == 0.0 and 0.5 < mixed < 0.8
