"""audio_synth.py — synthetic audio with known answers for the detector tests.

Every sound is built from numpy (a seeded generator for noise), so a test's audio is the same on
every run. Times are given in beats on a constant tempo with beat 0 at `offset_s`.
"""
from __future__ import annotations

import numpy as np
import scipy.signal

SR = 22050


def beat_s(beat: float, bpm: float, offset_s: float = 0.0) -> float:
    return offset_s + beat * 60.0 / bpm


def buffer(dur_s: float) -> np.ndarray:
    return np.zeros(int(round(dur_s * SR)), np.float32)


def add(buf: np.ndarray, sound: np.ndarray, t_s: float, gain: float = 1.0) -> None:
    """Mix `sound` into `buf` starting at `t_s` (clipped to the buffer)."""
    a = int(round(t_s * SR))
    if a >= len(buf) or a + len(sound) <= 0:
        return
    s0 = max(0, -a)
    a = max(0, a)
    n = min(len(sound) - s0, len(buf) - a)
    buf[a:a + n] += (gain * sound[s0:s0 + n]).astype(np.float32)


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def _filter(x: np.ndarray, low: float | None = None, high: float | None = None, order: int = 4) -> np.ndarray:
    """Keep `low`..`high` Hz (either end may be None)."""
    nyq = SR / 2.0
    if low and high:
        sos = scipy.signal.butter(order, [low / nyq, min(0.99, high / nyq)], btype="band", output="sos")
    elif low:
        sos = scipy.signal.butter(order, low / nyq, btype="high", output="sos")
    elif high:
        sos = scipy.signal.butter(order, min(0.99, high / nyq), btype="low", output="sos")
    else:
        return x
    return scipy.signal.sosfilt(sos, x).astype(np.float32)


def _env(n: int, decay_s: float, attack_s: float = 0.001) -> np.ndarray:
    t = np.arange(n) / SR
    env = np.exp(-t / decay_s)
    k = max(1, int(attack_s * SR))
    env[:k] *= np.linspace(0.0, 1.0, k)
    f = min(n, int(0.01 * SR))                       # fade the end out: no click where the sound is cut
    env[n - f:] *= np.linspace(1.0, 0.0, f)
    return env.astype(np.float32)


def click(seed: int = 1, dur_s: float = 0.03) -> np.ndarray:
    """A short broadband tick."""
    n = int(dur_s * SR)
    return 0.8 * _noise(n, seed) * _env(n, 0.006, 0.0005) / 3.0


def kick(dur_s: float = 0.22) -> np.ndarray:
    n = int(dur_s * SR)
    t = np.arange(n) / SR
    f = 45.0 + 90.0 * np.exp(-t / 0.03)
    phase = 2 * np.pi * np.cumsum(f) / SR
    return (0.9 * np.sin(phase) * _env(n, 0.07, 0.002)).astype(np.float32)


def snare(seed: int = 2, dur_s: float = 0.2) -> np.ndarray:
    n = int(dur_s * SR)
    t = np.arange(n) / SR
    body = 0.25 * np.sin(2 * np.pi * 190.0 * t) * _env(n, 0.04)
    rattle = _filter(_noise(n, seed), 250.0, 7000.0) * _env(n, 0.05, 0.001) / 3.0
    return (body + 0.75 * rattle).astype(np.float32)


def hat(seed: int = 3, dur_s: float = 0.06) -> np.ndarray:
    n = int(dur_s * SR)
    return (0.5 * _filter(_noise(n, seed), 6000.0, None) * _env(n, 0.012, 0.0005) / 2.0).astype(np.float32)


def crash(seed: int = 4, dur_s: float = 1.6) -> np.ndarray:
    n = int(dur_s * SR)
    return (0.6 * _filter(_noise(n, seed), 3500.0, None) * _env(n, 0.45, 0.002) / 2.0).astype(np.float32)


def tom(seed: int = 5, dur_s: float = 0.1, hz: float = 900.0) -> np.ndarray:
    """A short mid-band burst: the stroke of a fill or a roll."""
    n = int(dur_s * SR)
    return (0.7 * _filter(_noise(n, seed), 0.5 * hz, 2.2 * hz) * _env(n, 0.02, 0.001) / 2.0).astype(np.float32)


def sine(freq: float, dur_s: float, amp: float = 0.5, attack_s: float = 0.01, release_s: float = 0.03,
         harmonics=(1.0,)) -> np.ndarray:
    n = int(round(dur_s * SR))
    t = np.arange(n) / SR
    y = np.zeros(n)
    for h, a in enumerate(harmonics, start=1):
        y += a * np.sin(2 * np.pi * freq * h * t)
    env = np.ones(n)
    ka, kr = max(1, int(attack_s * SR)), max(1, int(release_s * SR))
    env[:ka] = np.linspace(0, 1, ka)
    env[-kr:] *= np.linspace(1, 0, kr)
    return (amp * y * env / max(1.0, sum(harmonics))).astype(np.float32)


def chord(freqs, dur_s: float, amp: float = 0.4, attack_s: float = 0.05, release_s: float = 0.05,
          harmonics=(1.0, 0.4, 0.2)) -> np.ndarray:
    out = np.zeros(int(round(dur_s * SR)), np.float32)
    for f in freqs:
        out += sine(f, dur_s, amp / len(freqs), attack_s, release_s, harmonics)
    return out


def noise(dur_s: float, seed: int = 9, low: float | None = None, high: float | None = None) -> np.ndarray:
    return _filter(_noise(int(round(dur_s * SR)), seed), low, high) / 3.0


def midi_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


# ------------------------------------------------------------------------------------------------
# small songs
# ------------------------------------------------------------------------------------------------
def click_track(bpm: float, beats, dur_beats: float, offset_s: float = 0.0, tail_s: float = 0.5) -> np.ndarray:
    """Clicks at the given beat positions."""
    buf = buffer(beat_s(dur_beats, bpm, offset_s) + tail_s)
    snd = click()
    for b in beats:
        add(buf, snd, beat_s(b, bpm, offset_s))
    return buf


def drum_bar(buf: np.ndarray, bar: int, bpm: float, offset_s: float = 0.0, *, kicks=(0, 2), snares=(1, 3),
             hats=(0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5), gain: float = 1.0) -> None:
    """One 4/4 bar of kick, snare and hat at the given beats within the bar."""
    k, s, h = kick(), snare(), hat()
    for b in kicks:
        add(buf, k, beat_s(4 * bar + b, bpm, offset_s), gain)
    for b in snares:
        add(buf, s, beat_s(4 * bar + b, bpm, offset_s), 0.8 * gain)
    for b in hats:
        add(buf, h, beat_s(4 * bar + b, bpm, offset_s), 0.7 * gain)


def demo_song(bpm: float = 150.0, offset_s: float = 0.0, stems: bool = False):
    """A ten-bar song with a bit of everything: a drum groove with a 16th fill into bar 4, a busier
    second half that opens with a crash, a bass line, chords, one long lead note and a silent bar.
    Returns the mix, or (mix, {"drums", "bass", "other", "vocals"}) with `stems=True`."""
    dur = beat_s(40, bpm, offset_s) + 0.3
    drums, bass, other, vocals = buffer(dur), buffer(dur), buffer(dur), buffer(dur)
    bar_s = 4 * 60.0 / bpm
    roots = (45, 43, 41, 40, 45, 43, 41, 40)
    for bar in range(8):
        busy = bar >= 4
        drum_bar(drums, bar, bpm, offset_s, kicks=(0, 1, 2, 3) if busy else (0, 2))
        add(bass, sine(midi_hz(roots[bar]), bar_s * 0.96, 0.5, harmonics=(1.0, 0.3)), beat_s(4 * bar, bpm, offset_s))
        triad = [midi_hz(roots[bar] + 12 + k) for k in (0, 4, 7)]
        for half in (0, 2):
            add(other, chord(triad, bar_s * 0.45, 0.25), beat_s(4 * bar + half, bpm, offset_s))
    k = 1
    while k * 0.25 <= 2.0 + 1e-9:                         # the fill: 16ths over the last two beats of bar 3
        add(drums, tom(seed=5 + k % 3), beat_s(16 - k * 0.25, bpm, offset_s), 0.9)
        k += 1
    add(drums, crash(), beat_s(16, bpm, offset_s))
    add(vocals, sine(midi_hz(72), beat_s(4, bpm), 0.35, harmonics=(1.0, 0.5, 0.25)), beat_s(20, bpm, offset_s))
    drum_bar(drums, 9, bpm, offset_s)                     # bar 8 is silent; bar 9 plays again
    add(bass, sine(midi_hz(45), bar_s * 0.9, 0.5, harmonics=(1.0, 0.3)), beat_s(36, bpm, offset_s))
    parts = {"drums": drums, "bass": bass, "other": other, "vocals": vocals}
    mix = drums + bass + other + vocals
    return (mix, parts) if stems else mix
