"""context.py — the audio a run listens to and every feature the detectors share.

`AudioContext` holds a mono 22.05 kHz float32 signal and computes its features on first use:

  * a fast spectrogram (short window, ~12 ms frames) for onsets, drums and envelopes, split into
    harmonic and percussive parts (the `hpss` helper of the design) and reduced at once to band
    powers, so the full-size matrices never stay in memory;
  * a tonal spectrogram (long window) reduced to a peak-based pitch salience map and chroma;
  * per-frame loudness and brightness.

`component` is "full", "harm" or "perc". A stem from the stems backend is its own context with
`split=False`: all three components are the stem itself.

`ctx.beat_view(grid)` is the beat-synchronous view: beat and bar lines from the simfile's timing
(never estimated) and any frame curve averaged between them.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from ..model import TPB, Grid
from . import dsp
from .settings import analysis_defaults

SR = 22050
BANDS = ("low", "mid", "high", "full")
COMPONENTS = ("full", "harm", "perc")
STEMS = ("drums", "bass", "vocals", "other")


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_mono_sr(y: np.ndarray, sr: int, target: int) -> np.ndarray:
    import scipy.signal
    y = np.asarray(y, np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1 if y.shape[1] <= 8 else 0, dtype=np.float32)
    if int(sr) != target:
        g = math.gcd(int(sr), target)
        y = scipy.signal.resample_poly(y, target // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(y, np.float32)


class AudioContext:
    def __init__(self, y: np.ndarray, sr: int, sha256: str, *, path: str | None = None,
                 name: str = "mix", split: bool = True, params: dict | None = None, gain: float = 1.0):
        self.y = np.ascontiguousarray(y, np.float32)
        self.gain = float(gain)                  # what the source samples were multiplied by
        self.sr = int(sr)
        self.sha256 = sha256
        self.path = path
        self.name = name
        self.split = bool(split)
        self.params = dict(analysis_defaults())
        if params:
            self.params.update(params)
        self.duration_s = len(self.y) / float(self.sr)
        self.hop = int(self.params["hop"])
        self.n_fft = int(self.params["n_fft"])
        self.frame_rate = self.sr / self.hop
        self.n_frames = 1 + len(self.y) // self.hop
        self.tonal_hop = int(self.params["tonal_hop"])
        self.tonal_rate = self.sr / self.tonal_hop
        self.midi_lo = int(self.params["midi_lo"])
        self.midi_hi = int(self.params["midi_hi"])
        # backends (set by analyze_audio)
        self.stems_backend = "off"
        self.notes_backend = "off"
        self._stems = None
        self._stems_provider = None
        self._notes = None
        self._notes_provider = None
        self._cache: dict = {}
        self._views: dict = {}

    # ---- construction ---------------------------------------------------------------------- #
    @classmethod
    def from_file(cls, path, params: dict | None = None) -> "AudioContext":
        import soundfile as sf
        path = str(path)
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = _to_mono_sr(y.mean(axis=1, dtype=np.float32), sr, SR)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak > 0:
            y /= np.float32(peak)
        return cls(y, SR, file_sha256(path), path=path, params=params, gain=1.0 / peak if peak > 0 else 1.0)

    @classmethod
    def from_array(cls, y, sr: int, *, sha256: str | None = None, normalize: bool = True,
                   name: str = "mix", split: bool = True, params: dict | None = None) -> "AudioContext":
        """A context from samples (mono, or frames x channels). `normalize=False` keeps the level,
        which is what a stem needs: it is quiet when the instrument is quiet."""
        y = _to_mono_sr(np.array(y, np.float32), sr, SR)
        gain = 1.0
        if normalize:
            peak = float(np.max(np.abs(y))) if len(y) else 0.0
            if peak > 0:
                y = y / np.float32(peak)
                gain = 1.0 / peak
        if sha256 is None:
            h = hashlib.sha256()
            h.update(f"{SR}:{len(y)}:".encode())
            h.update(np.ascontiguousarray(y, np.float32).tobytes())
            sha256 = h.hexdigest()
        return cls(y, SR, sha256, name=name, split=split, params=params, gain=gain)

    # ---- backends -------------------------------------------------------------------------- #
    def attach_stems(self, backend: str, provider) -> None:
        """`provider()` returns {"drums" | "bass" | "vocals" | "other": AudioContext}; it is called
        the first time a detector asks for a stem, so a fully cached run never separates."""
        self.stems_backend = backend
        self._stems_provider = provider
        self._stems = None

    @property
    def stems(self) -> dict | None:
        if self._stems is None and self._stems_provider is not None:
            self._stems = dict(self._stems_provider())
        return self._stems

    def attach_notes(self, backend: str, provider) -> None:
        """`provider()` returns [{"start_s", "end_s", "pitch", "confidence", "layer"}, ...]."""
        self.notes_backend = backend
        self._notes_provider = provider
        self._notes = None

    @property
    def backend_notes(self) -> list | None:
        if self._notes is None and self._notes_provider is not None:
            self._notes = list(self._notes_provider())
        return self._notes

    def source(self, role: str) -> tuple:
        """(context, component, backend) to listen to for `role`: "mix", "drums", "bass",
        "vocals" or "harmonic". Without stems the drums are the percussive part of the mix and
        everything pitched is the harmonic part; "vocals" has no source (None)."""
        if role == "mix":
            return self, "full", "dsp"
        stems = self.stems
        if stems:
            key = "other" if role == "harmonic" else role
            if key in stems:
                return stems[key], "full", self.stems_backend
        if role == "drums":
            return self, "perc", "dsp"
        if role in ("harmonic", "bass"):
            return self, "harm", "dsp"
        return None, None, "dsp"

    def melodic_sources(self) -> list:
        """[(layer, context, component, backend)] of every pitched signal, in a fixed order."""
        stems = self.stems
        if stems:
            out = []
            for key, layer in (("vocals", "vocal"), ("other", "lead"), ("bass", "bass")):
                if key in stems:
                    out.append((layer, stems[key], "full", self.stems_backend))
            if out:
                return out
        return [("harmonic", self, "harm", "dsp")]

    # ---- the fast spectrogram, as band powers ----------------------------------------------- #
    def _fast(self) -> dict:
        if "fast" not in self._cache:
            p = self.params
            mag = dsp.stft_mag(self.y, self.n_fft, self.hop)
            edges, centre = dsp.band_edges(self.sr, self.n_fft, float(p["band_fmin_hz"]),
                                           float(p["band_fmax_hz"]), int(p["bands_per_octave"]))
            out = {"centre": centre, "edges": edges,
                   "width_hz": np.diff(edges) * (self.sr / self.n_fft),
                   "full": dsp.band_power(mag, edges)}
            if self.split:
                hz = self.sr / self.n_fft
                k_t = int(round(float(p["hpss_time_s"]) * self.frame_rate)) | 1
                k_f = int(round(float(p["hpss_freq_hz"]) / hz)) | 1
                harm, perc = dsp.hpss(mag, k_t, k_f)
                del mag
                out["harm"] = dsp.band_power(harm, edges)
                del harm
                out["perc"] = dsp.band_power(perc, edges)
                del perc
            else:
                del mag
                out["harm"] = out["perc"] = out["full"]
            amp = np.sqrt(out["full"])
            out["ref"] = max(float(np.percentile(amp, 99.0)) if amp.size else 0.0,
                             float(p["flux_floor"]))
            del amp
            self._cache["fast"] = out
        return self._cache["fast"]

    @property
    def band_centres(self) -> np.ndarray:
        return self._fast()["centre"]

    @property
    def band_widths(self) -> np.ndarray:
        return self._fast()["width_hz"]

    def band_mask(self, band: str) -> np.ndarray:
        c = self.band_centres
        lo, hi = float(self.params["low_max_hz"]), float(self.params["high_min_hz"])
        if band == "low":
            return c < lo
        if band == "mid":
            return (c >= lo) & (c < hi)
        if band == "high":
            return c >= hi
        if band == "full":
            return np.ones(len(c), bool)
        raise KeyError(band)

    def band_powers(self, component: str = "full") -> np.ndarray:
        """Power per analysis band and frame: (n_bands, n_frames) float32."""
        return self._fast()[component]

    def power(self, component: str = "full", band: str = "full") -> np.ndarray:
        """Power per frame summed over one named band."""
        key = ("power", component, band)
        if key not in self._cache:
            self._cache[key] = self.band_powers(component)[self.band_mask(band)].sum(axis=0, dtype=np.float64)
        return self._cache[key]

    def _flux_bands(self, component: str) -> np.ndarray:
        key = ("fluxb", component if self.split else "full")
        if key not in self._cache:
            fast = self._fast()
            self._cache[key] = dsp.log_flux(fast[component], float(self.params["flux_gamma"]), fast["ref"],
                                            int(self.params["flux_spread"]))
        return self._cache[key]

    def flux(self, component: str = "full", band: str = "full") -> np.ndarray:
        """Onset strength per frame for one named band: summed positive log-amplitude change,
        divided by the number of analysis bands in it so the four bands are on one scale."""
        key = ("flux", component, band)
        if key not in self._cache:
            mask = self.band_mask(band)
            self._cache[key] = self._flux_bands(component)[mask].sum(axis=0, dtype=np.float64) / max(1, int(mask.sum()))
        return self._cache[key]

    def onset_time(self, frames, band: str = "full") -> np.ndarray:
        """Seconds of (fractional) fast-frame positions of flux peaks, less the analysis latency
        (the low band's energy builds up more slowly, so its peaks trail a little more)."""
        latency = float(self.params["onset_latency_s"])
        if band == "low":
            latency += float(self.params["low_band_lag_s"])
        return np.asarray(frames, np.float64) / self.frame_rate - latency

    @property
    def frame_times(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.frame_rate

    @property
    def rms(self) -> np.ndarray:
        if "rms" not in self._cache:
            self._cache["rms"] = dsp.frame_rms(self.y, self.n_fft, self.hop, self.n_frames)
        return self._cache["rms"]

    @property
    def loud_db(self) -> np.ndarray:
        """Loudness per frame in dB re full scale, floored at -100."""
        if "loud_db" not in self._cache:
            self._cache["loud_db"] = 20.0 * np.log10(np.maximum(self.rms.astype(np.float64), 1e-5))
        return self._cache["loud_db"]

    def centroid(self, component: str = "full") -> np.ndarray:
        """Brightness per frame: the power-weighted mean of log2(Hz) over the analysis bands."""
        key = ("centroid", component)
        if key not in self._cache:
            bp = self.band_powers(component).astype(np.float64)
            logf = np.log2(np.maximum(self.band_centres, 1.0))
            total = bp.sum(axis=0)
            self._cache[key] = np.where(total > dsp.EPS, (logf[:, None] * bp).sum(axis=0) / np.maximum(total, dsp.EPS),
                                        float(logf.mean()))
        return self._cache[key]

    # ---- the tonal spectrogram, as pitch salience -------------------------------------------- #
    def _tonal(self, component: str) -> dict:
        component = component if (self.split and component == "harm") else "full"
        key = ("tonal", component)
        if key not in self._cache:
            p = self.params
            n_fft = int(p["tonal_n_fft"])
            hz = self.sr / n_fft
            max_bin = int(float(p["tonal_fmax_hz"]) / hz) + 2
            mag = dsp.stft_mag(self.y, n_fft, self.tonal_hop, max_bin=max_bin)
            self._cache[("tonal", "full")] = self._peaks(mag, hz)
            if self.split:                                  # one spectrogram serves both components
                k_t = int(round(float(p["tonal_hpss_time_s"]) * self.tonal_rate)) | 1
                k_f = int(round(float(p["tonal_hpss_freq_hz"]) / hz)) | 1
                harm, _ = dsp.hpss(mag, k_t, k_f)
                del mag
                self._cache[("tonal", "harm")] = self._peaks(harm, hz)
        return self._cache[key]

    def _peaks(self, mag: np.ndarray, hz: float) -> dict:
        """Spectral peaks of a tonal spectrogram, gathered by semitone."""
        p = self.params
        n_midi = self.midi_hi - self.midi_lo + 1
        n_t = mag.shape[1]
        sal = np.zeros((n_midi, n_t), np.float32)
        dev = np.zeros((n_midi, n_t), np.float32)
        frame_max = mag.max(axis=0) if mag.size else np.zeros(n_t, np.float32)
        floor = np.maximum(np.float32(p["peak_floor"]), np.float32(p["peak_rel"]) * frame_max)
        core = mag[1:-1]
        pk = (core > mag[:-2]) & (core >= mag[2:]) & (core > floor[None, :])
        b, t = np.nonzero(pk)
        if len(b):
            la = np.log(np.maximum(mag[b, t], 1e-12).astype(np.float64))
            lb = np.log(np.maximum(mag[b + 1, t], 1e-12).astype(np.float64))
            lc = np.log(np.maximum(mag[b + 2, t], 1e-12).astype(np.float64))
            den = la - 2.0 * lb + lc
            shift = np.where(np.abs(den) > 1e-9, 0.5 * (la - lc) / np.where(np.abs(den) > 1e-9, den, 1.0), 0.0)
            freq = (b + 1 + np.clip(shift, -0.5, 0.5)) * hz
            midi = dsp.hz_to_midi(freq)
            mi = np.round(midi).astype(int)
            amp = mag[b + 1, t]
            ok = (mi >= self.midi_lo) & (mi <= self.midi_hi)
            mi, t, amp, midi = mi[ok], t[ok], amp[ok], midi[ok]
            order = np.argsort(amp, kind="stable")               # the loudest peak of a cell wins
            mi, t, amp, midi = mi[order], t[order], amp[order], midi[order]
            sal[mi - self.midi_lo, t] = amp
            dev[mi - self.midi_lo, t] = (midi - mi).astype(np.float32)
        return {"sal": sal, "dev": dev}

    def salience(self, component: str = "harm") -> np.ndarray:
        """Amplitude of the strongest spectral peak in each semitone: (midi_hi-midi_lo+1, tonal
        frames). Row 0 is MIDI `midi_lo`."""
        return self._tonal(component)["sal"]

    def pitch_dev(self, component: str = "harm") -> np.ndarray:
        """How far (in semitones, -0.5..0.5) that peak sits from the semitone's centre."""
        return self._tonal(component)["dev"]

    def chroma(self, component: str = "harm") -> np.ndarray:
        """Pitch-class energy, (12, tonal frames): the salience map folded onto one octave."""
        key = ("chroma", component)
        if key not in self._cache:
            sal = self.salience(component).astype(np.float64) ** 2
            out = np.zeros((12, sal.shape[1]))
            for row in range(sal.shape[0]):
                out[(self.midi_lo + row) % 12] += sal[row]
            self._cache[key] = out
        return self._cache[key]

    @property
    def n_tonal_frames(self) -> int:
        return 1 + len(self.y) // self.tonal_hop

    # ---- beats ----------------------------------------------------------------------------- #
    def beat_view(self, grid: Grid) -> "BeatView":
        key = id(grid)
        view = self._views.get(key)
        if view is None or view.grid is not grid:
            view = BeatView(self, grid)
            self._views[key] = view
        return view

    def release(self) -> None:
        """Drop every cached feature (the samples stay)."""
        self._cache.clear()
        self._views.clear()
        if self._stems:
            for stem in self._stems.values():
                stem.release()


class BeatView:
    """Beat lines of the simfile's timing over one piece of audio. Beat 0 is tick 0; the song has
    `n_beats` beats, the last one ending at or after the end of the audio."""

    def __init__(self, ctx: AudioContext, grid: Grid):
        self.ctx = ctx
        self.grid = grid
        end = grid.tick_at(ctx.duration_s)
        self.n_beats = max(1, int(math.ceil(end / TPB - 1e-6)))
        self.n_ticks = self.n_beats * TPB
        self.beat_ticks = np.arange(self.n_beats + 1) * TPB
        self.beat_times = grid.times(self.beat_ticks)
        self._cache: dict = {}

    @property
    def n_bars(self) -> int:
        return int(math.ceil(self.n_beats / 4))

    def lines(self, step_ticks: int) -> np.ndarray:
        """Every grid line from tick 0 to the end of the song, `step_ticks` apart."""
        return np.arange(0, self.n_ticks + 1, step_ticks)

    def frames(self, ticks, rate: float) -> np.ndarray:
        """The frame (at `rate` frames per second) each tick falls on."""
        return np.round(self.grid.times(np.asarray(ticks)) * rate).astype(int)

    def sync(self, x, rate: float | None = None, step_ticks: int = TPB) -> np.ndarray:
        """`x` (frames on the last axis) averaged between successive grid lines."""
        rate = self.ctx.frame_rate if rate is None else rate
        return dsp.segment_mean(x, self.frames(self.lines(step_ticks), rate))

    def seconds(self, start_tick: int, end_tick: int) -> float:
        return float(self.grid.time(end_tick) - self.grid.time(start_tick))

    def beat_seconds_at(self, tick) -> np.ndarray:
        """Length in seconds of the beat that starts at each tick (local tempo, stops ignored)."""
        t = np.asarray(tick, np.float64)
        return self.grid.times(t + TPB) - self.grid.times(t)

    # ---- shared per-beat curves ------------------------------------------------------------- #
    def cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def loud_db(self) -> np.ndarray:
        """Mean power per beat of the mix, in dB re full scale (floored at -100)."""
        def make():
            p = self.sync(self.ctx.rms.astype(np.float64) ** 2)
            return 10.0 * np.log10(np.maximum(p, 1e-10))
        return self.cached("loud_db", make)

    def sync_attacks(self, x, step_ticks: int = TPB) -> np.ndarray:
        """Like `sync`, for onset-strength curves: each cell starts `attack_lead_s` early, because
        the flux of an attack on a line begins to rise a little before the line."""
        lead = float(self.ctx.params["attack_lead_s"])
        times = self.grid.times(self.lines(step_ticks)) - lead
        return dsp.segment_mean(x, np.round(times * self.ctx.frame_rate).astype(int))

    def flux(self, component: str = "full", band: str = "full") -> np.ndarray:
        """Mean onset strength per beat."""
        return self.cached(("flux", component, band),
                           lambda: self.sync_attacks(self.ctx.flux(component, band)))

    def power(self, component: str = "full", band: str = "full") -> np.ndarray:
        return self.cached(("power", component, band), lambda: self.sync(self.ctx.power(component, band)))

    @property
    def brightness(self) -> np.ndarray:
        return self.cached("bright", lambda: self.sync(self.ctx.centroid("full")))
