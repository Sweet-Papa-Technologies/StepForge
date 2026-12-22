"""dsp.py — the signal-processing primitives the detectors share. numpy and scipy only (C4, NFR-2).

Everything is float32 and deterministic: no randomness, no threads that could reorder a sum. The
spectrograms are scaled so a full-scale sine has magnitude 1.0 at its peak bin, which lets the
detector config speak of floors in plain linear full-scale units (1e-3 is -60 dB).
"""
from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.ndimage as ndi
import scipy.signal

EPS = 1e-10


# ------------------------------------------------------------------------------------------------
# spectra
# ------------------------------------------------------------------------------------------------
def stft_mag(y: np.ndarray, n_fft: int, hop: int, max_bin: int | None = None) -> np.ndarray:
    """Magnitude spectrogram, shape (bins, frames), float32. Frame `i` is centred on sample
    `i * hop` (the signal is zero-padded by half a window at both ends). Computed in chunks so the
    framed signal never exists in full."""
    y = np.asarray(y, np.float32)
    n_frames = 1 + len(y) // hop
    half = n_fft // 2
    tail = max(0, (n_frames - 1) * hop + n_fft - half - len(y))
    buf = np.concatenate([np.zeros(half, np.float32), y, np.zeros(tail, np.float32)])
    win = scipy.signal.get_window("hann", n_fft, fftbins=True).astype(np.float32)
    scale = np.float32(2.0 / win.sum())
    n_bins = n_fft // 2 + 1 if max_bin is None else min(max_bin, n_fft // 2 + 1)
    out = np.empty((n_bins, n_frames), np.float32)
    chunk = 2048
    offs = np.arange(n_fft)[None, :]
    for a in range(0, n_frames, chunk):
        b = min(n_frames, a + chunk)
        idx = offs + (hop * np.arange(a, b))[:, None]
        spec = scipy.fft.rfft(buf[idx] * win[None, :], axis=1)
        out[:, a:b] = (np.abs(spec[:, :n_bins]) * scale).T
    return out


def hpss(mag: np.ndarray, k_time: int, k_freq: int) -> tuple:
    """Median-filter harmonic / percussive split (Fitzgerald 2010) with soft Wiener masks.
    Returns (harmonic, percussive), both float32 and the shape of `mag`."""
    # (silence before the first frame and after the last: an attack at time 0 is still an attack)
    harm = ndi.median_filter(mag, size=(1, int(k_time)), mode="constant", cval=0.0)
    perc = ndi.median_filter(mag, size=(int(k_freq), 1), mode="nearest")
    np.square(harm, out=harm)
    np.square(perc, out=perc)
    total = harm + perc
    total += np.float32(EPS)
    harm /= total
    perc /= total
    del total
    harm *= mag
    perc *= mag
    return harm, perc


def band_edges(sr: int, n_fft: int, fmin: float, fmax: float, per_octave: int) -> tuple:
    """Bin edges of contiguous bands, log-spaced where the FFT can resolve them and one bin wide
    below that. Returns (edges, centre_hz); band `i` is bins edges[i] .. edges[i+1]-1."""
    hz = sr / n_fft
    n_oct = np.log2(fmax / fmin)
    f = fmin * 2.0 ** (np.arange(int(np.floor(n_oct * per_octave)) + 1) / per_octave)
    f = np.append(f, fmax)
    bins = np.unique(np.clip(np.round(f / hz).astype(int), 1, n_fft // 2))
    centre = 0.5 * (bins[:-1] + bins[1:] - 1) * hz
    return bins, centre


def band_power(mag: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Power summed inside each band: (n_bands, frames), float32."""
    out = np.empty((len(edges) - 1, mag.shape[1]), np.float32)
    for i in range(len(edges) - 1):
        blk = mag[edges[i]:edges[i + 1]]
        out[i] = np.einsum("ij,ij->j", blk, blk)
    return out


def log_flux(power: np.ndarray, gamma: float, ref: float, spread: int = 1) -> np.ndarray:
    """Positive change of log-compressed band amplitude, per band: (n_bands, frames). Each band is
    compared with the loudest of itself and its `spread` neighbours one frame earlier, so a tone
    that glides from one band to the next (a kick's pitch drop, vibrato) is not a second onset."""
    comp = np.log1p(np.float32(gamma / max(ref, EPS)) * np.sqrt(power))
    prev = comp[:, :-1]
    if spread > 0:
        prev = ndi.maximum_filter1d(prev, size=2 * int(spread) + 1, axis=0, mode="nearest")
    d = np.empty_like(comp)
    d[:, 0] = comp[:, 0]                              # before the first frame there is silence
    np.subtract(comp[:, 1:], prev, out=d[:, 1:])
    np.maximum(d, 0.0, out=d)
    return d


def frame_rms(y: np.ndarray, n_fft: int, hop: int, n_frames: int) -> np.ndarray:
    """RMS of the window centred on each frame (linear full scale)."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(y, np.float64) ** 2)])
    centre = hop * np.arange(n_frames)
    a = np.clip(centre - n_fft // 2, 0, len(y))
    b = np.clip(centre + n_fft // 2, 0, len(y))
    return np.sqrt((c[b] - c[a]) / n_fft).astype(np.float32)


# ------------------------------------------------------------------------------------------------
# curves
# ------------------------------------------------------------------------------------------------
def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average of odd `width`, edges held."""
    width = int(width)
    if width <= 1 or len(x) == 0:
        return np.asarray(x, np.float64).copy()
    return ndi.uniform_filter1d(np.asarray(x, np.float64), size=width, mode="nearest")


def pick_peaks(env: np.ndarray, *, avg_pre: int, avg_post: int, max_pre: int, max_post: int,
               delta: float, wait: int) -> tuple:
    """Peaks of an onset-strength curve: a local maximum that stands `delta` above the local mean,
    at least `wait` frames after the previous pick (the stronger of two close peaks wins).
    Returns (frames, height over the local mean, margin over the threshold as 0..1)."""
    env = np.asarray(env, np.float64)
    n = len(env)
    if n < 3 or not np.any(env > 0):
        z = np.zeros(0)
        return z.astype(int), z, z
    local_max = ndi.maximum_filter1d(env, size=max_pre + max_post + 1, mode="constant",
                                     origin=(max_pre - max_post) // 2)
    c = np.concatenate([[0.0], np.cumsum(env)])
    i = np.arange(n)
    a = np.clip(i - avg_pre, 0, n)
    b = np.clip(i + avg_post + 1, 0, n)
    local_mean = (c[b] - c[a]) / np.maximum(b - a, 1)
    height = env - local_mean
    cand = np.nonzero((env >= local_max) & (height >= delta) & (env > 0))[0]
    if len(cand) == 0:
        z = np.zeros(0)
        return z.astype(int), z, z
    keep = []
    for f in cand:                                    # ascending; ties go to the earlier frame
        if keep and f - keep[-1] < wait:
            if height[f] > height[keep[-1]]:
                keep[-1] = f
            continue
        keep.append(f)
    keep = np.asarray(keep, int)
    h = height[keep]
    margin = np.clip((h - delta) / np.maximum(h, EPS), 0.0, 1.0)
    return keep, h, margin


def parabolic(env: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Sub-frame peak positions from a parabola through each peak and its two neighbours."""
    env = np.asarray(env, np.float64)
    frames = np.asarray(frames, int)
    out = frames.astype(np.float64)
    ok = (frames > 0) & (frames < len(env) - 1)
    f = frames[ok]
    a, b, c = env[f - 1], env[f], env[f + 1]
    den = a - 2 * b + c
    shift = np.where(np.abs(den) > EPS, 0.5 * (a - c) / np.where(np.abs(den) > EPS, den, 1.0), 0.0)
    out[ok] = f + np.clip(shift, -0.5, 0.5)
    return out


def runs(mask: np.ndarray) -> list:
    """[(start, end), ...] of every run of True in `mask`; `end` is one past the last True."""
    m = np.asarray(mask, bool)
    if len(m) == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill runs of False no longer than `max_gap` that have True on both sides."""
    m = np.asarray(mask, bool).copy()
    if max_gap <= 0:
        return m
    for a, b in runs(~m):
        if a > 0 and b < len(m) and b - a <= max_gap:
            m[a:b] = True
    return m


def rank01(x: np.ndarray, decimals: int = 6) -> np.ndarray:
    """Rank of each value within `x`, 0..1, ties sharing their mean rank. Values are rounded first
    so the last bits of a float cannot reorder two equal beats."""
    x = np.round(np.asarray(x, np.float64), decimals)
    n = len(x)
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.array([0.5])
    order = np.argsort(x, kind="stable")
    ranks = np.empty(n, np.float64)
    xs = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks / (n - 1)


def robust_unit(x: np.ndarray, pct: float = 98.0) -> np.ndarray:
    """`x` over its `pct` percentile, clipped to 0..1: strength on a per-song scale."""
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return x
    ref = float(np.percentile(x, pct))
    if ref <= EPS:
        return np.zeros_like(x)
    return np.clip(x / ref, 0.0, 1.0)


def segment_mean(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean of `x` (last axis = frames) between successive frame indices `idx`. A segment with no
    frame takes the nearest frame's value."""
    x = np.asarray(x)
    n = x.shape[-1]
    idx = np.clip(np.asarray(idx, int), 0, n)
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1, dtype=np.float64)], axis=-1)
    width = np.diff(idx)
    total = c[..., idx[1:]] - c[..., idx[:-1]]
    out = total / np.maximum(width, 1)
    if n and np.any(width <= 0):
        near = np.clip(idx[:-1], 0, n - 1)
        out = np.where(width > 0, out, x[..., near])
    return out


def segment_max(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Max of a 1-D `x` between successive frame indices (0 for an empty segment)."""
    x = np.asarray(x, np.float64)
    idx = np.clip(np.asarray(idx, int), 0, len(x))
    out = np.zeros(len(idx) - 1)
    for i in range(len(idx) - 1):
        if idx[i + 1] > idx[i]:
            out[i] = x[idx[i]:idx[i + 1]].max()
    return out


def cosine_matrix(f: np.ndarray) -> np.ndarray:
    """Cosine similarity between the rows of `f`."""
    f = np.asarray(f, np.float64)
    norm = np.linalg.norm(f, axis=1, keepdims=True)
    g = f / np.maximum(norm, EPS)
    with np.errstate(all="ignore"):                   # some BLAS builds raise spurious FP flags here
        out = g @ g.T
    return np.clip(np.nan_to_num(out), -1.0, 1.0)


def hz_to_midi(hz) -> np.ndarray:
    return 69.0 + 12.0 * np.log2(np.maximum(np.asarray(hz, np.float64), 1e-6) / 440.0)


def midi_to_hz(midi) -> np.ndarray:
    return 440.0 * 2.0 ** ((np.asarray(midi, np.float64) - 69.0) / 12.0)
