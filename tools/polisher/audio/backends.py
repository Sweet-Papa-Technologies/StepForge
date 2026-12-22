"""backends.py — the optional model backends (FR-12, C5): `stems` and `notes`.

Neither is part of a default install and neither is ever required. They are only looked for when a
run's config selects them, their packages are imported inside the call that uses them, and nothing
here downloads model weights on its own. Selecting a backend whose package is missing raises
`BackendUnavailable`, which says what to install.

  stems   {"drums" | "bass" | "vocals" | "other": AudioContext}; the drum detectors then listen
          to the drum stem, the pitched ones to the vocal, other and bass stems.
  notes   [{"start_s", "end_s", "pitch", "confidence", "layer"}]; replaces the pitch tracker's
          notes and gives the sustain detector its lengths.

`register_backend(name, factory, kind)` adds or replaces a backend; `FakeStems` and `FakeNotes`
are ready-made ones for tests, so every detector test can run on each backend with no model.
A backend object has `name`, `version` (part of the cache key) and `separate(ctx)` or
`transcribe(ctx, stems)`.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np

from .context import SR, STEMS, AudioContext

LAYER_OF_STEM = {"vocals": "vocal", "other": "lead", "bass": "bass"}


class BackendUnavailable(RuntimeError):
    """A model backend was selected but cannot run here; the message says what is missing."""


def _require(backend: str, *packages: str, install: str) -> None:
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if missing:
        raise BackendUnavailable(
            f"the {backend} backend needs the Python package(s) {', '.join(missing)}, which are not "
            f"installed. Install with: {install}  (or set the backend to off; the DSP analysis "
            f"needs none of this)")


# ------------------------------------------------------------------------------------------------
# stems: Demucs
# ------------------------------------------------------------------------------------------------
class DemucsStems:
    """Stem separation with Demucs (candidate backend; not exercised by the test suite because the
    package is not part of this install). Weights are only read from the local torch hub cache
    unless POLISHER_ALLOW_MODEL_DOWNLOAD=1."""
    name = "demucs"

    def __init__(self, model: str = "htdemucs"):
        _require("stems 'demucs'", "demucs", "torch", install="pip install demucs")
        self.model = model
        self.version = f"demucs:{model}"

    def _weights_present(self) -> bool:
        try:
            import torch
            from pathlib import Path
            import demucs
            remote = Path(demucs.__file__).parent / "remote"
            import yaml
            sigs = (yaml.safe_load((remote / f"{self.model}.yaml").read_text()) or {}).get("models", [])
            files = [ln.strip().split("/")[-1] for ln in (remote / "files.txt").read_text().splitlines()]
            hub = Path(torch.hub.get_dir()) / "checkpoints"
            for sig in sigs:
                names = [f for f in files if f.startswith(str(sig))]
                if not names or not any((hub / f).exists() for f in names):
                    return False
            return bool(sigs)
        except Exception:
            return False

    def separate(self, ctx: AudioContext) -> dict:
        import soundfile as sf
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
        if os.environ.get("POLISHER_ALLOW_MODEL_DOWNLOAD") != "1" and not self._weights_present():
            raise BackendUnavailable(
                f"the Demucs weights for '{self.model}' are not in the local torch hub cache and the "
                f"polisher does not download models on its own. Fetch them once (python -m demucs -n "
                f"{self.model} <any audio file>) or set POLISHER_ALLOW_MODEL_DOWNLOAD=1.")
        model = get_model(self.model)
        model.eval()
        rate = int(model.samplerate)
        if ctx.path:
            wav, sr = sf.read(ctx.path, dtype="float32", always_2d=True)
        else:
            wav, sr = ctx.y[:, None], ctx.sr
        if wav.shape[1] == 1:
            wav = np.repeat(wav, 2, axis=1)
        wav = wav[:, :2]
        if sr != rate:
            import math
            import scipy.signal
            g = math.gcd(int(sr), rate)
            wav = scipy.signal.resample_poly(wav, rate // g, int(sr) // g, axis=0).astype(np.float32)
        peak = float(np.max(np.abs(wav.mean(axis=1)))) or 1.0
        x = torch.from_numpy(np.ascontiguousarray(wav.T))[None]
        with torch.no_grad():
            est = apply_model(model, x, device="cpu", shifts=0, split=True, overlap=0.25, progress=False)[0]
        out = {}
        for i, name in enumerate(model.sources):
            if name in STEMS:
                mono = est[i].mean(dim=0).numpy() / peak
                out[name] = AudioContext.from_array(mono, rate, normalize=False, name=name, split=False,
                                                    params=ctx.params)
        return out


# ------------------------------------------------------------------------------------------------
# notes: Basic Pitch
# ------------------------------------------------------------------------------------------------
class BasicPitchNotes:
    """Note transcription with Basic Pitch (candidate backend; not exercised by the test suite).
    Its weights ship inside the package, so nothing is downloaded. It transcribes each pitched
    stem when the stems backend is on, and the mix otherwise."""
    name = "basic_pitch"

    def __init__(self):
        _require("notes 'basic_pitch'", "basic_pitch", install="pip install basic-pitch")
        self.version = "basic_pitch:icassp2022"

    def transcribe(self, ctx: AudioContext, stems: dict | None) -> list:
        import tempfile
        from pathlib import Path
        import soundfile as sf
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import predict
        sources = {LAYER_OF_STEM[k]: v for k, v in (stems or {}).items() if k in LAYER_OF_STEM} or {"lead": ctx}
        out = []
        with tempfile.TemporaryDirectory(prefix="polisher-notes-") as tmp:
            for layer in sorted(sources):
                src = sources[layer]
                path = Path(tmp) / f"{layer}.wav"
                sf.write(str(path), src.y, src.sr, subtype="PCM_16")
                _, _, events = predict(str(path), ICASSP_2022_MODEL_PATH)
                path.unlink()
                for ev in events:
                    start, end, pitch, amp = float(ev[0]), float(ev[1]), float(ev[2]), float(ev[3])
                    out.append({"start_s": start, "end_s": end, "pitch": pitch, "layer": layer,
                                "strength": min(1.0, amp), "confidence": min(1.0, 0.4 + 0.6 * amp)})
        out.sort(key=lambda n: (n["start_s"], n["layer"], n["pitch"]))
        return out


# ------------------------------------------------------------------------------------------------
# fakes for tests
# ------------------------------------------------------------------------------------------------
class FakeStems:
    """A stems backend that hands back the stems it was given: {"drums": samples, ...} at `sr`,
    on the scale of the un-normalised mix (they are brought onto the mix context's scale), or
    ready-made `AudioContext`s. A callable `stems(ctx)` works too."""
    name = "fake"

    def __init__(self, stems, sr: int = SR, version: str = "fake:1"):
        self._stems = stems
        self._sr = sr
        self.version = version
        self.calls = 0

    def separate(self, ctx: AudioContext) -> dict:
        self.calls += 1
        stems = self._stems(ctx) if callable(self._stems) else self._stems
        out = {}
        for name in STEMS:
            if name not in stems:
                continue
            s = stems[name]
            if not isinstance(s, AudioContext):
                s = AudioContext.from_array(np.asarray(s, np.float32) * np.float32(ctx.gain), self._sr,
                                            normalize=False, name=name, split=False, params=ctx.params)
            out[name] = s
        return out


class FakeNotes:
    """A notes backend that hands back the notes it was given
    ([{"start_s", "end_s", "pitch", "layer", "confidence"}])."""
    name = "fake"

    def __init__(self, notes, version: str = "fake:1"):
        self._notes = notes
        self.version = version
        self.calls = 0

    def transcribe(self, ctx: AudioContext, stems: dict | None) -> list:
        self.calls += 1
        notes = self._notes(ctx, stems) if callable(self._notes) else self._notes
        return [dict(n) for n in notes]


# ------------------------------------------------------------------------------------------------
# registry
# ------------------------------------------------------------------------------------------------
_FACTORIES: dict = {"stems": {"demucs": DemucsStems}, "notes": {"basic_pitch": BasicPitchNotes}}


def register_backend(name: str, factory, kind: str = "stems") -> None:
    """Make `factory()` the backend a config selects with `backends: {<kind>: <name>}`."""
    if kind not in _FACTORIES:
        raise ValueError(f"unknown backend kind {kind!r} (known: {', '.join(sorted(_FACTORIES))})")
    if name in ("off", "on", "dsp") or not name:
        raise ValueError(f"{name!r} cannot be a backend name")
    _FACTORIES[kind][name] = factory


def unregister_backend(name: str, kind: str = "stems") -> None:
    _FACTORIES.get(kind, {}).pop(name, None)


def known_backends(kind: str) -> tuple:
    return tuple(sorted(_FACTORIES[kind]))


def create(kind: str, name: str):
    """The backend object for a config value. Unknown name: ValueError. Known but not installed:
    BackendUnavailable."""
    if name not in _FACTORIES[kind]:
        raise ValueError(f"config.backends.{kind}: unknown backend {name!r} "
                         f"(known: off, {', '.join(known_backends(kind))})")
    return _FACTORIES[kind][name]()
