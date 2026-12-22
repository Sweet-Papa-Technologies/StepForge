"""polisher.audio — the audio analysis stage: audio + the simfile's grid in, song map out.

    from polisher.audio import analyze_audio
    songmap = analyze_audio("song.ogg", chart.grid, config, cache_dir="cache/audio")

The song map contract is `polisher.audio.songmap`. Thresholds live in `polisher/data/detectors.yaml`.
"""
from .analyze import analyze_audio, stable_view
from .backends import (BackendUnavailable, FakeNotes, FakeStems, known_backends, register_backend,
                       unregister_backend)
from .cache import timing_digest
from .context import AudioContext, BeatView
from .detectors import REGISTRY, Detector, register
from .settings import analysis_defaults, detector_defaults, genres

__all__ = ["analyze_audio", "stable_view", "AudioContext", "BeatView", "REGISTRY", "Detector", "register",
           "detector_defaults", "analysis_defaults", "genres", "timing_digest", "BackendUnavailable",
           "register_backend", "unregister_backend", "known_backends", "FakeStems", "FakeNotes"]
