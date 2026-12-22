"""The detectors of the audio analysis, in run order (design: Audio analysis / Detectors).

`REGISTRY` is the single list the analysis walks. A detector reads only the fields of detectors
earlier in the list (its `needs`), so adding one is: write the class, add its thresholds to
`data/detectors.yaml`, and `register()` it here (NFR-4).
"""
from __future__ import annotations

from .accents import AccentsDetector
from .base import Detector
from .builds import BuildsDetector
from .drums import DrumsDetector
from .energy import EnergyDetector
from .feel import FeelDetector
from .fills import FillsDetector
from .grid import GridDetector
from .motifs import MotifsDetector
from .onsets import OnsetsDetector
from .phrases import PhrasesDetector
from .pitch import PitchDetector
from .sections import SectionsDetector
from .silence import SilenceDetector
from .sustain import SustainDetector

REGISTRY: list = []


def register(detector: Detector, before: str | None = None) -> Detector:
    """Add a detector to the run order (at the end, or before the detector `before`). Everything
    it needs must already be registered ahead of it."""
    ids = [d.id for d in REGISTRY]
    if not detector.id or detector.id in ids:
        raise ValueError(f"detector id {detector.id!r} is empty or already registered")
    at = len(REGISTRY) if before is None else ids.index(before)
    missing = [n for n in detector.needs if n not in ids[:at]]
    if missing:
        raise ValueError(f"detector {detector.id!r} needs {missing}, which must run before it")
    REGISTRY.insert(at, detector)
    return detector


def by_id(detector_id: str) -> Detector:
    for d in REGISTRY:
        if d.id == detector_id:
            return d
    raise KeyError(detector_id)


for _cls in (GridDetector, OnsetsDetector, DrumsDetector, EnergyDetector, SectionsDetector, SilenceDetector,
             SustainDetector, PitchDetector, PhrasesDetector, FillsDetector, BuildsDetector, AccentsDetector,
             MotifsDetector, FeelDetector):
    register(_cls())

__all__ = ["REGISTRY", "Detector", "register", "by_id"]
