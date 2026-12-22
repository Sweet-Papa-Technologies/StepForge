"""passes — the twenty polish passes, by ID (design: Polish passes)."""
from __future__ import annotations

from ..config import PASS_IDS
from .base import Pass
from .cleanup import Difficulty, FinalFlow, FlowRepair, Layer, Rests
from .notes import Accents, Holds, Mines, Repeats, Rolls
from .panels import BodyFlow, Contour, Motifs, Tech, Variety
from .rhythm import Consistency, Density, Feel, Fills, Streams

CLASSES = (FlowRepair, Rests, Layer, Density, Consistency, Holds, Rolls, Accents, Repeats, Feel, Fills,
           Streams, Motifs, Contour, BodyFlow, Tech, Mines, Variety, Difficulty, FinalFlow)
REGISTRY = {cls.id: cls for cls in CLASSES}
assert tuple(REGISTRY) == PASS_IDS, "the pass registry and config.PASS_IDS must list the same passes in run order"


def build() -> dict:
    """One instance of every pass, by ID."""
    return {pid: cls() for pid, cls in REGISTRY.items()}


__all__ = ["Pass", "REGISTRY", "build"]
