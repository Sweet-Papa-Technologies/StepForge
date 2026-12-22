"""grid — tick and beat positions, straight from the simfile's timing (FR-11). It measures nothing:
it records how many beats the audio spans so every other detector and the cue builder agree on
where the song ends. It has no model backend and cannot be switched off."""
from __future__ import annotations

from .base import Detector, r4


class GridDetector(Detector):
    id = "grid"
    version = "1"
    fields = ()

    def run(self, ctx, grid, cfg, songmap) -> dict:
        bv = ctx.beat_view(grid)
        bpms = [grid.bpm_at(int(t)) for t in bv.beat_ticks[:-1]]
        return {"meta": {"n_beats": int(bv.n_beats), "n_ticks": int(bv.n_ticks),
                         "n_bars": int(bv.n_bars),
                         "first_beat_s": r4(bv.beat_times[0]), "last_beat_s": r4(bv.beat_times[-1]),
                         "bpm_min": r4(min(bpms)), "bpm_max": r4(max(bpms))}}
