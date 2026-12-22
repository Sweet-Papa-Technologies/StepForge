"""songmap.py — the song map contract (design: Data contracts / Song map).

The song map is everything the detectors heard, as plain JSON-serializable data. Every item carries
ticks and seconds, a confidence from 0 to 1 and the backend that produced it (FR-13).

    {
      "meta": {"audio_sha256": str, "duration_s": float, "sample_rate": int, "n_beats": int,
               "timing_digest": str, "backends": {"stems": "off", "notes": "off"},
               "detectors": {id: {"state": "on|off|bypass", "backend": "dsp", "version": str,
                                   "seconds": float, "cached": bool, "items": int}},
               "failures": [{"detector": id, "error": str}]},

      "energy":   {"per_beat": [float, ...],          # one value per beat from beat 0, each 0..1:
                   "raw": [float, ...],               #   the beat's rank within the song; raw = loudness
                   "confidence": float, "backend": str},
      "sections": [{"id": "S0", "start_tick", "end_tick", "start_s", "end_s", "label": "A",
                    "repeats": "S0" or None,          # the earliest earlier section with this label
                    "energy": float,                  # mean energy rank of its beats, 0..1
                    "energy_rank": float,             # rank of that among the song's sections, 0..1
                    "confidence", "backend"}],
      "onsets":   [{"tick", "time_s", "band": "low|mid|high|full", "strength": 0..1,
                    "snap_error_s": float, "confidence", "backend"}],
      "drums":    [{"tick", "time_s", "kind": "kick|snare|hat|crash|unknown", "strength": 0..1,
                    "confidence", "backend"}],
      "sustains": [{"start_tick", "end_tick", "start_s", "end_s",
                    "layer": "vocal|lead|bass|pad|harmonic", "pitch": midi float or None,
                    "strength": 0..1, "confidence", "backend"}],
      "silences": [{"start_tick", "end_tick", "start_s", "end_s", "kind": "silence|dropout",
                    "confidence", "backend"}],
      "fills":    [{"start_tick", "end_tick", "start_s", "end_s", "rate_snap": 16|24|32,
                    "target_tick": int,               # the bar line or section start it runs into
                    "strength": 0..1, "confidence", "backend"}],
      "builds":   [{"start_tick", "end_tick", "start_s", "end_s", "resolves": "drop|dropout|none",
                    "strength": 0..1, "confidence", "backend"}],
      "accents":  [{"tick", "time_s", "kind": "crash|hit|phrase_start|phrase_end",
                    "strength": 0..1, "confidence", "backend"}],
      "motifs":   [{"id": "M0", "bars": int,          # length of the figure in bars
                    "occurrences": [start_tick, ...], # every place it is heard, ascending
                    "signature": [[0|1] * 16, ...],   # one 16th-grid onset pattern per bar
                    "layer": "low|mid|high|full", "strength": 0..1, "confidence", "backend"}],
      "phrases":  [{"id": "P0", "start_tick", "end_tick", "start_s", "end_s", "layer": str,
                    "answers": "P0" or None,          # the phrase this one answers (call and response)
                    "confidence", "backend"}],
      "notes":    [{"start_tick", "end_tick", "start_s", "end_s", "pitch": midi float, "layer": str,
                    "confidence", "backend"}],        # pitch tracker or the notes backend
      "feel":     [{"section": "S0", "start_tick", "end_tick", "swing": 0..1, "syncopation": 0..1,
                    "grid": "straight|triplet", "confidence", "backend"}],
    }

Ticks are on the chart grid: 48 to the beat (`polisher.model.TPB`), from the simfile's own timing.
A point item is snapped to the grid and says how far it moved (`snap_error_s`); a span item's ends
are snapped to 16th lines unless the detector says otherwise.
"""
from __future__ import annotations

LIST_FIELDS = ("sections", "onsets", "drums", "sustains", "silences", "fills", "builds", "accents",
               "motifs", "phrases", "notes", "feel")
#: detector id -> the song-map fields it writes
DETECTOR_FIELDS = {
    "onsets": ("onsets",), "drums": ("drums",), "energy": ("energy",), "sections": ("sections",),
    "silence": ("silences",), "sustain": ("sustains",), "fills": ("fills",), "builds": ("builds",),
    "accents": ("accents",), "motifs": ("motifs",), "phrases": ("phrases",), "pitch": ("notes",),
    "feel": ("feel",),
}
#: every detector that writes to the song map; `grid` and `hpss` are helpers that feed the others
DETECTORS = ("grid",) + tuple(DETECTOR_FIELDS)
HELPERS = ("hpss",)


def empty(meta: dict | None = None) -> dict:
    out = {"meta": dict(meta or {}), "energy": {"per_beat": [], "raw": [], "confidence": 0.0, "backend": "dsp"}}
    for f in LIST_FIELDS:
        out[f] = []
    return out
