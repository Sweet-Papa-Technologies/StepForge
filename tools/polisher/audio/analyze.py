"""analyze.py — run the detectors over one song and return its song map (design: Pipeline step 2).

    songmap = analyze_audio(audio, grid, config, cache_dir=..., log=print, progress=callback)

`audio` is a path or an `AudioContext`; `grid` is the simfile's `Grid` (the tempo is never
estimated). `config` is shaped like the design's config example:

    {"backends": {"stems": "off" | "demucs", "notes": "off" | "basic_pitch"},
     "detectors": {id: {"state": "on" | "off" | "bypass", ...threshold overrides...}},
     "genre": optional name of a `genres` block in detectors.yaml}

Detector states
    on      runs; its fields go into the song map
    off     does not run; its fields stay empty
    bypass  runs, and its timing and item count are recorded in `meta`, but its fields stay empty,
            so nothing downstream (another detector, the cue builder) acts on it

A detector that raises writes nothing: the failure is logged and listed in `meta.failures`, and the
run goes on; detectors that need it run with what exists (FR-15). Everything in the returned map
is deterministic except `meta.analysis_seconds` and each detector's `seconds` and `cached`
(`stable_view` drops those).
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

from ..model import Grid
from . import backends as backends_mod
from . import settings, songmap as songmap_mod
from .backends import BackendUnavailable
from .cache import SCHEMA, DetectorCache, digest, timing_digest
from .context import AudioContext
from .detectors import REGISTRY

VOLATILE = ("seconds", "cached")
POINT_KEYS = ("tick", "time_s")
SPAN_KEYS = ("start_tick", "end_tick", "start_s", "end_s")
ITEM_KEYS = {"onsets": POINT_KEYS, "drums": POINT_KEYS, "accents": POINT_KEYS,
             "sections": SPAN_KEYS, "sustains": SPAN_KEYS, "silences": SPAN_KEYS, "fills": SPAN_KEYS,
             "builds": SPAN_KEYS, "phrases": SPAN_KEYS, "notes": SPAN_KEYS, "feel": SPAN_KEYS,
             "motifs": ("occurrences", "start_s")}


def clean(obj):
    """Plain JSON data: numpy scalars and arrays unwrapped, floats rounded to 4 places, anything
    not finite turned into 0.0."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return round(x, 4) + 0.0 if math.isfinite(x) else 0.0
    return obj


def _check(detector, fields: dict) -> None:
    """A detector's output must be exactly its fields, and every item must carry seconds, ticks,
    a confidence in 0..1 and a backend (FR-13)."""
    if set(fields) != set(detector.fields):
        raise ValueError(f"wrote {sorted(fields)}, expected {sorted(detector.fields)}")
    for name, value in fields.items():
        items = [value] if isinstance(value, dict) else value
        for item in items:
            for key in ("confidence", "backend") + (ITEM_KEYS.get(name, ()) if not isinstance(value, dict) else ()):
                if key not in item:
                    raise ValueError(f"an item of `{name}` has no `{key}`")
            if not 0.0 <= item["confidence"] <= 1.0:
                raise ValueError(f"an item of `{name}` has confidence {item['confidence']}")


def _count(fields: dict) -> int:
    n = 0
    for value in fields.values():
        n += len(value.get("per_beat", ())) if isinstance(value, dict) else len(value)
    return n


def stable_view(songmap: dict) -> dict:
    """A copy of a song map without the parts that depend on the clock or the cache, for comparing
    or hashing two runs."""
    out = copy.deepcopy(songmap)
    out.get("meta", {}).pop("analysis_seconds", None)
    for entry in out.get("meta", {}).get("detectors", {}).values():
        for key in VOLATILE:
            entry.pop(key, None)
    return out


def analyze_audio(audio, grid: Grid, config: dict | None = None, *, cache_dir=None, log=None,
                  progress=None) -> dict:
    registry = list(REGISTRY)
    cfg = settings.resolve(config, [d.id for d in registry])         # ValueError on unknown ids / keys
    say = log if log is not None else (lambda text: None)
    tell = progress if progress is not None else (lambda step, fraction: None)
    t_run = time.perf_counter()

    # a selected backend must exist before anything runs (BackendUnavailable names what to install)
    model = {kind: None if name == "off" else backends_mod.create(kind, name)
             for kind, name in cfg["backends"].items()}

    tell("load", 0.0)
    own = not isinstance(audio, AudioContext)
    ctx = AudioContext.from_file(audio, params=cfg["analysis"]) if own else audio
    if model["stems"] is not None:
        ctx.attach_stems(cfg["backends"]["stems"], lambda: model["stems"].separate(ctx))
    else:
        ctx.attach_stems("off", None)
    if model["notes"] is not None:
        ctx.attach_notes(cfg["backends"]["notes"], lambda: model["notes"].transcribe(ctx, ctx.stems))
    else:
        ctx.attach_notes("off", None)

    view = ctx.beat_view(grid)
    tdig = timing_digest(grid, view.n_ticks)
    meta = {"audio_sha256": ctx.sha256, "duration_s": round(ctx.duration_s, 4), "sample_rate": ctx.sr,
            "n_beats": int(view.n_beats), "n_ticks": int(view.n_ticks), "timing_digest": tdig,
            "backends": dict(cfg["backends"]), "genre": cfg["genre"], "detectors": {}, "failures": []}
    out = songmap_mod.empty(meta)
    meta = out["meta"]                                  # `empty` copies the dict it is given
    cache = DetectorCache(cache_dir) if cache_dir else None
    shared = digest({"schema": SCHEMA, "audio": ctx.sha256, "timing": tdig, "n_ticks": int(view.n_ticks),
                     "analysis": ctx.params})
    keys: dict = {}                                     # detector id -> cache key of what it wrote
    say(f"audio: {ctx.duration_s:.1f} s, {view.n_beats} beats, backends "
        f"stems={cfg['backends']['stems']} notes={cfg['backends']['notes']}")

    for i, det in enumerate(registry):
        tell(det.id, i / len(registry))
        det_cfg = dict(cfg["detectors"][det.id])
        state = det_cfg.pop("state")
        backend = det.backend(ctx)
        entry = {"state": state, "backend": backend, "version": det.version, "seconds": 0.0,
                 "cached": False, "items": 0}
        meta["detectors"][det.id] = entry
        if state == "off":
            continue
        versions = [m.version for kind, m in sorted(model.items())
                    if m is not None and getattr(det, f"uses_{kind}")]
        key = digest({"shared": shared, "detector": det.id, "version": det.version, "backend": backend,
                      "backend_versions": versions, "config": det_cfg,
                      "needs": [keys.get(n) for n in det.needs]})
        started = time.perf_counter()
        fields = None
        if cache is not None:
            hit = cache.load(ctx.sha256, det.id, key)
            if hit is not None:
                fields, entry["cached"] = hit["fields"], True
        if fields is None:
            try:
                fields = clean(det.run(ctx, grid, det_cfg, out))
                if det.id != "grid":
                    _check(det, fields)
            except BackendUnavailable:
                raise
            except Exception as exc:                    # FR-15: log it, write nothing, carry on
                entry["seconds"] = round(time.perf_counter() - started, 3)
                entry["failed"] = True
                error = f"{type(exc).__name__}: {exc}"
                meta["failures"].append({"detector": det.id, "error": error})
                say(f"audio: {det.id} FAILED and wrote nothing ({error})")
                continue
            if cache is not None:
                try:
                    cache.store(ctx.sha256, det.id, key, fields, det.version)
                except OSError as exc:
                    say(f"audio: could not cache {det.id} ({exc})")
        entry["seconds"] = round(time.perf_counter() - started, 3)
        if det.id == "grid":
            meta["grid"] = fields.get("meta", {})
            keys[det.id] = key
            continue
        entry["items"] = _count(fields)
        note = "cached" if entry["cached"] else f"{entry['seconds']:.2f} s"
        if state == "bypass":
            say(f"audio: {det.id} bypassed ({backend}, {note}): {entry['items']} items measured, none written")
            continue
        out.update(fields)
        keys[det.id] = key
        say(f"audio: {det.id} on {backend} ({note}): {entry['items']} items")

    meta["analysis_seconds"] = round(time.perf_counter() - t_run, 3)
    if own:
        ctx.release()
    tell("done", 1.0)
    return out
