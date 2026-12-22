"""settings.py — detector thresholds as data (C6) and the resolved config of one analysis run.

`polisher/data/detectors.yaml` holds an `analysis` block (the shared front end), one `default`
set per detector and an optional `genres` block of per-genre overrides. A run's config is merged
over those: defaults, then the genre, then the run's own `detectors` entries. A detector id or a
threshold key the file does not know is an error, never a silent no-op (FR-43).
"""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "detectors.yaml"
STATES = ("on", "off", "bypass")
BACKEND_KINDS = ("stems", "notes")
#: the backend a bare `stems: on` selects
BACKEND_DEFAULT = {"stems": "demucs", "notes": "basic_pitch"}


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    for key in ("analysis", "default"):
        if not isinstance(raw.get(key), dict):
            raise ValueError(f"{path}: missing the `{key}` block")
    raw.setdefault("genres", {})
    for det in raw["default"].values():
        det["state"] = _state(det.get("state", "on"), "detectors.yaml")
    return raw


def _state(value, where: str) -> str:
    """YAML reads a bare `on` / `off` as a boolean; both spellings are accepted."""
    if value is True:
        return "on"
    if value is False or value is None:
        return "off"
    if isinstance(value, str) and value.lower() in STATES:
        return value.lower()
    raise ValueError(f"{where}: state must be one of {', '.join(STATES)}, not {value!r}")


def detector_defaults() -> dict:
    """{detector id: {key: default}} — every key a config may set for that detector, `state`
    included. A fresh copy on every call."""
    return copy.deepcopy(_load(str(DATA_FILE))["default"])


def analysis_defaults() -> dict:
    return copy.deepcopy(_load(str(DATA_FILE))["analysis"])


def genres() -> tuple:
    return tuple(sorted(_load(str(DATA_FILE))["genres"]))


def _same_kind(default, value) -> bool:
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, (int, float)):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, (list, tuple)):
        return isinstance(value, (list, tuple))
    if isinstance(default, dict):
        return isinstance(value, dict)
    return True


def _merge(base: dict, over: dict, where: str) -> None:
    for key, value in over.items():
        if key not in base:
            known = ", ".join(sorted(base))
            raise ValueError(f"{where}: unknown key {key!r} (known: {known})")
        if key == "state":
            base[key] = _state(value, where)
            continue
        if not _same_kind(base[key], value):
            raise ValueError(f"{where}.{key}: expected {type(base[key]).__name__}, got {value!r}")
        base[key] = list(value) if isinstance(value, tuple) else value


def resolve(config: dict | None, detector_ids) -> dict:
    """The fully resolved analysis config:
    {"backends": {"stems", "notes"}, "genre": str | None, "analysis": {...},
     "detectors": {id: {"state": ..., thresholds...}}}.
    Top-level keys other than `backends`, `detectors` and `genre` belong to other stages and are
    left alone."""
    raw = _load(str(DATA_FILE))
    config = config or {}
    if not isinstance(config, dict):
        raise ValueError("config must be a dict")
    detector_ids = tuple(detector_ids)
    dets = copy.deepcopy(raw["default"])
    missing = [d for d in detector_ids if d not in dets]
    if missing:
        raise ValueError(f"detectors.yaml has no default set for: {', '.join(missing)}")
    dets = {d: dets[d] for d in detector_ids}

    genre = config.get("genre")
    if genre is not None:
        if genre not in raw["genres"]:
            known = ", ".join(sorted(raw["genres"])) or "none"
            raise ValueError(f"unknown genre {genre!r} (known: {known})")
        for det_id, over in (raw["genres"][genre] or {}).items():
            if det_id not in dets:
                raise ValueError(f"detectors.yaml genres.{genre}: unknown detector {det_id!r}")
            _merge(dets[det_id], over or {}, f"genres.{genre}.{det_id}")

    user = config.get("detectors") or {}
    if not isinstance(user, dict):
        raise ValueError("config.detectors must be a mapping of detector id to settings")
    for det_id in user:                                    # insertion order: the caller's own
        if det_id not in dets:
            raise ValueError(f"config.detectors: unknown detector {det_id!r} "
                             f"(known: {', '.join(detector_ids)})")
        over = user[det_id]
        if over is None:
            over = {}
        if not isinstance(over, dict):                     # `onsets: off` shorthand
            over = {"state": over}
        _merge(dets[det_id], over, f"config.detectors.{det_id}")
    if dets.get("grid", {}).get("state", "on") != "on":
        raise ValueError("config.detectors.grid: the grid comes from the simfile and cannot be "
                         "switched off or bypassed")

    backends = {k: "off" for k in BACKEND_KINDS}
    user_b = config.get("backends") or {}
    if not isinstance(user_b, dict):
        raise ValueError("config.backends must be a mapping")
    for kind, value in user_b.items():
        if kind not in backends:
            raise ValueError(f"config.backends: unknown backend kind {kind!r} "
                             f"(known: {', '.join(BACKEND_KINDS)})")
        if value is False or value is None or value == "off":
            backends[kind] = "off"
        elif value is True or value == "on":
            backends[kind] = BACKEND_DEFAULT[kind]
        elif isinstance(value, str):
            backends[kind] = value
        else:
            raise ValueError(f"config.backends.{kind}: expected a backend name or off, got {value!r}")
    return {"backends": backends, "genre": genre, "analysis": copy.deepcopy(raw["analysis"]),
            "detectors": dets}
