"""config.py — one resolved config per run (design: Configuration and module switches; FR-42..44).

Settings resolve in this order, later wins: built-in defaults (data/defaults.yaml), the profile
file (data/profiles/<id>.yaml), the config file, command-line flags. Every detector, pass and gate
appears by ID with a state: `on`, `off` or `bypass`. An unknown ID is an error, never a silent no-op.
The resolved config is written into every report and edit log so a run can be reproduced.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
STATES = ("on", "off", "bypass")
PROFILES = ("ddr", "itg_tech", "itg_stamina", "sm_casual", "keyboard")
PASS_IDS = (
    "P00_flow_repair", "P01_rests", "P02_layer", "P03_density", "P04_consistency", "P05_holds",
    "P06_rolls", "P07_accents", "P08_repeats", "P09_feel", "P10_fills", "P11_streams", "P12_motifs",
    "P13_contour", "P14_bodyflow", "P15_tech", "P16_mines", "P17_variety", "P18_difficulty",
    "P19_final_flow",
)
GATE_IDS = ("flow", "difficulty", "budget", "confidence", "density", "hazard", "conflict")
DETECTOR_IDS = ("grid", "onsets", "drums", "energy", "sections", "silence", "sustain", "fills",
                "builds", "accents", "motifs", "phrases", "pitch", "feel")
PRESETS = ("passthrough", "dsp_full", "model_full", "analysis_only", "subtractive_only")
SUBTRACTIVE = ("P00_flow_repair", "P01_rests", "P02_layer", "P18_difficulty", "P19_final_flow")
TOP_KEYS = ("profile", "seed", "bible", "preset", "genre", "backends", "detectors", "passes", "gates",
            "loop", "output", "footing", "ambiguity", "weights", "limits", "patterns", "budgets",
            "cues", "selector", "difficulty", "sliders")
_KIND = {"pass": "passes", "passes": "passes", "detector": "detectors", "detectors": "detectors",
         "gate": "gates", "gates": "gates"}


class ConfigError(ValueError):
    """A config the polisher refuses to run with; the message names the offending key."""


def load_yaml(path):
    """Read a .yaml/.yml or .json data file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml
    return yaml.safe_load(text)


def _state(value, where: str) -> str:
    """YAML reads a bare `on`/`off` as a boolean; both spellings mean the state."""
    if value is True:
        return "on"
    if value is False:
        return "off"
    if isinstance(value, str) and value.lower() in STATES:
        return value.lower()
    raise ConfigError(f"{where}: state must be one of {', '.join(STATES)}, not {value!r}")


def _switch(value) -> str:
    if value is False or value is None:
        return "off"
    if value is True:
        return "on"
    return str(value).lower()


def _merge(base: dict, over: dict) -> dict:
    """`over` laid on `base`, dictionaries merged key by key."""
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


_DEFAULTS = None


def defaults() -> dict:
    global _DEFAULTS
    if _DEFAULTS is None:
        _DEFAULTS = load_yaml(DATA / "defaults.yaml")
    return copy.deepcopy(_DEFAULTS)


def footing_block(model: str, overrides: dict | None = None) -> dict:
    """The footing block for `model` (alternating, facing_forward or hands), with `overrides`
    ({"costs": {...}, "reset_after_s": ...}) laid over the defaults."""
    models = defaults()["footing_models"]
    if model not in models:
        raise ConfigError(f"footing.model: unknown footing model {model!r} (one of {', '.join(models)})")
    block = _merge(models[model], {k: v for k, v in (overrides or {}).items() if k != "model"})
    block["model"] = model
    unknown = set(block["costs"]) - set(models[model]["costs"])
    if unknown:
        raise ConfigError(f"footing.costs: unknown cost {sorted(unknown)[0]!r}")
    return block


def load_profile(profile) -> dict:
    """A profile by id (data/profiles/<id>.yaml) or by path."""
    path = Path(str(profile))
    if not path.suffix:
        path = DATA / "profiles" / f"{profile}.yaml"
    if not path.is_file():
        raise ConfigError(f"profile: no profile {profile!r} (shipped: {', '.join(PROFILES)})")
    data = load_yaml(path) or {}
    data.setdefault("id", path.stem)
    return data


def _check_ids(section: str, block, known, where: str) -> None:
    if block is None:
        return
    if not isinstance(block, dict):
        raise ConfigError(f"{where}{section}: expected a mapping of IDs")
    for key in block:
        if key not in known:
            raise ConfigError(f"{where}{section}: unknown ID {key!r}")


def _validate_layer(layer: dict, where: str) -> None:
    for key in layer:
        if key not in TOP_KEYS and key not in ("id", "name", "notes"):
            raise ConfigError(f"{where}unknown setting {key!r}")
    _check_ids("passes", layer.get("passes"), PASS_IDS, where)
    _check_ids("gates", layer.get("gates"), GATE_IDS, where)
    _check_ids("detectors", layer.get("detectors"), DETECTOR_IDS, where)
    _check_ids("backends", layer.get("backends"), ("stems", "notes"), where)


def _apply_preset(cfg: dict, preset: str) -> None:
    if preset not in PRESETS:
        raise ConfigError(f"preset: unknown preset {preset!r} (one of {', '.join(PRESETS)})")
    cfg["preset"] = preset
    if preset == "passthrough":
        for pid in PASS_IDS:
            cfg["passes"][pid]["state"] = "off"
    elif preset == "analysis_only":
        for pid in PASS_IDS:
            if cfg["passes"][pid]["state"] != "off":
                cfg["passes"][pid]["state"] = "bypass"
    elif preset == "subtractive_only":
        for pid in PASS_IDS:
            cfg["passes"][pid]["state"] = "on" if pid in SUBTRACTIVE else "off"
    elif preset == "model_full":
        cfg["backends"] = {"stems": "demucs", "notes": "basic_pitch"}
    elif preset == "dsp_full":
        cfg["backends"] = {"stems": "off", "notes": "off"}


def _apply_set(cfg: dict, item: str) -> None:
    """One `--set pass.P11_streams.state=off` override."""
    import yaml
    if "=" not in item:
        raise ConfigError(f"--set {item!r}: expected key=value")
    key, raw = item.split("=", 1)
    parts = key.strip().split(".")
    value = yaml.safe_load(raw)
    parts[0] = _KIND.get(parts[0], parts[0])
    if parts[0] not in TOP_KEYS:
        raise ConfigError(f"--set {key}: unknown setting {parts[0]!r}")
    known = {"passes": PASS_IDS, "gates": GATE_IDS, "detectors": DETECTOR_IDS}.get(parts[0])
    if known is not None and (len(parts) < 3 or parts[1] not in known):
        raise ConfigError(f"--set {key}: unknown ID {parts[1] if len(parts) > 1 else ''!r}")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def resolve(profile: str | None = None, config=None, preset: str | None = None, sets=(),
            seed: int | None = None, backend: str | None = None, sliders=None) -> dict:
    """The fully resolved config. `config` is a path or a dict; `profile`, `preset`, `seed`, `sets`
    and `backend` are the command-line flags (they win).

    `sliders` is what each difficulty of the chart was asked for (sliders.py: a mapping, JSON, or a
    JSON file). Its rules are laid on after the profile and the config file and before `sets`, so
    an explicit `--set` wins over a rule; `--set sliders.follow...` is read first, because it says
    which rules run."""
    base = defaults()
    file_cfg = {}
    if config is not None:
        file_cfg = load_yaml(config) if not isinstance(config, dict) else copy.deepcopy(config)
        file_cfg = file_cfg or {}
        _validate_layer(file_cfg, "config: ")
    profile_id = profile or file_cfg.get("profile") or base["profile"]
    prof = load_profile(profile_id)
    _validate_layer(prof, f"profile {profile_id}: ")

    cfg = {k: v for k, v in base.items() if k != "footing_models"}
    for section, ids in (("passes", PASS_IDS), ("gates", GATE_IDS), ("detectors", DETECTOR_IDS)):
        block = cfg.get(section) or {}
        cfg[section] = {i: dict(block.get(i) or {}) for i in ids}
        for i in ids:
            cfg[section][i].setdefault("state", "on")
    known_keys = {s: {i: set(cfg[s][i]) | ({"max_candidates", "window_margin_notes"} if s == "passes" else set())
                      for i in cfg[s]} for s in ("passes", "gates")}

    cfg = _merge(cfg, {k: v for k, v in prof.items() if k not in ("id", "name", "notes", "footing")})
    cfg["profile"] = prof["id"]
    footing_over = _merge(prof.get("footing") or {}, file_cfg.get("footing") or {})
    cfg = _merge(cfg, {k: v for k, v in file_cfg.items() if k not in ("profile", "preset", "footing")})
    model = footing_over.get("model", "alternating")
    cfg["footing"] = footing_block(model, footing_over)

    _apply_preset(cfg, file_cfg.get("preset") or cfg.get("preset") or "dsp_full")
    # the config file's own explicit pass states win over its preset
    for pid, block in (file_cfg.get("passes") or {}).items():
        if isinstance(block, dict) and "state" in block:
            cfg["passes"][pid]["state"] = block["state"]
    if preset:
        _apply_preset(cfg, preset)
    if backend:
        if backend == "dsp":
            cfg["backends"] = {"stems": "off", "notes": "off"}
        elif backend in ("stems", "demucs"):
            cfg["backends"]["stems"] = "demucs"
        elif backend in ("notes", "basic_pitch"):
            cfg["backends"]["notes"] = "basic_pitch"
        elif backend in ("model", "model_full"):
            cfg["backends"] = {"stems": "demucs", "notes": "basic_pitch"}
        else:
            raise ConfigError(f"--backend: unknown backend {backend!r}")
    from . import sliders as sliders_mod
    about_sliders = [item for item in sets if item.split("=", 1)[0].strip().split(".")[0] == "sliders"]
    for item in about_sliders:
        _apply_set(cfg, item)
    if "sliders" in cfg:
        sliders_mod.follow(cfg)                         # an unknown rule is an error, never a no-op
    if sliders is not None:
        sliders_mod.apply(cfg, sliders)
    for item in sets:
        if item not in about_sliders:
            _apply_set(cfg, item)
    if cfg["footing"].get("model") != model:            # --set footing.model=...: that model's cost table
        cfg["footing"] = footing_block(cfg["footing"]["model"], prof.get("footing") if
                                       (prof.get("footing") or {}).get("model") == cfg["footing"]["model"] else None)
    if seed is not None:
        cfg["seed"] = int(seed)

    for section in ("passes", "gates", "detectors"):
        for i, block in cfg[section].items():
            if not isinstance(block, dict):
                raise ConfigError(f"{section}.{i}: expected a mapping")
            block["state"] = _state(block.get("state", "on"), f"{section}.{i}")
            if section in known_keys:
                extra = set(block) - known_keys[section][i]
                if extra:
                    raise ConfigError(f"{section}.{i}: unknown setting {sorted(extra)[0]!r}")
    cfg["backends"] = {k: _switch(v) for k, v in cfg["backends"].items()}
    cfg["seed"] = int(cfg.get("seed", 1))
    cfg["unsafe"] = cfg["gates"]["flow"]["state"] != "on"
    return cfg


class BibleView:
    """The Bible as one profile sees it: the data file's rules and budgets with the profile's (and
    the config's) `patterns` and `budgets` overrides laid on top. Everything else passes through."""

    def __init__(self, bible, cfg: dict, slot: str | None = None):
        self._bible = bible
        self._cfg = cfg
        self._slot = slot
        self._patterns = cfg.get("patterns") or {}
        self._budgets = cfg.get("budgets") or {}
        for bid in list(self._patterns) + list(self._budgets):
            if bid not in bible.entries:
                raise ConfigError(f"patterns/budgets: unknown Bible ID {bid!r}")

    def for_slot(self, slot: str) -> "BibleView":
        """The same view for one difficulty: budgets given by difficulty come out as one number."""
        return self if slot == self._slot else BibleView(self._bible, self._cfg, slot)

    def __getattr__(self, name):
        return getattr(self._bible, name)

    def rule(self, bible_id: str, profile: str, slot: str) -> str:
        over = self._patterns.get(bible_id)
        if isinstance(over, str):
            return over
        if isinstance(over, dict) and slot in over:
            return over[slot]
        return self._bible.rule(bible_id, profile, slot)

    def budget(self, bible_id: str, profile: str) -> dict:
        out = dict(self._bible.budget(bible_id, profile) or {})
        out.update(self._budgets.get(bible_id) or {})
        for key, value in out.items():
            if isinstance(value, dict):             # by difficulty; with no difficulty in view, the loosest
                nums = [v for v in value.values() if v is not None]
                out[key] = value.get(self._slot, max(nums) if nums else None) if self._slot else (
                    max(nums) if nums else None)
        return out


def by_slot(value, slot: str, default=None):
    """A setting that may be one value or a mapping by difficulty."""
    if isinstance(value, dict):
        return value.get(slot, value.get("challenge", default))
    return default if value is None else value


def ambiguity_for(cfg: dict, slot: str | None) -> dict:
    """The `ambiguity` block as one difficulty reads it: `risky` may be given by difficulty. With
    no difficulty in view a mapping gives its Challenge list."""
    block = dict(cfg.get("ambiguity") or {})
    risky = block.get("risky")
    if isinstance(risky, dict):
        block["risky"] = list(by_slot(risky, slot or "challenge", ()) or ())
    return block


def digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def rng_for(cfg: dict, song_hash: str, slot: str) -> random.Random:
    """The run's one random source: seeded by the config seed, the song hash and the difficulty."""
    key = f"{cfg.get('seed', 1)}|{song_hash}|{slot}".encode()
    return random.Random(int(hashlib.sha256(key).hexdigest()[:16], 16))


def audio_config(cfg: dict) -> dict:
    """The slice of the config the audio analysis reads."""
    return {"backends": dict(cfg["backends"]), "genre": cfg.get("genre"),
            "detectors": {k: dict(v) for k, v in cfg["detectors"].items()}}
