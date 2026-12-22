"""bible.py — the Step Bible as data (design: Step Bible as data; FR-23, FR-24, FR-25, C6).

The polisher's pattern rules, counting thresholds, budgets, hazards and cue tolerances live in one
versioned data file, `data/step_bible.yaml`, and are read from it at run time. This module loads
that file, checks it against `data/bible.schema.json` and refuses to run on a file that does not
match, naming the entry and the field at fault. It also compares the file's IDs with the IDs
written in the rulebook document (`docs/v4/Step Bible.md`), in both directions.

The check is done in plain Python, with the schema file as its declarative source, because the
shipped app may not have the `jsonschema` package. When that package is importable it is run as
well, so the two can never drift apart unnoticed.

    bible = load_bible()
    bible.rule("spin", "ddr", "challenge")          # 'allow' | 'deny' | 'marked_only'
    bible.limit("step", "max_snap", "sm_casual", "easy")
    bible.budget("jump", "itg_stamina")
    bible.trigger_table("ddr")["sustain"]           # ['hold', 'rail']
"""
from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
BIBLE_PATH = DATA / "step_bible.yaml"
SCHEMA_PATH = DATA / "bible.schema.json"
DOC_PATH = Path(__file__).resolve().parents[2] / "docs" / "v4" / "Step Bible.md"

_CONFIDENCE_RANK = {"well_sourced": 0, "partly_sourced": 1, "thin": 2, "synthesis": 3}
_MISSING = object()


class BibleError(ValueError):
    """A Bible data file the polisher refuses to run with. `problems` lists every fault found."""

    def __init__(self, problems, path=None):
        self.problems = list(problems)
        self.path = path
        head = f"{Path(path).name}: " if path else ""
        more = f" (and {len(self.problems) - 1} more)" if len(self.problems) > 1 else ""
        super().__init__(f"{head}invalid Step Bible data: {self.problems[0]}{more}")


# ------------------------------------------------------------------------------------------------
# reading
# ------------------------------------------------------------------------------------------------
def _read(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(text, Loader=loader)


def _plain(value):
    """The data with every mapping key as a string, so a YAML file and a JSON file read alike."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _int_keys(value):
    """Limits are keyed by note value in places (`{8: 0.25}`); give those keys back as integers."""
    if isinstance(value, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): _int_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_int_keys(v) for v in value]
    return value


@lru_cache(maxsize=4)
def _schema_cached(path: str, stamp) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_schema(path=None) -> dict:
    path = Path(path or SCHEMA_PATH)
    st = path.stat()
    return _schema_cached(str(path), (st.st_mtime_ns, st.st_size))


def vocabulary(name: str, schema: dict | None = None) -> tuple:
    """One of the schema's closed word lists: profile, slot, family, rule, cue_type, hazard,
    confidence."""
    return tuple((schema or load_schema())["$defs"][name]["enum"])


# ------------------------------------------------------------------------------------------------
# schema check (the subset of JSON Schema the schema file uses)
# ------------------------------------------------------------------------------------------------
_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
    or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}
_KNOWN = frozenset({
    "$schema", "$id", "$defs", "$ref", "title", "description", "type", "enum", "const", "required",
    "properties", "additionalProperties", "propertyNames", "items", "minItems", "maxItems",
    "uniqueItems", "minimum", "maximum", "pattern", "minLength", "minProperties", "maxProperties",
    "allOf", "anyOf", "if", "then", "else",
})


def _show(value) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= 60 else text[:57] + "..."


def _check(value, schema: dict, root: dict, path: tuple, out: list) -> None:
    """Append (path, message) to `out` for every way `value` breaks `schema`."""
    unknown = set(schema) - _KNOWN
    if unknown:
        raise BibleError([f"bible.schema.json uses a keyword this loader does not read: {sorted(unknown)[0]}"])
    ref = schema.get("$ref")
    if ref is not None:
        node = root
        for part in ref.lstrip("#/").split("/"):
            node = node[part]
        _check(value, node, root, path, out)
    kinds = schema.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(_TYPES[k](value) for k in kinds):
            out.append((path, f"expected {' or '.join(kinds)}, found {_show(value)}"))
            return
    if "enum" in schema and value not in schema["enum"]:
        out.append((path, f"{_show(value)} is not one of {', '.join(map(str, schema['enum']))}"))
    if "const" in schema and value != schema["const"]:
        out.append((path, f"expected {_show(schema['const'])}, found {_show(value)}"))
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append((path, f"{_show(value)} does not match the pattern {schema['pattern']}"))
        if len(value) < schema.get("minLength", 0):
            out.append((path, "must not be empty"))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            out.append((path, f"{value} is below the minimum {schema['minimum']}"))
        if "maximum" in schema and value > schema["maximum"]:
            out.append((path, f"{value} is above the maximum {schema['maximum']}"))
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            out.append((path, f"needs at least {schema['minItems']} item(s)"))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            out.append((path, f"allows at most {schema['maxItems']} item(s)"))
        if schema.get("uniqueItems"):
            seen = []
            for item in value:
                if item in seen:
                    out.append((path, f"{_show(item)} is listed twice"))
                    break
                seen.append(item)
        if "items" in schema:
            for i, item in enumerate(value):
                _check(item, schema["items"], root, path + (i,), out)
    if isinstance(value, dict):
        for key in schema.get("required", ()):
            if key not in value:
                out.append((path + (key,), "required field is missing"))
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value:
                _check(value[key], sub, root, path + (key,), out)
        extra = schema.get("additionalProperties")
        if extra is not None:
            for key in value:
                if key in props:
                    continue
                if extra is False:
                    out.append((path + (key,), "unknown field"))
                elif isinstance(extra, dict):
                    _check(value[key], extra, root, path + (key,), out)
        if "propertyNames" in schema:
            for key in value:
                bad: list = []
                _check(key, schema["propertyNames"], root, path + (key,), bad)
                out.extend((p, "unknown key: " + m) for p, m in bad)
        if len(value) < schema.get("minProperties", 0):
            out.append((path, f"needs at least {schema['minProperties']} field(s)"))
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            out.append((path, f"allows at most {schema['maxProperties']} field(s), found {', '.join(value)}"))
    for sub in schema.get("allOf", ()):
        _check(value, sub, root, path, out)
    if "anyOf" in schema:
        tries = []
        for sub in schema["anyOf"]:
            found: list = []
            _check(value, sub, root, path, found)
            tries.append(found)
        if all(tries):
            out.extend(min(tries, key=len))
    if "if" in schema:
        probe: list = []
        _check(value, schema["if"], root, path, probe)
        branch = schema.get("else" if probe else "then")
        if branch is not None:
            _check(value, branch, root, path, out)


def _where(data, path: tuple) -> str:
    """A path in words: `entry 'jack' (entries[5]): field 'hazards[1]'`."""
    def join(parts) -> str:
        text = ""
        for p in parts:
            text += f"[{p}]" if isinstance(p, int) else (("." if text else "") + str(p))
        return text

    if len(path) >= 2 and path[0] == "entries" and isinstance(path[1], int):
        entries = data.get("entries") if isinstance(data, dict) else None
        entry = entries[path[1]] if isinstance(entries, list) and path[1] < len(entries) else None
        name = entry.get("id") if isinstance(entry, dict) else None
        label = f"entry {name!r} (entries[{path[1]}])" if isinstance(name, str) else f"entries[{path[1]}]"
        rest = join(path[2:])
        return f"{label}: field {rest!r}" if rest else label
    return f"field {join(path)!r}" if path else "the file"


def _semantic(data: dict, schema: dict) -> list:
    """Checks a schema cannot say: unique IDs, references between entries, regular limit tables."""
    out = []
    entries = data["entries"]
    ids = [e["id"] for e in entries]
    known = set(ids)
    profiles = set(schema["$defs"]["profile"]["enum"])
    slots = set(schema["$defs"]["slot"]["enum"])
    seen: set = set()
    for i, entry in enumerate(entries):
        eid = entry["id"]
        here = f"entry {eid!r} (entries[{i}])"
        if eid in seen:
            out.append(f"{here}: field 'id': the ID is used by an earlier entry too")
        seen.add(eid)
        if eid.startswith("anti_") != (entry["family"] == "anti"):
            out.append(f"{here}: field 'family': the anti family and the anti_ prefix go together")
        detect = entry["detect"]
        refs = [("of", detect.get("of"))] + [("ids", r) for r in detect.get("ids") or ()]
        for key, ref in refs:
            if ref is not None and ref not in known:
                out.append(f"{here}: field 'detect.{key}': {ref!r} is not a Bible ID")
        tol = detect.get("tolerance")
        if tol is not None and tol not in data["tolerances"]:
            out.append(f"{here}: field 'detect.tolerance': {tol!r} is not a key of tolerances")
        for key, table in (entry.get("limits") or {}).items():
            if not isinstance(table, dict):
                continue
            by_profile = set(table) & (profiles | {"default"})
            if by_profile and set(table) - profiles - {"default"}:
                bad = sorted(set(table) - profiles - {"default"})[0]
                out.append(f"{here}: field 'limits.{key}': {bad!r} is not a profile (or 'default')")
                continue
            for name, row in (table.items() if by_profile else (("", table),)):
                if isinstance(row, dict) and set(row) & slots and set(row) - slots:
                    bad = sorted(set(row) - slots)[0]
                    field = f"limits.{key}.{name}" if name else f"limits.{key}"
                    out.append(f"{here}: field {field!r}: {bad!r} is not a difficulty slot")
    for scope, table in data["trigger_overrides"].items():
        for cue, cands in table.items():
            for cand in cands:
                if cand not in known:
                    out.append(f"field 'trigger_overrides.{scope}.{cue}': {cand!r} is not a Bible ID")
    return out


def validate(data, schema: dict | None = None) -> list:
    """Every problem with a loaded Bible file, as sentences naming the entry and field. Empty
    when the file is valid."""
    schema = schema or load_schema()
    if not isinstance(data, dict):
        return ["the file must be a mapping with version, entries, tolerances and trigger_overrides"]
    data = _plain(data)
    found: list = []
    _check(data, schema, schema, (), found)
    problems = []
    for path, message in found:
        line = f"{_where(data, path)}: {message}"
        if line not in problems:
            problems.append(line)
    if not problems:
        problems = _semantic(data, schema)
    if not problems:
        problems = _with_jsonschema(data, schema)
    return problems


def _with_jsonschema(data: dict, schema: dict) -> list:
    """A second opinion from the jsonschema package, when it is installed."""
    try:
        import jsonschema
    except Exception:
        return []
    try:
        validator = jsonschema.validators.validator_for(schema)(schema)
        errors = sorted(validator.iter_errors(data), key=lambda e: list(map(str, e.absolute_path)))
    except Exception as e:                                  # a broken schema must not pass silently
        return [f"bible.schema.json could not be used by jsonschema: {type(e).__name__}: {e}"]
    return [f"{_where(data, tuple(e.absolute_path))}: {e.message}" for e in errors]


# ------------------------------------------------------------------------------------------------
# the Bible
# ------------------------------------------------------------------------------------------------
class Bible:
    """The loaded rulebook. Treat everything it hands back as read-only."""

    def __init__(self, data: dict, path=None, schema: dict | None = None, _checked: bool = False):
        self.schema = schema or load_schema()
        if not _checked:
            problems = validate(data, self.schema)
            if problems:
                raise BibleError(problems, path)
            data = _plain(data)
        self.path = Path(path) if path else None
        self.version = data["version"]
        self.source_document = data["source_document"]
        self.profiles = vocabulary("profile", self.schema)
        self.slots = vocabulary("slot", self.schema)
        self.cue_types = vocabulary("cue_type", self.schema)
        self.hazard_names = vocabulary("hazard", self.schema)
        self.entries = {}
        for entry in data["entries"]:
            if "limits" in entry:
                entry["limits"] = _int_keys(entry["limits"])
            self.entries[entry["id"]] = entry
        self.ids = list(self.entries)
        self.tolerances = data["tolerances"]
        self.trigger_overrides = data["trigger_overrides"]
        self._order = {eid: i for i, eid in enumerate(self.ids)}
        self._tables: dict = {}

    def __repr__(self) -> str:
        return f"Bible(version={self.version!r}, entries={len(self.ids)})"

    # ---- lookups --------------------------------------------------------------------------- #
    def entry(self, bible_id: str) -> dict:
        try:
            return self.entries[bible_id]
        except KeyError:
            raise KeyError(f"no Step Bible entry {bible_id!r}") from None

    def _profile(self, profile: str) -> str:
        if profile not in self.profiles:
            raise KeyError(f"no audience profile {profile!r} (one of {', '.join(self.profiles)})")
        return profile

    def _slot(self, slot) -> str:
        """An Edit chart, or any slot the Bible does not name, is ruled like a Challenge chart."""
        slot = str(slot).lower()
        return slot if slot in self.slots else self.slots[-1]

    def family(self, bible_id: str) -> str:
        return self.entry(bible_id)["family"]

    def ids_in(self, family: str) -> list:
        return [i for i in self.ids if self.entries[i]["family"] == family]

    def rule(self, bible_id: str, profile: str, slot: str) -> str:
        """'allow', 'deny' or 'marked_only' for this pattern, crowd and difficulty."""
        return self.entry(bible_id)["audiences"][self._profile(profile)][self._slot(slot)]

    def limit(self, bible_id: str, key: str, profile: str, slot: str, default=None):
        """A numeric rule from the entry's `limits` block: the value for this profile and slot,
        `default` when the entry sets none. A limit may be one value, a table by slot, or a table
        by profile (with `default`) of either."""
        value = (self.entry(bible_id).get("limits") or {}).get(key, _MISSING)
        if isinstance(value, dict) and (set(value) & (set(self.profiles) | {"default"})):
            value = value.get(self._profile(profile), value.get("default", _MISSING))
        if isinstance(value, dict) and (set(value) & set(self.slots)):
            value = value.get(self._slot(slot), _MISSING)
        return default if value is _MISSING or value is None else value

    def verdict(self, bible_id: str, profile: str, slot: str, snap=None, length=None) -> str:
        """`rule()` with the entry's speed and length limits applied: 'deny' as well when `snap`
        (a note value, 16 for 16ths) is finer than `limits.max_snap`, or `length` (rows in one
        instance) is past `limits.max_length`."""
        rule = self.rule(bible_id, profile, slot)
        if rule == "deny":
            return rule
        cap = self.limit(bible_id, "max_snap", profile, slot)
        if snap is not None and cap is not None and snap > cap:
            return "deny"
        cap = self.limit(bible_id, "max_length", profile, slot)
        if length is not None and cap is not None and length > cap:
            return "deny"
        return rule

    def budget(self, bible_id: str, profile: str) -> dict:
        """{'per_section', 'per_100_notes', 'provisional'} (and 'per_song' where one is set) for
        this profile."""
        budget = self.entry(bible_id)["budget"]
        self._profile(profile)
        if "default" in budget:
            budget = budget.get(profile, budget["default"])
        out = {"per_section": None, "per_100_notes": None}
        out.update(budget)
        return out

    def hazards(self, bible_id: str) -> list:
        return list(self.entry(bible_id)["hazards"])

    def tolerance(self, cue_type: str) -> dict:
        """Thresholds of a cue's "expressed" test, or of a shared measurement (`onset_align`)."""
        return dict(self.tolerances.get(cue_type) or {})

    def detect(self, bible_id: str) -> dict:
        return self.entry(bible_id)["detect"]

    def generate(self, bible_id: str) -> dict:
        return self.entry(bible_id)["generate"]

    def template(self, bible_id: str):
        return self.entry(bible_id)["generate"].get("template")

    def allowed_anywhere(self, bible_id: str, profile: str) -> bool:
        return any(v != "deny" for v in self.entry(bible_id)["audiences"][self._profile(profile)].values())

    # ---- trigger table --------------------------------------------------------------------- #
    def trigger_table(self, profile: str) -> dict:
        """Cue type -> candidate pattern IDs in preference order for this profile, from the
        entries' `triggers`. An entry the profile denies at every slot is left out. Order: entries
        the crowd asks for (`wanted_by`) first, sourced triggers before inferred ones, then by
        where the cue sits in the entry's trigger list, better evidence first, file order last.
        `trigger_overrides` (`default`, then the profile) replaces a cue's list."""
        self._profile(profile)
        if profile not in self._tables:
            ranked = {cue: [] for cue in self.cue_types}
            for eid in self.ids:
                entry = self.entries[eid]
                if not self.allowed_anywhere(eid, profile):
                    continue
                wanted = entry.get("wanted_by")
                for pos, cue in enumerate(entry["triggers"]):
                    key = (0 if wanted is None or profile in wanted else 1, bool(entry["synthesis"]), pos,
                           _CONFIDENCE_RANK[entry["confidence"]], self._order[eid])
                    ranked[cue].append((key, eid))
            table = {cue: [eid for _, eid in sorted(items)] for cue, items in ranked.items()}
            for scope in ("default", profile):
                for cue, cands in (self.trigger_overrides.get(scope) or {}).items():
                    table[cue] = [c for c in cands if self.allowed_anywhere(c, profile)]
            self._tables[profile] = table
        return {cue: list(cands) for cue, cands in self._tables[profile].items()}


@lru_cache(maxsize=8)
def _load_cached(path: str, stamp) -> dict:
    """The file read and checked once per version of it on disk."""
    p = Path(path)
    try:
        data = _read(p)
    except Exception as e:
        raise BibleError([f"the file could not be read: {type(e).__name__}: {e}"], p) from e
    problems = validate(data)
    if problems:
        raise BibleError(problems, p)
    return _plain(data)


def load_bible(path=None) -> Bible:
    """The Bible from `path` (.yaml, .yml or .json; default `data/step_bible.yaml`, and a bare file
    name is looked up in `data/`). Raises `BibleError` on a file that fails the schema."""
    p = Path(path) if path else BIBLE_PATH
    if not p.is_file() and not p.is_absolute() and (DATA / p).is_file():
        p = DATA / p
    if not p.is_file():
        raise BibleError([f"no Bible data file at {p}"], p)
    st = p.stat()
    data = _load_cached(str(p.resolve()), (st.st_mtime_ns, st.st_size))
    return Bible(copy.deepcopy(data), p, _checked=True)     # a fresh copy: a run may lay overrides on it


# ------------------------------------------------------------------------------------------------
# check-bible
# ------------------------------------------------------------------------------------------------
_TICKED = re.compile(r"`([a-z][a-z0-9_]*)`")


def document_ids(md_path=None) -> set:
    """The IDs the rulebook document defines: the backticked names on its `**ID:**` lines, and
    the first column of any table whose first header cell is `ID` (the anti-pattern table)."""
    text = Path(md_path or DOC_PATH).read_text(encoding="utf-8")
    ids: set = set()
    in_id_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if "**ID:**" in stripped:
            ids.update(_TICKED.findall(stripped.split("**ID:**", 1)[1]))
        if not stripped.startswith("|"):
            in_id_table = False
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if cells and cells[0] == "ID":
            in_id_table = True
        elif in_id_table:
            match = _TICKED.fullmatch(cells[0]) if cells else None
            if match:
                ids.add(match.group(1))
    return ids


def check_bible(bible_path=None, doc_path=None, notes: list | None = None) -> list:
    """Problems with the Bible data file: schema faults, IDs the document has and the file lacks,
    and the reverse (FR-25). An empty list means the file is sound. Where the document is not
    there to compare with (the shipped app), that comparison is skipped and a line saying so is
    added to `notes`."""
    path = Path(bible_path) if bible_path else BIBLE_PATH
    try:
        data = _read(path)
    except Exception as e:
        return [f"{path.name}: the file could not be read: {type(e).__name__}: {e}"]
    try:
        problems = validate(data)
    except BibleError as e:
        return list(e.problems)
    problems = [f"{path.name}: {p}" for p in problems]
    doc = Path(doc_path) if doc_path else DOC_PATH
    if not doc.is_file():
        if notes is not None:
            notes.append(f"document not found at {doc}: the ID comparison was skipped")
        return problems
    entries = data.get("entries") if isinstance(data, dict) else None
    in_file = {e["id"] for e in entries or () if isinstance(e, dict) and isinstance(e.get("id"), str)}
    in_doc = document_ids(doc)
    for missing in sorted(in_doc - in_file):
        problems.append(f"{path.name}: ID {missing!r} is in {doc.name} but has no entry in the data file")
    for extra in sorted(in_file - in_doc):
        problems.append(f"{path.name}: entry {extra!r} is in the data file but not in {doc.name}")
    return problems


def main(argv=None) -> int:
    """`python -m polisher.bible [bible file] [document]`: print problems, exit 1 when there are any."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    notes: list = []
    problems = check_bible(args[0] if args else None, args[1] if len(args) > 1 else None, notes)
    for line in notes:
        print("note:", line)
    for line in problems:
        print(line)
    if not problems:
        print("Step Bible data file: OK")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
