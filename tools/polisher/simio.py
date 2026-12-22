"""simio.py — read and write `.sm` and `.ssc` (design: Pipeline step 1 and 7; FR-2, FR-5, C1, C2).

The polisher only ever rewrites the note data of the charts it changed. Everything else in the
file (tags, timing, the other charts, comments, line endings) is carried over as the bytes it was
read as, so timing data cannot change and a run that edits nothing writes the input back byte for
byte.

Tags and timing are read with the `simfile` library, the same one the engine and the benchmark use.
Where each chart's note data sits in the text is found here, so it can be replaced in place.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .model import (FAKE, HOLD, LIFT, LONG_TYPES, MINE, N_COLS, ROLL, SNAPS, TAP, TPM, Chart, Grid)

AUDIO_EXTS = (".ogg", ".mp3", ".wav", ".flac", ".opus")
_HEAD = {"1": TAP, "2": HOLD, "4": ROLL, "M": MINE, "L": LIFT, "F": FAKE}
_CHAR = {TAP: "1", HOLD: "2", ROLL: "4", MINE: "M", LIFT: "L", FAKE: "F"}
_NOTES_TAG = re.compile(r"#NOTES2?\s*:", re.IGNORECASE)


class SimfileError(ValueError):
    """A simfile or chart the polisher will not read; the message says why."""


@dataclass
class ChartRef:
    index: int                                 # order among every chart in the file
    stepstype: str
    slot: str                                  # beginner .. challenge, or edit
    meter: int
    description: str
    span: tuple                                # (start, end) of the note data in the file's text
    chart: Chart | None = None                 # None when the chart is not dance-single or unreadable
    error: str = ""
    warnings: list = field(default_factory=list)

    @property
    def is_dance_single(self) -> bool:
        return self.stepstype == "dance-single"


@dataclass
class SimfileDoc:
    path: Path
    text: str
    ext: str
    refs: list
    title: str = ""
    artist: str = ""
    music: str = ""
    sha256: str = ""

    def dance_single(self) -> list:
        return [r for r in self.refs if r.is_dance_single and r.chart is not None]

    def ref(self, slot: str) -> ChartRef:
        hits = [r for r in self.dance_single() if r.slot == slot.lower()]
        if not hits:
            have = ", ".join(r.slot for r in self.dance_single()) or "none"
            raise SimfileError(f"no dance-single {slot} chart in {self.path.name} (it has: {have})")
        return hits[0]

    def render(self, changed: dict | None = None) -> bytes:
        """The file with the note data of `changed` ({chart index: Chart}) replaced."""
        text = self.text
        for ref in sorted(self.refs, key=lambda r: -r.span[0]):
            chart = (changed or {}).get(ref.index)
            if chart is None or ref.chart is None:
                continue
            if chart.keys() == ref.chart.keys() and chart.n_measures == ref.chart.n_measures:
                continue                                       # nothing changed: keep the bytes
            a, b = ref.span
            old = text[a:b]
            newline = "\r\n" if "\r\n" in old else "\n"
            lead = old[:len(old) - len(old.lstrip())]
            trail = old[len(old.rstrip()):]
            text = text[:a] + lead + notes_text(chart, newline) + trail + text[b:]
        return text.encode("utf-8", "surrogateescape")

    def write(self, path, changed: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.render(changed))
        return path


# ------------------------------------------------------------------------------------------------
# note data <-> notes
# ------------------------------------------------------------------------------------------------
def _strip_comments(text: str) -> str:
    """The text with every `// ...` comment blanked out, the same length as it came in."""
    return re.sub(r"//[^\r\n]*", lambda m: " " * len(m.group(0)), text)


def parse_notes(payload: str, chart: Chart, warnings: list | None = None) -> None:
    """Fill `chart.notes` from a simfile's note data."""
    warnings = warnings if warnings is not None else []
    measures = _strip_comments(payload).split(",")
    open_head: dict = {}
    for m, block in enumerate(measures):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        n = len(lines)
        for i, line in enumerate(lines):
            if len(line) < N_COLS:
                raise SimfileError(f"measure {m + 1}: a row of {len(line)} panels, not {N_COLS}")
            if len(line) > N_COLS:
                raise SimfileError(f"measure {m + 1}: a row of {len(line)} panels "
                                   f"(keysounds and attacks in note data are not supported)")
            tick_f = m * TPM + i * TPM / n
            tick = int(round(tick_f))
            if abs(tick_f - tick) > 1e-6:
                warnings.append(f"measure {m + 1} has {n} rows; row {i + 1} was moved onto the 192nd grid")
            for col, ch in enumerate(line):
                ch = ch.upper()
                if ch == "0":
                    continue
                if ch == "3":
                    head = open_head.pop(col, None)
                    if head is None:
                        warnings.append(f"measure {m + 1}: a hold end with no hold on panel {col}")
                    else:
                        head.length_ticks = tick - head.tick
                    continue
                kind = _HEAD.get(ch)
                if kind is None:
                    raise SimfileError(f"measure {m + 1}: note character {ch!r} is not supported")
                if col in open_head:
                    warnings.append(f"measure {m + 1}: a note inside an open hold on panel {col}")
                note = chart.add(tick, col, kind)
                if kind in LONG_TYPES:
                    open_head[col] = note
    for col, head in open_head.items():
        warnings.append(f"a hold on panel {col} never ends; read as a tap")
        head.type, head.length_ticks = TAP, 0
    chart.n_measures = len(measures)
    for n in chart.notes:
        n.origin = "base"
    chart._dirty()


def notes_text(chart: Chart, newline: str = "\n") -> str:
    """Note data for `chart`: each measure at the coarsest row count that holds its notes."""
    cells: dict = {}
    for n in chart.notes:
        cells[(n.tick, n.column)] = _CHAR[n.type]
        if n.type in LONG_TYPES:
            cells[(n.end_tick, n.column)] = "3"
    last = max((t for t, _ in cells), default=0)
    n_measures = max(chart.n_measures, last // TPM + 1)
    by_measure: dict = {}
    for (tick, col), ch in cells.items():
        by_measure.setdefault(tick // TPM, []).append((tick % TPM, col, ch))
    out = []
    for m in range(n_measures):
        items = by_measure.get(m, [])
        rows = next(s for s in SNAPS if all(pos % (TPM // s) == 0 for pos, _, _ in items))
        grid = [["0"] * N_COLS for _ in range(rows)]
        for pos, col, ch in items:
            grid[pos // (TPM // rows)][col] = ch
        out.append(newline.join("".join(r) for r in grid))
    return (newline + "," + newline).join(out)


# ------------------------------------------------------------------------------------------------
# reading a file
# ------------------------------------------------------------------------------------------------
def _note_spans(text: str, ext: str) -> list:
    """(start, end) of each chart's note data, in file order."""
    masked = _strip_comments(text)
    spans = []
    for m in _NOTES_TAG.finditer(masked):
        if m.start() > 0 and masked[m.start() - 1] not in "\r\n;" and masked[:m.start()].strip():
            continue                                           # a '#NOTES:' that does not start a tag
        start = m.end()
        end = masked.find(";", start)
        if end < 0:
            end = len(masked)
        if ext == ".sm":
            cut = start
            for _ in range(5):                 # five fields come before the note data in a .sm tag
                nxt = masked.find(":", cut, end)
                if nxt < 0:
                    raise SimfileError("a #NOTES tag with fewer than six fields")
                cut = nxt + 1
            start = cut
        spans.append((start, end))
    return spans


def timing_map(sf, sf_chart):
    """The chart's own timing (an .ssc chart may carry one), else the song's."""
    from simfile.timing import TimingData

    from beatforge.adapters.stepmania.timing import TimingMap
    td = TimingData(sf, sf_chart)
    bpms = [(float(b.beat), float(b.value)) for b in td.bpms]
    if not bpms:
        raise SimfileError("no BPM in the timing data")
    if any(v <= 0 for _, v in bpms):
        raise SimfileError("a negative or zero BPM (a warp written the old way) is not supported")
    if len(getattr(td, "warps", []) or []):
        raise SimfileError("warps are not supported")
    stops = [(float(s.beat), float(s.value)) for s in td.stops]
    delays = [(float(s.beat), float(s.value)) for s in (getattr(td, "delays", []) or [])]
    if any(v < 0 for _, v in stops + delays):
        raise SimfileError("a negative stop is not supported")
    return TimingMap(-float(td.offset), bpms, stops, delays)


def _slot(sf_chart) -> str:
    return str(sf_chart.difficulty or "edit").strip().lower()


def _meter(sf_chart) -> int:
    try:
        return int(float(sf_chart.meter))
    except (TypeError, ValueError):
        return 0


def find_simfile(folder) -> Path | None:
    files = sorted(p for p in Path(folder).iterdir() if p.is_file())
    for ext in (".ssc", ".sm"):
        hits = [p for p in files if p.suffix.lower() == ext]
        if hits:
            return hits[0]
    return None


def find_audio(folder, music_tag: str | None = None) -> Path | None:
    folder = Path(folder)
    if music_tag:
        p = folder / str(music_tag).strip()
        if p.is_file():
            return p
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            return p
    return None


def load(path) -> SimfileDoc:
    """Read a simfile (or the simfile of a song folder) with every chart it holds."""
    import simfile
    path = Path(path)
    if path.is_dir():
        found = find_simfile(path)
        if found is None:
            raise SimfileError(f"no .ssc or .sm file in {path}")
        path = found
    ext = path.suffix.lower()
    if ext not in (".sm", ".ssc"):
        raise SimfileError(f"{path.name}: not a .sm or .ssc file")
    raw = path.read_bytes()
    text = raw.decode("utf-8", "surrogateescape")
    try:
        sf = simfile.loads(raw.decode("utf-8", "replace"), strict=False)
    except Exception as e:
        raise SimfileError(f"unreadable simfile: {type(e).__name__}: {e}") from e
    spans = _note_spans(text, ext)
    if len(spans) != len(sf.charts):
        raise SimfileError(f"{path.name}: found note data for {len(spans)} charts, "
                           f"the simfile library reads {len(sf.charts)}")
    refs = []
    for i, (sf_chart, span) in enumerate(zip(sf.charts, spans)):
        ref = ChartRef(index=i, stepstype=str(sf_chart.stepstype or "").strip().lower(),
                       slot=_slot(sf_chart), meter=_meter(sf_chart),
                       description=str(sf_chart.description or ""), span=span)
        refs.append(ref)
        if not ref.is_dance_single:
            continue
        try:
            tmap = timing_map(sf, sf_chart)
            chart = Chart(
                meta={"title": str(sf.title or path.stem), "artist": str(sf.artist or ""),
                      "difficulty": ref.slot, "meter": ref.meter, "style": "dance-single",
                      "description": ref.description, "source": str(path), "index": i},
                timing={"offset": -tmap.offset_s, "bpms": [list(b) for b in tmap.bpms],
                        "stops": [list(s) for s in tmap.stops], "delays": [list(d) for d in tmap.delays]},
                grid=Grid(tmap))
            parse_notes(text[span[0]:span[1]], chart, ref.warnings)
            ref.chart = chart
        except SimfileError as e:
            ref.error = str(e)
    return SimfileDoc(path=path, text=text, ext=ext, refs=refs, title=str(sf.title or path.stem),
                      artist=str(sf.artist or ""), music=str(sf.music or ""),
                      sha256=hashlib.sha256(raw).hexdigest())
