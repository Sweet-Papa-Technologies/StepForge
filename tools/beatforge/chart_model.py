"""`beatforge stepforge --chart-model`: which StepForge Flow release charts a song.

Two are offered, and they share one neural model:

  flow-v1.9   StepForge Flow v1.9: the Flow v1.6 model, then the StepForge
              Polisher over what it wrote (polish_stage.py). The default in
              the desktop app.
  flow-v1.6   StepForge Flow v1.6, "Classic": the model's chart exactly as it
              wrote it. The polisher does not run.

So the choice does two things. It decides whether the polish stage runs, with
`--polish-profile` and the other `--polish-*` flags still saying how. And it
stamps the song folder with the release that made it, so a player can tell
the two apart on the song wheel:

  each chart's description (the step artist in .sm files), and each .ssc
  chart's #CREDIT              StepForge Flow v1.9   or   StepForge Flow v1.6
  the song's #CREDIT           the same, followed by " (AI-generated)"

The stamp is the truth about the folder, not about what was asked for. The
export is stamped v1.6 first, which is what it is; it becomes v1.9 once the
polish has succeeded. A polish that failed or was skipped leaves a v1.6 chart
stamped v1.6, and the chart the polisher saved as its base says v1.6 too.

Stamping changes those fields and nothing else: the simfiles are edited as
bytes, a field at a time, and only where a field still holds a stamp of ours
(the engine's own `StepForge (AI-generated)`, or one of the two above). Every
other byte of a Classic export, the note data included, is what the engine
writes without `--chart-model`; without the flag nothing is stamped at all.

The stamp names the Flow v1.6 model. A run by another engine (the LLM
designer, the DSP-only path) or by another Flow model is polished or not as
asked, and keeps the engine's own credit: one line says so.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .adapters.stepmania.serialize import CHART_CREDIT

#: The disclosure the engine has always written, kept on the song's #CREDIT.
AI_NOTE = "(AI-generated)"
#: `version` in the model_meta.json of the Flow model both releases run on.
BASE_VERSION = "1.6"


@dataclass(frozen=True)
class ChartModel:
    id: str
    label: str              # the stamp, and the name shown to players
    polish: bool            # the StepForge Polisher runs after the model

    @property
    def song_credit(self) -> str:
        return f"{self.label} {AI_NOTE}"


FLOW_V19 = ChartModel("flow-v1.9", "StepForge Flow v1.9", True)
FLOW_V16 = ChartModel("flow-v1.6", "StepForge Flow v1.6", False)
#: `--chart-model` choices, the default first. FLOW_V16 is also what a v1.9
#: chart is before (and without) its polish.
CHART_MODELS = {m.id: m for m in (FLOW_V19, FLOW_V16)}
DEFAULT, BASE = FLOW_V19, FLOW_V16

#: Field values that are stamps of ours, and so may be replaced by another.
_CHART_STAMPS = (CHART_CREDIT, *(m.label for m in CHART_MODELS.values()))
_SONG_STAMPS = (*_CHART_STAMPS, *(m.song_credit for m in CHART_MODELS.values()))


def _any(values) -> bytes:
    return b"(?:" + b"|".join(re.escape(v.encode()) for v in sorted(values, key=len, reverse=True)) + b")"


_SONG_FIELD = re.compile(rb"(?m)^(#CREDIT:)" + _any(_SONG_STAMPS) + rb"(;)")
_SSC_CHART_FIELD = re.compile(rb"(?m)^(#(?:CREDIT|DESCRIPTION):)" + _any(_CHART_STAMPS) + rb"(;)")
#: `#NOTES:` then the steps type, then the description: the first two fields of an .sm chart
_SM_CHART_FIELD = re.compile(rb"(#NOTES:\s*[^:;]*:\s*)" + _any(_CHART_STAMPS) + rb"(:)")


def stamp_text(data: bytes, model: ChartModel, ssc: bool) -> bytes:
    """`data`, an .ssc or .sm file, with every stamp of ours now `model`'s."""
    mark = b"#NOTEDATA:" if ssc else b"#NOTES:"
    cut = data.find(mark)
    head, charts = (data, b"") if cut < 0 else (data[:cut], data[cut:])
    head = _SONG_FIELD.sub(lambda m: m.group(1) + model.song_credit.encode() + m.group(2), head)
    field = _SSC_CHART_FIELD if ssc else _SM_CHART_FIELD
    charts = field.sub(lambda m: m.group(1) + model.label.encode() + m.group(2), charts)
    return head + charts


def stamp_folder(folder, model: ChartModel) -> list:
    """Stamp the simfiles of the exported song folder `folder` as `model`'s.
    Returns the files that changed. The polisher's own copies under
    `polisher/` are not touched: its base is the chart before the polish."""
    changed = []
    for path in sorted(Path(folder).iterdir()):
        ext = path.suffix.lower()
        if not path.is_file() or ext not in (".ssc", ".sm"):
            continue
        data = path.read_bytes()
        stamped = stamp_text(data, model, ext == ".ssc")
        if stamped != data:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(stamped)
            os.replace(tmp, path)
            changed.append(path)
    return changed


def stamps_in(folder) -> set:
    """The chart stamps found in `folder`'s simfiles (for tests and checks)."""
    found = set()
    for path in sorted(Path(folder).iterdir()):
        ext = path.suffix.lower()
        if path.is_file() and ext in (".ssc", ".sm"):
            data = path.read_bytes()
            for stamp in _CHART_STAMPS:
                field = _SSC_CHART_FIELD if ext == ".ssc" else _SM_CHART_FIELD
                if any(m.group(0).rstrip(b";:").endswith(stamp.encode()) for m in field.finditer(data)):
                    found.add(stamp)
    return found


def base_model_of(report: dict | None) -> str | None:
    """Why `report` (an export's, from `build_song`) is NOT a Flow v1.6 export,
    in a few words; None when it is one."""
    report = report or {}
    if report.get("mode") != "neural":
        return f"the {report.get('mode') or 'unknown'} engine"
    model_dir = (report.get("engine") or {}).get("model_dir")
    try:
        meta = json.loads((Path(str(model_dir or "")) / "model_meta.json").read_text())
    except (OSError, ValueError):
        return "a Flow model with no readable model_meta.json"
    if not isinstance(meta, dict):
        return "a Flow model with no readable model_meta.json"
    version = str(meta.get("version") or "")
    if version != BASE_VERSION:
        return str(meta.get("display_name") or f"Flow model version {version or 'unknown'}")
    return None


def record(folder, asked: ChartModel, stamped: ChartModel | None) -> None:
    """Say in the folder's report.json which release was asked for and which
    one the charts are stamped as (`chart_model`: id, label, polished)."""
    path = Path(folder) / "report.json"
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return
    if not isinstance(report, dict):
        return
    report["chart_model"] = {"asked": asked.id,
                             "id": stamped.id if stamped else None,
                             "label": stamped.label if stamped else None,
                             "polished": bool(stamped and stamped.polish)}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    os.replace(tmp, path)
