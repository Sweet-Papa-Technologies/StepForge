"""Engine self-test: does this install actually work, and if not, exactly why?

    python -m beatforge.selftest --json            # imports + both models load
    python -m beatforge.selftest --json --chart    # ... and chart a 20 s clip

One JSON object on the last line of stdout; exit 0 when every check passed.

This is what the desktop app's "Copy diagnostics" runs, and what the release
smoke test runs on every installer before it is published. It is deliberately
a module of its own with nothing but the standard library imported at the top:
`python -m beatforge` imports numpy and scipy before it parses a single
argument, so an install where one of those is broken could never report which.
Here every dependency is imported inside its own try block and the real
exception (type and message) is kept.

Nothing here touches the user's library: the charted clip is synthesized, and
it is charted through the real command line in a scratch folder that is
deleted afterwards. The report carries no file names or folder names from the
user's machine except the runtime's own location, which the app redacts.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

#: The engine's hard requirements, then what only the neural model needs.
#: (import name, what breaks without it)
MODULES = (
    ("numpy", "everything"),
    ("scipy", "audio analysis"),
    ("scipy.signal", "audio analysis"),
    ("soundfile", "reading and writing audio"),
    ("simfile", "writing .ssc/.sm files"),
    ("PIL", "chart preview images"),
    ("onnxruntime", "the StepForge Flow model"),
    ("yaml", "the StepForge Polisher (Flow v1.9)"),
)

CLIP_SECONDS = 20
CLIP_BPM = 120.0
CLIP_DIFFICULTIES = ("easy", "hard")

#: Microsoft Visual C++ runtime libraries. The app ships its own copies next to
#: python.exe; one loaded from anywhere else means the install only works on
#: machines that happen to have the VC++ redistributable.
#: msvcp140.dll, vcruntime140_1.dll, ... The digits matter: msvcp_win.dll is part
#: of Windows itself and every process loads it from System32.
VC_RUNTIME = re.compile(r"^(msvcp|vcruntime|concrt|vcomp|vccorlib)\d+[\w-]*\.dll$")


def describe(e: BaseException) -> str:
    """`ImportError: DLL load failed while importing x: The specified module…`"""
    msg = str(e).strip()
    return f"{type(e).__name__}: {msg}" if msg else type(e).__name__


def check_modules() -> dict:
    out = {}
    for name, used_for in MODULES:
        try:
            mod = importlib.import_module(name)
            out[name] = {"ok": True, "version": getattr(mod, "__version__", None)}
        except BaseException as e:                 # noqa: BLE001 — the report IS the point
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            out[name] = {"ok": False, "error": describe(e), "used_for": used_for}
    return out


def check_model(model_dir=None) -> dict:
    """Load both networks the way a chart run does (two ONNX sessions)."""
    out = {"ok": False, "weights_present": False, "version": None, "error": None}
    try:
        from .adapters.stepmania.neural import infer
        d = infer.resolve_model_dir(model_dir)
        out["weights_present"] = (d / infer.META_FILE).exists()
        if not out["weights_present"]:
            out["error"] = f"no model: {infer.META_FILE} is not in the model folder"
            return out
        model = infer.FlowModel(model_dir)
        out.update(ok=True, version=model.meta.get("version"),
                   display_name=model.meta.get("display_name"),
                   quantization=model.quantization)
    except BaseException as e:                     # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        out["error"] = describe(e)
    return out


def write_clip(path: Path, seconds: int = CLIP_SECONDS, bpm: float = CLIP_BPM) -> None:
    """A click on every beat: deterministic, a few hundred KB, nobody's song."""
    import numpy as np
    import soundfile as sf
    sr = 44100
    y = np.zeros(int(seconds * sr), np.float32)
    rng = np.random.default_rng(7)
    beat = 60.0 / bpm
    for b in range(int((seconds - 1) / beat)):
        k = int((beat + b * beat) * sr)
        y[k:k + 400] += 0.6 * rng.standard_normal(400).astype(np.float32) * np.hanning(800)[400:]
    sf.write(str(path), np.stack([y, y], axis=1), sr)


def check_mp3() -> dict:
    """Import two short MP3s the way the app does without ffmpeg: an ordinary
    one, and one with a hole in it, which only converts on the second attempt
    (`audio_convert`). Tells "MP3s do not work on this machine" from "there is
    something about that one file"."""
    out = {"ok": False, "plain": None, "damaged": None, "error": None}
    try:
        import soundfile as sf
        from .audio_convert import to_ogg
        with tempfile.TemporaryDirectory(prefix="stepforge-selftest-") as tmp:
            wav, mp3 = Path(tmp) / "clip.wav", Path(tmp) / "clip.mp3"
            write_clip(wav, seconds=5)
            y, sr = sf.read(str(wav), dtype="float32")
            sf.write(str(mp3), y, sr, format="MP3", subtype="MPEG_LAYER_III")
            data = mp3.read_bytes()
            for name, content in (("plain", data),
                                  ("damaged", data[:len(data) // 2] + bytes(5000) + data[len(data) // 2:])):
                mp3.write_bytes(content)
                try:
                    r = to_ogg(mp3, Path(tmp) / "clip.ogg")
                except Exception as e:
                    raise RuntimeError(f"the {name} MP3 did not import: {describe(e)}") from e
                if abs(r["seconds"] - 5) > 0.5:
                    raise RuntimeError(f"the {name} MP3 came out {r['seconds']} s long, not 5 s")
                out[name] = r["method"]
        out["ok"] = True
    except BaseException as e:                     # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        out["error"] = describe(e)
    return out


def read_charts(ssc: Path) -> dict:
    """{difficulty: note count} from a written .ssc, read back with the same
    library the game-facing writer uses. Raises if the file is not a simfile."""
    import simfile
    with open(ssc, encoding="utf-8") as f:
        sim = simfile.load(f)
    counts = {}
    for chart in sim.charts:
        rows = [r for r in str(chart.notes).replace(",", "\n").split() if len(r) == 4]
        counts[str(chart.difficulty).lower()] = sum(1 for r in rows if any(c in "124" for c in r))
    return counts


def check_polish(song: Path, stamped: bool = True) -> dict:
    """{difficulty: {"status", "edits_accepted"}} from a song folder charted
    with the default release, whose last stage is the StepForge Polisher.

    A chart run survives a polisher that cannot load or fails: it keeps the
    model's charts, says so on one line and exits 0. Right for a user's song,
    and exactly what an install check must not accept. Raises unless every
    chart was polished, described again and (`stamped`) signed as polished."""
    from . import chart_model
    report = json.loads((song / "report.json").read_text(encoding="utf-8"))
    if not report.get("polish"):
        raise RuntimeError("the StepForge Polisher did not run on the test chart")
    out = {}
    for d in CLIP_DIFFICULTIES:
        entry = ((report.get("charts") or {}).get(d) or {}).get("polish") or {}
        if not entry.get("status"):
            raise RuntimeError(f"the StepForge Polisher did not look at the {d} chart")
        if entry.get("refreshed") is False:
            raise RuntimeError(f"the report of the polished {d} chart was not written")
        out[d] = {"status": entry["status"], "edits_accepted": entry.get("edits_accepted")}
    if stamped:
        stamps = chart_model.stamps_in(song)
        if stamps != {chart_model.DEFAULT.label}:
            raise RuntimeError(f"the test chart is stamped {', '.join(sorted(stamps)) or 'nothing'}, "
                               f"not {chart_model.DEFAULT.label}")
    return out


def check_chart(model_dir=None) -> dict:
    """Chart the clip through the real command line, in a scratch workspace,
    with the release the app charts with by default: to-ogg (libsndfile),
    analysis (scipy), both networks (onnxruntime), the foot model, .ssc/.sm
    writing (simfile), the preview image (Pillow) and the StepForge Polisher
    with its data files (PyYAML)."""
    out = {"ok": False, "seconds": CLIP_SECONDS, "charts": {}, "polish": {}, "error": None}
    package = Path(__file__).resolve().parent
    try:
        from . import chart_model
        from .adapters.stepmania.neural import infer
        model = infer.resolve_model_dir(model_dir)
        meta = json.loads((model / infer.META_FILE).read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="stepforge-selftest-") as tmp:
            ws = Path(tmp)
            # The engine works relative to where its code is, so the scratch
            # workspace gets its own copy of the code (about a MB).
            # The polisher is a package beside this one; an install without it
            # is reported by check_polish.
            for source in (package, package.parent / "polisher"):
                if source.is_dir():
                    shutil.copytree(source, ws / "tools" / source.name,
                                    ignore=shutil.ignore_patterns("__pycache__", "tests", "*.pyc"))
            for d in ("assets/tracks", "public/assets/tracks", "public/maps", "build"):
                (ws / d).mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, PYTHONPATH=str(ws / "tools"), PYTHONNOUSERSITE="1",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                       BEATFORGE_NEURAL_MODEL_DIR=str(model))

            def run(*args: str) -> str:
                r = subprocess.run([sys.executable, "-m", "beatforge", *args], cwd=ws, env=env,
                                   capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=900)
                if r.returncode != 0:
                    tail = (r.stderr or r.stdout).strip().splitlines()[-6:]
                    raise RuntimeError(f"`beatforge {args[0]}` exited {r.returncode}: "
                                       + " | ".join(tail))
                return r.stdout

            wav = ws / "assets/tracks/selftest.wav"
            write_clip(wav)
            run("to-ogg", "--in", str(wav), "--out", str(ws / "public/assets/tracks/selftest.ogg"))
            wav.unlink()
            said = run("stepforge", "--track", "selftest",
                       "--difficulties", ",".join(CLIP_DIFFICULTIES),
                       "--engine", "neural", "--backend", "local",
                       "--chart-model", chart_model.DEFAULT.id)
            song = ws / "build" / "stepmania" / "selftest"
            missing = [n for n in ("selftest.ssc", "selftest.sm", "hard.notefield.png")
                       if not (song / n).is_file()]
            if missing:
                raise RuntimeError(f"the chart run did not write {', '.join(missing)}")
            out["charts"] = read_charts(song / "selftest.ssc")
            empty = [d for d in CLIP_DIFFICULTIES if not out["charts"].get(d)]
            if empty:
                raise RuntimeError(f"the .ssc has no notes for: {', '.join(empty)}")
            try:
                # a candidate model staged for a test build is polished, not stamped
                out["polish"] = check_polish(song, str(meta.get("version")) == chart_model.BASE_VERSION)
            except RuntimeError as e:
                why = [l.strip() for l in said.splitlines() if "[polish]" in l and " — " in l]
                raise RuntimeError(" | ".join([str(e), *why[-2:]])) from None
            out["ok"] = True
    except BaseException as e:                     # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        out["error"] = describe(e)
    return out


def loaded_libraries() -> list[str]:
    """Paths of the native libraries loaded into this process (Windows only;
    empty elsewhere and on any failure)."""
    if os.name != "nt":
        return []
    try:
        import ctypes
        from ctypes import wintypes
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                             ctypes.POINTER(wintypes.DWORD)]
        psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE,
                                               wintypes.LPWSTR, wintypes.DWORD]
        proc = kernel32.GetCurrentProcess()
        handles = (wintypes.HMODULE * 2048)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModules(proc, handles, ctypes.sizeof(handles), ctypes.byref(needed)):
            return []
        buf = ctypes.create_unicode_buffer(32768)
        paths = []
        for h in handles[: needed.value // ctypes.sizeof(wintypes.HMODULE)]:
            if psapi.GetModuleFileNameExW(proc, h, buf, len(buf)):
                paths.append(buf.value)
        return paths
    except Exception:                              # noqa: BLE001 — informational
        return []


def vc_runtime_outside(paths: list[str], runtime_root: str) -> list[str]:
    """Of `paths`, the VC++ runtime libraries that are NOT inside `runtime_root`
    (file names only). Renamed private copies inside wheels (numpy's
    `msvcp140-<hash>.dll`) live under the runtime and so never count.
    Windows path rules whatever the platform: this only ever sees Windows paths."""
    import ntpath
    norm = lambda p: ntpath.normcase(ntpath.normpath(p))    # noqa: E731
    root = norm(runtime_root).rstrip("\\") + "\\"
    out = []
    for p in paths:
        name = ntpath.basename(p).lower()
        if not VC_RUNTIME.match(name):
            continue
        if not norm(p).startswith(root):
            out.append(name)
    return sorted(set(out))


def run_selftest(chart: bool = False, model_dir=None, self_contained: bool = False) -> dict:
    report = {
        "ok": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "modules": check_modules(),
        "model": None, "mp3": None, "chart": None, "system_vc_runtime": [], "errors": [],
    }
    for name, m in report["modules"].items():
        if not m["ok"]:
            report["errors"].append(f"{name} did not import ({m['used_for']} needs it): {m['error']}")
    try:
        from . import __version__
        report["engine"] = __version__
    except Exception:                              # noqa: BLE001
        pass
    report["model"] = check_model(model_dir)
    if not report["model"]["ok"]:
        report["errors"].append(f"the model did not load: {report['model']['error']}")
    if all(report["modules"].get(m, {}).get("ok") for m in ("numpy", "soundfile")):
        report["mp3"] = check_mp3()
        if not report["mp3"]["ok"]:
            report["errors"].append(f"importing an MP3 without ffmpeg failed: {report['mp3']['error']}")
    if chart:
        if report["errors"]:
            report["chart"] = {"ok": False, "error": "skipped: the checks above failed"}
        else:
            report["chart"] = check_chart(model_dir)
            if not report["chart"]["ok"]:
                report["errors"].append(f"charting the test clip failed: {report['chart']['error']}")
    report["system_vc_runtime"] = vc_runtime_outside(loaded_libraries(), sys.base_prefix)
    if self_contained and report["system_vc_runtime"]:
        report["errors"].append(
            "these Visual C++ runtime libraries were loaded from the system, not from the app "
            "(the install would fail on a PC without the VC++ redistributable): "
            + ", ".join(report["system_vc_runtime"]))
    report["ok"] = not report["errors"]
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m beatforge.selftest", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print one JSON object")
    ap.add_argument("--chart", action="store_true",
                    help=f"also chart a synthesized {CLIP_SECONDS}-second clip end to end")
    ap.add_argument("--model-dir", dest="model_dir")
    ap.add_argument("--self-contained", action="store_true", dest="self_contained",
                    help="fail if a VC++ runtime library was loaded from outside this Python "
                         "(release builds: nothing may depend on what the PC has installed)")
    a = ap.parse_args(argv)
    try:
        report = run_selftest(chart=a.chart, model_dir=a.model_dir, self_contained=a.self_contained)
    except Exception as e:                         # noqa: BLE001 — never a bare traceback
        report = {"ok": False, "errors": [f"the self-test itself failed: {describe(e)}"],
                  "traceback": traceback.format_exc(limit=6)}
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                          # noqa: BLE001
            pass
    if a.json:
        print(json.dumps(report))
    else:
        for name, m in (report.get("modules") or {}).items():
            print(f"{name:<14} {'ok ' + str(m.get('version') or '') if m['ok'] else m['error']}")
        model = report.get("model") or {}
        print(f"{'model':<14} {'ok ' + str(model.get('version') or '') if model.get('ok') else model.get('error')}")
        if report.get("mp3"):
            print(f"{'mp3 import':<14} {'ok' if report['mp3']['ok'] else report['mp3']['error']}")
        if report.get("chart"):
            c = report["chart"]
            print(f"{'chart':<14} {'ok ' + json.dumps(c['charts']) + ' polished ' + json.dumps(c['polish']) if c['ok'] else c['error']}")
        for e in report["errors"]:
            print(f"FAILED: {e}")
        print("self-test passed" if report["ok"] else "self-test FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
