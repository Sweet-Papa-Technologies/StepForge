"""python -m polisher — the command-line front end (design: CLI, outputs, logging and app integration).

    polish <audio> <simfile>     run the full pipeline and write the polished chart
    analyze <audio> <simfile>    detectors and chart analysis only: song map, chart map, cue sheet
    ablate <audio> <simfile>     run a matrix of configs and write one comparison table
    measure <simfile>            print the Bible metrics of any chart
    check-bible                  validate the Bible data file against its schema and the document

`<audio> <simfile>` may also be given as one song folder. Exit codes: 0 done, 1 the run failed,
2 bad arguments or config, 130 cancelled.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path


def _common(p: argparse.ArgumentParser, out: bool = True) -> None:
    p.add_argument("--profile", help="ddr, itg_tech, itg_stamina, sm_casual (default) or keyboard; or a profile file")
    p.add_argument("--config", help="a config file (.yaml or .json)")
    p.add_argument("--preset", help="passthrough, dsp_full, model_full, analysis_only or subtractive_only")
    p.add_argument("--seed", type=int)
    p.add_argument("--difficulty", default="all", help="one slot, several separated by commas, or all")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="sets",
                   help="one-off override, e.g. --set pass.P11_streams.state=off")
    p.add_argument("--backend", help="dsp (default), stems, notes or model")
    p.add_argument("--sliders", metavar="JSON",
                   help="what each difficulty was asked for by the sliders it was made with (a JSON file, "
                        "or the JSON itself): the polisher then works to those numbers, not against "
                        "them. See sliders.py; --set sliders.follow=off ignores it")
    p.add_argument("--cache", help="folder for cached audio analysis (default: <out>/.cache)")
    if out:
        p.add_argument("--out", help="output folder (default: <song folder>/polished)")
        p.add_argument("--in-place", action="store_true",
                       help="write the polished chart over the song's simfile; the original is kept in "
                            "<song folder>/polisher/base and is what every later in-place run starts from")
    p.add_argument("--progress-json", action="store_true", help="one JSON progress object per line on stdout")
    p.add_argument("--quiet", action="store_true")


def _song(paths: list) -> tuple:
    """(audio or None, simfile) from `<audio> <simfile>`, `<simfile>` or `<song folder>`."""
    if len(paths) == 2:
        return paths[0], paths[1]
    if len(paths) == 1:
        return None, paths[0]
    raise SystemExit("expected <audio> <simfile>, or one song folder")


def _write_atomic(path: Path, data: bytes) -> None:
    """Replace a file in one step, so a run that is killed part-way never leaves half a simfile."""
    tmp = path.with_name(path.name + ".polisher-tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="polisher", description="StepForge Polisher")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("polish", "analyze", "ablate"):
        p = sub.add_parser(name)
        p.add_argument("paths", nargs="+", metavar="<audio> <simfile>")
        _common(p)
        if name == "ablate":
            p.add_argument("--matrix", default="passes,detectors,profiles",
                           help="which groups to vary: passes, detectors, profiles, backends, gates")
            p.add_argument("--pairs", help="run a set: <paths> is the folder of song folders and this is a file "
                                           "of lines <song folder name> <difficulty>")
            p.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("bench", help="polish every song folder under a root and report the metrics before and after")
    p.add_argument("root")
    _common(p)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--keys", help="only folders whose name starts with one of these (comma list, or a file of lines)")
    p.add_argument("--limit", type=int)
    p.add_argument("--reference", help="a second root of song folders, measured only (human-made charts, say)")
    p = sub.add_parser("blind-pack", help="base-against-polished pairs for play testing, with a key and a vote sheet")
    p.add_argument("root", help="the folder that holds the song folders")
    _common(p)
    p.add_argument("--pairs", required=True, help="a file of lines: <song folder name> <difficulty> [group]")
    p.add_argument("--pack-id", default="polish01")
    p.add_argument("--titles", help="a JSON file {song folder name: title to show}")
    p.add_argument("--base-name", default="base", help="what the key calls the unpolished side")
    p.add_argument("--draw-seed", type=int, help="seed for which side of a pair is A (default: the config's seed); "
                                                  "a rebuilt pack should use a new one, so an old key says nothing about it")
    p = sub.add_parser("measure")
    p.add_argument("simfile")
    _common(p, out=False)
    p.add_argument("--songmap", help="a songmap.json, to add the metrics that need the song")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("check-bible")
    p.add_argument("--bible", help="the Bible data file (default: the shipped one)")
    p.add_argument("--doc", help="the Step Bible document (default: docs/v4/Step Bible.md)")
    args = ap.parse_args(argv)

    from . import config as config_mod
    if args.command == "check-bible":
        from .bible import check_bible
        problems = check_bible(args.bible, args.doc)
        for line in problems:
            print(line)
        print("Bible data file: OK" if not problems else f"Bible data file: {len(problems)} problem(s)")
        return 0 if not problems else 1

    try:
        cfg = config_mod.resolve(profile=args.profile, config=args.config, preset=args.preset, sets=args.sets,
                                 seed=args.seed, backend=args.backend, sliders=getattr(args, "sliders", None))
    except config_mod.ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2

    from . import pipeline
    if args.command == "measure":
        try:
            songmap = json.loads(Path(args.songmap).read_text()) if args.songmap else None
            res = pipeline.measure(args.simfile, cfg, args.difficulty, songmap=songmap)
        except pipeline.PolishError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(res, indent=1))
        else:
            keys = list(dict.fromkeys(k for m in res.values() for k in m))
            print("metric".ljust(26) + "".join(s.rjust(12) for s in res))
            for k in keys:
                print(k.ljust(26) + "".join(str(m.get(k, "")).rjust(12) for m in res.values()))
        return 0

    if args.command == "ablate" and args.pairs:
        from . import ablate, pack
        out = Path(args.out) if args.out else Path("polisher-ablation")
        base = {"profile": args.profile, "config": args.config, "preset": args.preset, "sets": args.sets,
                "seed": args.seed, "backend": args.backend}
        try:
            songs = [(k, slot) for k, slot, _g in pack.read_pairs(Path(args.pairs).read_text())]
            res = ablate.run_set(args.paths[0], songs, out, [g.strip() for g in args.matrix.split(",") if g.strip()],
                                 base, cache_dir=args.cache or str(out / ".cache"), workers=args.workers,
                                 log=None if args.quiet else print)
        except (pipeline.PolishError, config_mod.ConfigError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0 if not res["errors"] else 1

    if args.command == "blind-pack":
        from . import pack
        base = {"profile": args.profile, "config": args.config, "preset": args.preset, "sets": args.sets,
                "seed": args.seed, "backend": args.backend}
        out = Path(args.out) if args.out else Path("polisher-playtest")
        try:
            titles = json.loads(Path(args.titles).read_text()) if args.titles else None
            res = pack.build(args.root, pack.read_pairs(Path(args.pairs).read_text()), out, args.pack_id, base,
                             titles=titles, seed=cfg["seed"] if args.draw_seed is None else args.draw_seed,
                             cache_dir=args.cache or str(out / ".cache"),
                             base_name=args.base_name, log=None if args.quiet else print)
        except (pipeline.PolishError, OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=1))
        return 0

    if args.command == "bench":
        from . import bench
        keys = None
        if args.keys:
            src = Path(args.keys)
            keys = [k for k in (src.read_text().split() if src.is_file() else args.keys.split(",")) if k.strip()]
        out = Path(args.out) if args.out else Path("polisher-bench")
        base = {"profile": args.profile, "config": args.config, "preset": args.preset, "sets": args.sets,
                "seed": args.seed, "backend": args.backend}
        tell = (lambda step, f: print(json.dumps({"event": "progress", "step": step, "fraction": round(f, 4)}),
                                      flush=True)) if args.progress_json else None
        try:
            summary = bench.run(args.root, out, base, args.difficulty, cache_dir=args.cache or str(out / ".cache"),
                                workers=args.workers, keys=keys, limit=args.limit, reference=args.reference,
                                log=None if args.quiet else print, progress=tell)
        except (pipeline.PolishError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0 if not summary["errors"] else 1

    audio, simfile = _song(args.paths)
    sim_path = Path(simfile)
    folder = sim_path if sim_path.is_dir() else sim_path.parent
    in_place = bool(getattr(args, "in_place", False)) and args.command == "polish"
    if in_place:
        from . import simio
        target = simio.find_simfile(folder) if sim_path.is_dir() else sim_path
        if target is None:
            print(f"error: no .ssc or .sm file in {folder}", file=sys.stderr)
            return 1
        out_dir = folder / "polisher"
        saved = out_dir / "base" / target.name
        from .pipeline import sibling_of
        twin = sibling_of(target)
        notes = []
        for src in (target, twin):
            if src is None:
                continue
            kept, last, now = out_dir / "base" / src.name, out_dir / src.name, src.read_bytes()
            if not kept.is_file():                      # first run: the file as it stands is the base chart
                (out_dir / "base").mkdir(parents=True, exist_ok=True)
                _write_atomic(kept, now)
            elif now != kept.read_bytes() and not (last.is_file() and now == last.read_bytes()):
                # neither the saved base nor what the last polish wrote: the chart was made again since.
                # It is the new base; the old one is kept once, so no original is ever lost.
                _write_atomic(kept.with_name(kept.name + ".previous"), kept.read_bytes())
                _write_atomic(kept, now)
                notes.append(f"in place: {src.name} changed since the last polish; it is the new base chart "
                             f"(the earlier base is {kept.name}.previous)")
        if audio is None:
            found = simio.find_audio(folder)
            audio = str(found) if found else None
        simfile = str(saved)
    else:
        out_dir = Path(args.out) if args.out else folder / ("polished" if args.command != "ablate" else "ablation")
    cache = Path(args.cache) if args.cache else out_dir / ".cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / f"{args.command}.log", "w", encoding="utf-8")

    def log(line: str) -> None:
        log_file.write(line + "\n")
        if not args.quiet and not line.startswith("edit "):
            print(line, file=sys.stderr)
    for line in (notes if in_place else ()):
        log(line)
    if (cfg.get("sliders") or {}).get("told"):
        log("sliders: " + "; ".join(cfg["sliders"]["told"]))

    def progress(step: str, fraction: float) -> None:
        if args.progress_json:
            print(json.dumps({"event": "progress", "step": step, "fraction": round(float(fraction), 4)}), flush=True)

    stop = {"now": False}

    def on_signal(signum, frame):
        stop["now"] = True
    before = {}                                         # handed back at the end: a caller may run this in its process
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            before[sig] = signal.signal(sig, on_signal)
        except (ValueError, OSError):
            pass

    try:
        if args.command == "polish":
            res = pipeline.polish(audio, simfile, cfg, out_dir, args.difficulty, cache_dir=cache, log=log,
                                  progress=progress, cancel=lambda: stop["now"])
            if in_place:
                _write_atomic(target, Path(res["output"]).read_bytes())
                res["output"] = str(target)
                if twin is not None and (res.get("sibling") or {}).get("output"):
                    _write_atomic(twin, Path(res["sibling"]["output"]).read_bytes())
                log(f"in place: {target} now holds the polished chart; the original is {saved}")
            done = {"event": "done", "output": res["output"], "report": str(out_dir / "report.html"),
                    "base": str(out_dir / "base" / Path(res["output"]).name),
                    "charts": [{"slot": c["slot"], "status": c["status"], "edits_accepted": c["edits_accepted"],
                                "score_before": c["score_before"], "score_after": c["score_after"]}
                               for c in res["charts"]], "seconds": res["seconds"]}
        elif args.command == "analyze":
            res = pipeline.analyze(audio, simfile, cfg, out_dir, args.difficulty, cache_dir=cache, log=log,
                                   progress=progress)
            done = {"event": "done", **res}
        else:
            from .ablate import run_matrix
            res = run_matrix(audio, simfile, out_dir, groups=[g.strip() for g in args.matrix.split(",") if g.strip()],
                             base=dict(profile=args.profile, config=args.config, preset=args.preset, sets=args.sets,
                                       seed=args.seed, backend=args.backend),
                             difficulty=args.difficulty, cache_dir=cache, log=log, progress=progress,
                             cancel=lambda: stop["now"])
            done = {"event": "done", "table": res["table"], "variants": len(res["rows"])}
    except pipeline.Cancelled:
        log("cancelled: nothing was written")
        if args.progress_json:
            print(json.dumps({"event": "cancelled"}), flush=True)
        return 130
    except (pipeline.PolishError, config_mod.ConfigError) as e:
        log(f"error: {e}")
        if args.quiet:                                   # quiet hushes progress, never the reason a run failed
            print(f"error: {e}", file=sys.stderr)
        if args.progress_json:
            print(json.dumps({"event": "error", "message": str(e)}), flush=True)
        return 1
    except Exception as e:
        from .audio import BackendUnavailable
        if isinstance(e, BackendUnavailable):
            log(f"error: {e}")
            if args.quiet:
                print(f"error: {e}", file=sys.stderr)
            if args.progress_json:
                print(json.dumps({"event": "error", "message": str(e)}), flush=True)
            return 1
        raise
    finally:
        log_file.close()
        for sig, handler in before.items():
            if handler is not None:
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass
    if args.progress_json:
        print(json.dumps(done), flush=True)
    elif not args.quiet:
        print(json.dumps(done, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
