"""pack.py — blind base-against-polished pairs for play testing (design: Evaluation / Play testing;
CLI `blind-pack`).

One pair is one song at one difficulty, written as two song folders that differ only in their
steps: `NN Tier - Title [A]` and `NN Tier - Title [B]`. Which of the two is the polished chart is
drawn from a seeded shuffle and kept in the key file beside the pack, never in the pack. Both
folders go through the same writer (one chart, tags that could give a side away blanked), so the
files tell the player nothing. A sheet beside the pack takes the votes; it has the columns the
earlier blind packs used.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
from pathlib import Path

from . import config as config_mod, pipeline, simio

SHEET_COLS = ("pack_id", "player_id", "n", "title", "tier", "more_fun", "follows_music", "note",
              "worst_bar_a", "worst_bar_b")
BLANK = ("SUBTITLE", "ARTIST", "TITLETRANSLIT", "SUBTITLETRANSLIT", "ARTISTTRANSLIT", "GENRE", "ORIGIN", "CREDIT",
         "BANNER", "BACKGROUND", "PREVIEWVID", "JACKET", "CDIMAGE", "DISCIMAGE", "LYRICSPATH", "CDTITLE")


def one_chart(data: bytes, slot: str, title: str, music: str) -> tuple:
    """(the simfile with only its dance-single `slot` chart and neutral tags, its step count)."""
    import simfile
    sf = simfile.loads(data.decode("utf-8", "replace"), strict=False)
    keep = [c for c in sf.charts if (c.stepstype or "").strip().lower() == "dance-single"
            and (c.difficulty or "").strip().lower() == slot]
    if not keep:
        raise pipeline.PolishError(f"no dance-single {slot} chart")
    for c in list(sf.charts):
        if c is not keep[0]:
            sf.charts.remove(c)
    for tag in BLANK:
        if tag in sf:
            sf[tag] = ""
    sf["TITLE"], sf["MUSIC"] = title, music
    chart = keep[0]
    chart.description = ""
    for tag in ("CREDIT", "CHARTNAME", "CHARTSTYLE"):
        if tag in chart:
            chart[tag] = ""
    steps = sum(1 for ch in (chart.notes or "") if ch in "124")
    return str(sf).encode("utf-8"), steps


def _clone(src: Path, dst: Path) -> None:
    """Copy audio without using disk where the file system can share blocks (APFS), else plainly."""
    try:
        if subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True).returncode == 0:
            return
    except OSError:
        pass
    shutil.copyfile(src, dst)


def read_pairs(text: str) -> list:
    """Lines of `<song folder name or its start> <difficulty> [group]` -> [(key, slot, group)]."""
    out = []
    for line in text.splitlines():
        parts = line.split("#")[0].split()
        if len(parts) >= 2:
            out.append((parts[0], parts[1].lower(), parts[2] if len(parts) > 2 else ""))
    return out


def build(root, pairs: list, out_dir, pack_id: str, base: dict | None = None, titles: dict | None = None,
          seed: int = 1, cache_dir=None, base_name: str = "base", log=None) -> dict:
    say = log or (lambda line: None)
    kw = {k: v for k, v in (base or {}).items() if v not in (None, [], ())}
    cfg = config_mod.resolve(**kw)
    root, out_dir = Path(root), Path(out_dir)
    pack = out_dir / pack_id
    if pack.exists() and any(pack.iterdir()):
        raise pipeline.PolishError(f"{pack} already exists and is not empty: pick another --pack-id")
    pack.mkdir(parents=True, exist_ok=True)
    reports = out_dir / f"{pack_id}.reports"
    rng = random.Random(f"{pack_id}|{seed}")
    key, sheet = [], []
    read_back = 0
    for n, (name, slot, group) in enumerate(pairs, 1):
        hits = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(name))
        if len(hits) != 1:
            raise pipeline.PolishError(f"{name}: {len(hits)} song folders under {root} start with it")
        folder = hits[0]
        doc = simio.load(folder)
        audio = simio.find_audio(folder, doc.music)
        if audio is None:
            raise pipeline.PolishError(f"{folder.name}: no audio file")
        work = reports / f"{n:02d}"
        res = pipeline.polish(str(audio), str(doc.path), cfg, work, slot, cache_dir=cache_dir)
        chart = res["charts"][0]
        polished = Path(res["output"]).read_bytes()
        song_title = (titles or {}).get(folder.name) or doc.title or folder.name
        song_title = "".join("-" if ch in '/\\:*?"<>|' or ord(ch) < 32 else ch for ch in song_title).strip(" .") or folder.name
        title = f"{n:02d} {slot.capitalize()} - {song_title}"
        sides = ["polished", base_name]
        rng.shuffle(sides)
        notes = {}
        for letter, side in zip("AB", sides):
            dest = pack / f"{title} [{letter}]"
            dest.mkdir()
            music = "audio" + audio.suffix.lower()
            data, steps = one_chart(polished if side == "polished" else doc.path.read_bytes(), slot,
                                    f"{title} [{letter}]", music)
            (dest / ("chart" + doc.path.suffix.lower())).write_bytes(data)
            _clone(audio, dest / music)
            notes[letter] = steps
            want = simio.load(res["output"] if side == "polished" else doc.path).ref(slot).chart
            got = simio.load(dest).ref(slot).chart
            read_back += int(got.keys() == want.keys() and pipeline._timing_key(got) == pipeline._timing_key(want)
                             and simio.find_audio(dest, simio.load(dest).music) is not None)
        key.append({"song": folder.name, "tier": slot, "system_a": sides[0], "system_b": sides[1], "n": n,
                    "title": title, "meter": chart["meter"], "notes_a": notes["A"], "notes_b": notes["B"],
                    "group": group, "edits_accepted": chart["edits_accepted"], "status": chart["status"],
                    "profile": cfg["profile"], "config_digest": res["config_digest"]})
        sheet.append({"pack_id": pack_id, "player_id": "", "n": n, "title": title, "tier": slot})
        say(f"{title}: {chart['edits_accepted']} edits kept ({chart['status']})")
    (out_dir / f"{pack_id}.key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    with open(out_dir / f"{pack_id}.sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLS)
        w.writeheader()
        w.writerows(sheet)
    same = [k["title"] for k in key if k["status"] != "polished"]
    say(f"{pack}: {len(key)} pairs; key {pack_id}.key.json and sheet {pack_id}.sheet.csv beside it"
        + (f"; {len(same)} pair(s) are identical because the polisher changed nothing: {', '.join(same)}" if same else ""))
    say(f"{read_back} of {2 * len(key)} charts read back as written, with their timing and audio")
    return {"pack": str(pack), "key": str(out_dir / f"{pack_id}.key.json"),
            "sheet": str(out_dir / f"{pack_id}.sheet.csv"), "reports": str(reports), "pairs": len(key),
            "unchanged": same, "read_back": read_back, "charts": 2 * len(key)}
