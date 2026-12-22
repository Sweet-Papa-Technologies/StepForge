"""Small builders the spine tests share: hand-written charts, hand-made song maps and cues."""
from __future__ import annotations

from polisher import config, passes
from polisher.cues import CUE_PASS
from polisher.engine import Run
from polisher.model import TPB, TPM, Chart, default_grid
from stub_bible import StubBible

Q, E, S = TPB, TPB // 2, TPB // 4          # quarter, 8th and 16th in ticks


def chart_of(rows, slot="hard", meter=8, bpm=120.0) -> Chart:
    return Chart.from_rows(rows, grid=default_grid(bpm), slot=slot, meter=meter)


def walk(n_beats: int, start: int = 0, step: int = Q, pattern="LDUR") -> list:
    """A plain stepping run: one panel per `step`, cycling through `pattern`."""
    return [(start + i * step, pattern[i % len(pattern)]) for i in range(n_beats * Q // step)]


def empty_map(chart: Chart, **fields) -> dict:
    m = {"meta": {"failures": []}, "energy": {"per_beat": []}, "sections": [], "onsets": [], "drums": [],
         "sustains": [], "silences": [], "fills": [], "builds": [], "accents": [], "motifs": [], "phrases": [],
         "notes": [], "feel": []}
    m.update(fields)
    return m


def sections(n_bars: int, bars_each: int = 8, energies=None, repeats=None) -> list:
    out = []
    for i, b in enumerate(range(0, n_bars, bars_each)):
        e = (energies or [0.5])[i % len(energies or [0.5])]
        out.append({"id": f"S{i}", "start_tick": b * TPM, "end_tick": min(n_bars, b + bars_each) * TPM,
                    "label": "", "repeats": (repeats or {}).get(f"S{i}"), "energy": e, "energy_rank": e,
                    "confidence": 0.9, "backend": "dsp"})
    return out


def onsets_on(chart: Chart, ticks, strength=0.8, band="mid") -> list:
    return [{"tick": t, "time_s": float(chart.grid.time(t)), "band": band, "strength": strength,
             "snap_error_s": 0.0, "confidence": 0.9, "backend": "dsp"} for t in ticks]


def make_run(chart: Chart, songmap: dict | None = None, profile=None, bible=None, sets=(), preset=None, **cfg_over) -> Run:
    cfg = config.resolve(profile=profile, sets=list(sets), preset=preset, config=cfg_over or None)
    return Run(chart, songmap if songmap is not None else empty_map(chart), cfg, bible or StubBible(),
               passes.build(), song_hash="test")


def make_cue(run: Run, ctype: str, start: int, end: int | None = None, strength=0.9, confidence=0.9, **data) -> dict:
    """A hand-made cue, registered with the run so coverage counts it."""
    table = run.bible.trigger_table(run.profile)
    cue = {"id": f"T{len(run.cues):03d}", "type": ctype, "start_tick": start, "end_tick": start + 1 if end is None else end,
           "strength": strength, "raw": strength, "confidence": confidence, "detector": "test", "backend": "dsp",
           "layer": None, "section": run.song.section(start)["id"], "candidates": list(table.get(ctype, [])),
           "pass": CUE_PASS[ctype], "status": "unmet", "reason": None, "rejects": {}, "data": data}
    run.cues.append(cue)
    run.rescore()
    return cue


def cols_at(chart: Chart, tick: int) -> str:
    return "".join("LDUR"[n.column] for n in chart.notes_in(tick, tick + 1) if n.type != "mine")


def rich_map(chart: Chart, seed: int = 3) -> dict:
    """A made-up song with something of everything, the same on every run: sections that repeat,
    off-beat sounds, sustains, accents, a silence and a motif."""
    import random
    rng = random.Random(seed)
    g = chart.grid
    m = empty_map(chart)
    nb = max(1, chart.n_ticks // TPM)
    labels = ["intro", "verse", "chorus", "verse", "chorus", "bridge", "chorus", "outro"]
    energy = [0.2, 0.5, 0.9, 0.5, 0.9, 0.3, 1.0, 0.2]
    first: dict = {}
    for i, b in enumerate(range(0, nb, 8)):
        lab, e = labels[i % len(labels)], energy[i % len(energy)]
        m["sections"].append({"id": f"S{i}", "start_tick": b * TPM, "end_tick": min(nb, b + 8) * TPM, "label": lab,
                              "repeats": first.get(lab), "energy": e, "energy_rank": e, "confidence": 0.8,
                              "backend": "dsp"})
        first.setdefault(lab, f"S{i}")
    for beat in range(chart.n_ticks // TPB):
        sec = m["sections"][min(len(m["sections"]) - 1, beat * TPB // (8 * TPM))]
        m["energy"]["per_beat"].append(sec["energy"])
        for off, p in ((0, 0.9), (24, 0.5), (12, 0.1), (36, 0.1)):
            if rng.random() < p * (0.5 + sec["energy"] / 2):
                t = beat * TPB + off
                m["onsets"].append({"tick": t, "time_s": float(g.time(t)), "band": rng.choice(["low", "mid", "high"]),
                                    "strength": round(rng.uniform(0.3, 1.0), 3), "snap_error_s": 0.0,
                                    "confidence": 0.8, "backend": "dsp"})
    for _ in range(max(2, nb // 5)):
        t = rng.randrange(2, max(3, nb - 2)) * TPM
        m["sustains"].append({"start_tick": t, "end_tick": t + rng.choice([4, 6, 8]) * TPB, "layer": "mid",
                              "pitch": None, "strength": rng.uniform(0.4, 1.0), "confidence": 0.7, "backend": "dsp"})
        t = rng.randrange(2, max(3, nb - 2)) * TPM + rng.choice([0, 96])
        m["accents"].append({"tick": t, "kind": rng.choice(["crash", "hit"]), "strength": rng.uniform(0.4, 1.0),
                             "confidence": 0.8, "backend": "dsp"})
    if nb > 20:
        t = rng.randrange(8, nb - 8) * TPM + 96
        m["silences"].append({"start_tick": t, "end_tick": t + 96, "kind": "silence", "confidence": 0.9, "backend": "dsp"})
        m["motifs"].append({"id": "M0", "bars": 2, "occurrences": [b * TPM for b in range(10, nb - 4, 16)],
                            "signature": "x", "layer": "mid", "strength": 0.8, "confidence": 0.7, "backend": "dsp"})
    return m


def plain_chart(n_bars: int = 48, slot: str = "hard", meter: int = 8, seed: int = 5) -> Chart:
    """A metronomic chart of the kind the generator writes: quarter notes, a few 8ths, no events."""
    import random
    rng = random.Random(seed)
    rows, last = [], "L"
    for beat in range(n_bars * 4):
        col = rng.choice([c for c in "LDUR" if c != last])
        rows.append((beat * Q, col))
        last = col
        if slot in ("hard", "challenge") and rng.random() < 0.25:
            col = rng.choice([c for c in "LDUR" if c != last])
            rows.append((beat * Q + E, col))
            last = col
    return chart_of(rows, slot=slot, meter=meter)


def sig(chart: Chart) -> list:
    """What the chart holds, without note IDs."""
    return sorted((n.tick, n.column, n.type, n.length_ticks) for n in chart.notes)
