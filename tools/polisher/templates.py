"""templates.py — Bible `generate` templates turned into panel pins (design: Step Bible as data;
Arrow selection: "unless the Bible template fixes them").

A template is one of

    {kind: sequence, variants: ["LDUR", "RUDL", "L+R D U"]}   panels in order; `+` joins panels
                                                               pressed together, spaces separate
                                                               tokens when jumps are involved
    {kind: rule, rule: repeat | alternate | sweep | ...}      a named figure, built here

`expand` returns, per variant, one panel tuple per row. A variant shorter than the run repeats.
"""
from __future__ import annotations

_COL = {"L": 0, "D": 1, "U": 2, "R": 3}


def parse_variant(text: str) -> list:
    """'LDUR' -> [(0,), (1,), (2,), (3,)];  'L+R D' -> [(0, 3), (1,)]."""
    text = text.strip()
    tokens = text.split() if (" " in text or "+" in text) else list(text)
    out = []
    for tok in tokens:
        cols = tuple(sorted(_COL[ch] for ch in tok.replace("+", "").upper() if ch in _COL))
        if cols:
            out.append(cols)
    return out


def _cycle(seq: list, n: int) -> list:
    return [seq[i % len(seq)] for i in range(n)] if seq else []


def expand(template: dict | None, n_rows: int, limit: int = 6) -> list:
    """Panel pins for a run of `n_rows` rows, one list per variant (at most `limit`). An empty
    list means the template leaves the panels to the selector."""
    if not template or n_rows <= 0:
        return []
    kind = template.get("kind")
    out = []
    if kind == "sequence":
        for v in template.get("variants") or []:
            seq = parse_variant(v)
            if seq:
                out.append(_cycle(seq, n_rows))
    elif kind == "rule":
        rule = template.get("rule")
        if rule == "repeat":
            out = [[(c,)] * n_rows for c in (1, 2, 0, 3)]
        elif rule == "alternate":
            out = [_cycle([(a,), (b,)], n_rows) for a, b in ((0, 3), (1, 2), (0, 1), (2, 3), (0, 2), (1, 3))]
        elif rule == "sweep":
            out = [_cycle([(0,), (1,), (2,), (3,)], n_rows), _cycle([(3,), (2,), (1,), (0,)], n_rows),
                   _cycle([(0,), (2,), (1,), (3,)], n_rows), _cycle([(3,), (1,), (2,), (0,)], n_rows)]
        elif rule == "aba":
            out = [_cycle([(a,), (b,), (a,)], n_rows) for a, b in ((0, 1), (3, 2), (0, 2), (3, 1))]
    return out[:limit]
