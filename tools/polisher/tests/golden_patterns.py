"""Golden snippets for the pattern detectors: for every Step Bible ID, charts that contain the
pattern and near-misses that do not, with the number of instances each footing model should see.

A `Case` is data. `expect` is one number when the pattern does not depend on the footing (the case
then runs under all three models) or {footing model: number} when it does. The same arrows are a
crossover under `alternating` and one foot taking two panels under `facing_forward`; that is the
point of giving both.

Notation (polisher.model.Chart.from_rows): ticks are 48 to the beat on a 120 BPM grid, panels are
L D U R, 'LR' is a jump, 'ML' a mine on Left, [("D", "hold", 96)] a two-beat hold on Down.
"""
from __future__ import annotations

from dataclasses import dataclass, field

Q, E, S, T = 48, 24, 12, 8                 # quarter, 8th, 16th and 24th in ticks
BAR = 192
ALT, FF, HANDS = "alternating", "facing_forward", "hands"
MODELS = (ALT, FF, HANDS)
ALWAYS_EMPTY = {"attack"}                  # not visible in note data: no chart can contain one


@dataclass(frozen=True)
class Case:
    id: str                                # Bible ID
    kind: str                              # 'positive' or 'near_miss'
    name: str
    rows: tuple
    expect: object                         # int, or {footing model: int}
    slot: str = "hard"
    songmap: dict | None = None
    timing: dict | None = None
    footing: dict | None = None            # laid over the footing block (brackets, costs)
    profile: str | None = None             # default: sm_casual on pad, keyboard for hands
    patch: dict | None = None              # {bible id: {detect key: value}} laid over the Bible
    info: dict = field(default_factory=dict)   # {footing model or '*': {info key: value}} of the first instance

    def expected(self) -> dict:
        return dict(self.expect) if isinstance(self.expect, dict) else {m: self.expect for m in MODELS}


def seq(text: str, step: int = E, start: int = 0) -> tuple:
    """'L D LR . U' -> rows one `step` apart; '.' leaves the line empty."""
    return tuple((start + i * step, tok) for i, tok in enumerate(text.split()) if tok != ".")


def hold(letter: str, ticks: int, kind: str = "hold") -> list:
    return [(letter, kind, ticks)]


def run_of(n: int, step: int, pattern: str = "LDUR", start: int = 0) -> tuple:
    return tuple((start + i * step, pattern[i % len(pattern)]) for i in range(n))


# ---- hand-made song maps (audio/songmap.py is the contract) ------------------------------------
def time_of(tick: int) -> float:
    return tick / Q * 0.5                  # 120 BPM, no offset


def smap(**fields) -> dict:
    out = {"meta": {"failures": []}, "energy": {"per_beat": [], "raw": [], "confidence": 0.9, "backend": "test"},
           "sections": [], "onsets": [], "drums": [], "sustains": [], "silences": [], "fills": [], "builds": [],
           "accents": [], "motifs": [], "phrases": [], "notes": [], "feel": []}
    out.update(fields)
    return out


def onsets(ticks, band: str = "mid", strength: float = 0.8) -> list:
    return [{"tick": t, "time_s": time_of(t), "band": band, "strength": strength, "snap_error_s": 0.0,
             "confidence": 0.9, "backend": "test"} for t in ticks]


def section(i: int, start: int, end: int, repeats=None, energy: float = 0.5) -> dict:
    return {"id": f"S{i}", "start_tick": start, "end_tick": end, "start_s": time_of(start), "end_s": time_of(end),
            "label": "A", "repeats": repeats, "energy": energy, "energy_rank": energy, "confidence": 0.9,
            "backend": "test"}


def span(start: int, end: int, **more) -> dict:
    return dict({"start_tick": start, "end_tick": end, "start_s": time_of(start), "end_s": time_of(end),
                 "confidence": 0.9, "backend": "test"}, **more)


def accent(tick: int, kind: str = "crash") -> dict:
    return {"tick": tick, "time_s": time_of(tick), "kind": kind, "strength": 0.9, "confidence": 0.9, "backend": "test"}


def melody(ticks, pitches) -> list:
    return [span(t, t + E, pitch=float(p), layer="lead") for t, p in zip(ticks, pitches)]


CASES: list = []


def pos(id, name, rows, expect, **kw):
    CASES.append(Case(id, "positive", name, tuple(rows), expect, **kw))


def near(id, name, rows, expect=0, **kw):
    CASES.append(Case(id, "near_miss", name, tuple(rows), expect, **kw))


# ================================================================================================
# building blocks
# ================================================================================================
pos("step", "one arrow", seq("L"), 1)
near("step", "a jump is not a step", seq("LR"))
near("step", "a hold head is not a tap", [(0, hold("L", 96))])

pos("triple", "A-B-A on 8ths", seq("L D L"), 1)
near("triple", "four alternating notes are a mini-drill", seq("L D L D"))
near("triple", "three different panels", seq("L D U"))

pos("staircase", "L D U R", seq("L D U R"), 1)
pos("staircase", "the other way down", seq("R U D L"), 1)
near("staircase", "fourth arrow goes back", seq("L D U L"))
near("staircase", "uneven timing", [(0, "L"), (24, "D"), (48, "U"), (96, "R")])

pos("half_staircase", "L D R", seq("L D R"), 1,
    info={ALT: {"feet": "LRL", "crossover": True}, FF: {"feet": "LLR", "crossover": False}})
near("half_staircase", "back to the first panel", seq("L D L"))

pos("drill", "five alternating 16ths", seq("L R L R L", S), 1)
near("drill", "four notes are a mini-drill", seq("L R L R", S))
near("drill", "quarter notes are too slow to count", seq("L R L R L", Q))

pos("jack", "same panel twice on 8ths", seq("L L"), 1)
near("jack", "a mine between them makes it a footswitch on pad, still a jack for a finger",
     [(0, "L"), (24, "D"), (36, "MD"), (48, "D"), (72, "R")], {ALT: 0, FF: 0, HANDS: 1})
near("jack", "half notes are too slow to count", [(0, "L"), (96, "L")])

pos("gallop", "two 16th pairs with air around them", [(0, "L"), (12, "D"), (48, "L"), (60, "D")], 2)
pos("gallop", "a 16th pickup into the beat", [(0, "L"), (36, "D"), (48, "U")], 1)
near("gallop", "three 16ths in a row", seq("L D L", S))
near("gallop", "the same panel twice", [(0, "L"), (12, "L")])

pos("candle", "Up to Down with the same foot", seq("U L D", Q), {ALT: 1, FF: 0, HANDS: 0})
near("candle", "Up to Right is not a candle", seq("U L R", Q), {ALT: 0, FF: 0, HANDS: 0})

pos("stream", "one measure of 16ths", run_of(16, S), 1)
pos("stream", "one measure of 8ths", run_of(8, E), 1)
near("stream", "one note short of a measure", run_of(15, S))
near("stream", "a jack in the middle splits it", seq("L D U R L D U R R D U L L D U R", S))

pos("burst", "four 24ths", run_of(4, T), 1)
near("burst", "three 24ths", run_of(3, T))
near("burst", "five beats of 24ths is not a burst", run_of(31, T))

# ================================================================================================
# flow and foot control
# ================================================================================================
pos("crossover", "L D R with alternating feet", seq("L D R"), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"resolved": True, "foot": "L"}})
pos("crossover", "a crossover that ends facing away is unresolved", seq("L R D L R"), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"resolved": False}})
near("crossover", "a staircase never crosses", seq("L D U R"), {ALT: 0, FF: 0, HANDS: 0})

pos("crossover_sweep", "L D R D L around the Down foot", seq("L D R D L"), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"anchor": "D"}})
near("crossover_sweep", "there but not back", seq("L D R"), {ALT: 0, FF: 0, HANDS: 0})
near("crossover_sweep", "the anchor foot moves: a spin, not a sweep", seq("L D R U L"), {ALT: 0, FF: 0, HANDS: 0})

pos("spin", "L D R U L turns all the way round", seq("L D R U L"), {ALT: 1, FF: 0, HANDS: 0})
near("spin", "a sweep turns back before the half turn", seq("L D R D L"), {ALT: 0, FF: 0, HANDS: 0})

DOUBLESTEP = ((0, "L"), (24, "R"), (36, "MR"), (48, "U"), (72, "L"))
pos("doublestep", "a mine lifts the right foot, which steps again", DOUBLESTEP, {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"marked": True, "foot": "R"}})
pos("doublestep", "facing-forward repeats count when the data says so", seq("L D R"), {FF: 1},
    patch={"doublestep": {"include_tolerated": True}}, info={FF: {"tolerated": True}})
NO_CROSSING = {"costs": {"crossover": 1000.0}}            # a player who will not cross over
pos("doublestep", "unmarked: the same foot twice when crossing is priced out", seq("L D R"), {ALT: 1},
    footing=NO_CROSSING, info={ALT: {"marked": False, "foot": "L", "panels": "LD"}})
near("doublestep", "without the mine the feet alternate", [(0, "L"), (24, "R"), (48, "U"), (72, "L")],
     {ALT: 0, FF: 0, HANDS: 0})

FOOTSWITCH = ((0, "L"), (24, "D"), (36, "MD"), (48, "D"), (72, "R"))
pos("footswitch", "a mine on Down swaps the feet", FOOTSWITCH, {ALT: 1, FF: 1, HANDS: 0},
    info={ALT: {"marked": True}, FF: {"marked": True}})
pos("footswitch", "an unmarked switch keeps the feet alternating", seq("L D D R"), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"marked": False}})
near("footswitch", "a staircase has none", seq("L D U R"), {ALT: 0, FF: 0, HANDS: 0})

SIDESWITCH = ((0, "D"), (24, "R"), (36, "MR"), (48, "R"), (72, "D"))
pos("sideswitch", "a mine on Right swaps the feet", SIDESWITCH, {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"marked": True}})
near("sideswitch", "a staircase has none", seq("L D U R"), {ALT: 0, FF: 0, HANDS: 0})

KICKSWITCH = ((0, "D"), (24, "R"), (36, "MR"), (48, "D"), (72, "L"))
pos("kickswitch", "the lifted foot lands where the other one stands", KICKSWITCH, {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"marked": True}})
near("kickswitch", "without the mine it is a crossover", seq("D R D L"), {ALT: 0, FF: 0, HANDS: 0})
near("kickswitch", "a doublestep onto a free panel", DOUBLESTEP, {ALT: 0, FF: 0, HANDS: 0})

BRACKET = ((0, hold("R", 96)), (48, "LU"))
pos("bracket", "a corner jump under a hold, brackets on", BRACKET, {ALT: 1, FF: 1},
    footing={"brackets": True}, info={"*": {"foot": "L"}})
near("bracket", "the same chart with brackets off", BRACKET, {ALT: 0, FF: 0, HANDS: 0})
near("bracket", "Down+Up cannot be bracketed", ((0, hold("R", 96)), (48, "DU")), {ALT: 0, FF: 0},
     footing={"brackets": True})

SWAY = seq("L D L D L R L U L U")
REVERSAL = seq("L D L U D R")
pos("sway", "turned right, square, then turned left", SWAY, {ALT: 1, FF: 1, HANDS: 0},
    info={"*": {"from_side": "right", "to_side": "left"}})
near("sway", "a flip within one step is a reversal", REVERSAL, {ALT: 0, FF: 0, HANDS: 0})
near("sway", "turned one way throughout", seq("L D L D L D"), {ALT: 0, FF: 0, HANDS: 0})

pos("reversal", "turned right, then left on the next step", REVERSAL, {ALT: 1, FF: 1, HANDS: 0})
near("reversal", "a turn through square-on is a sway", SWAY, {ALT: 0, FF: 0, HANDS: 0})
near("reversal", "a spin goes on round instead of flipping back", seq("L D R U L"), {ALT: 0, FF: 0, HANDS: 0})

MIRRORED = seq("L D R D L") + seq("R D L D R", start=BAR)
pos("mirrored_flow", "a measure and its mirror image", MIRRORED, {ALT: 1, FF: 1, HANDS: 0})
pos("mirrored_flow", "call and response phrases from the song map", MIRRORED, {ALT: 1, FF: 1, HANDS: 0},
    songmap=smap(phrases=[span(0, BAR, id="P0", layer="lead", answers=None),
                          span(BAR, 2 * BAR, id="P1", layer="lead", answers="P0")]))
near("mirrored_flow", "the same measure twice is a repeat, not a mirror",
     seq("L D R D L") + seq("L D R D L", start=BAR), {ALT: 0, FF: 0, HANDS: 0})

# ================================================================================================
# jumps and chords
# ================================================================================================
pos("jump", "two panels at once", seq("LR"), 1)
near("jump", "one arrow", seq("L"))
near("jump", "three panels are a hand", seq("LDU"))

pos("jump_neutral", "Left+Right", seq("LR"), 1)
near("jump_neutral", "a corner jump", seq("LD"))
near("jump_neutral", "Up+Down", seq("DU"))

pos("pendulum", "neutral, left, neutral, right", seq("LR L LR R", Q), 1)
near("pendulum", "the middle jump is not neutral", seq("LR L DU R", Q))
near("pendulum", "the same side twice", seq("LR L LR L", Q))

pos("jump_cross", "L+R, U+D, L+R", seq("LR DU LR", Q), 1)
near("jump_cross", "a corner jump in the middle", seq("LR LD LR", Q))

pos("jump_diagonal", "one corner then the opposite corner", seq("LD UR", Q), 1)
near("jump_diagonal", "two corners that share a panel", seq("LD DR", Q))

pos("hand", "three panels at once", seq("LDU"), 1)
near("hand", "a jump", seq("LD"))
near("hand", "a jump while a third panel is held", ((0, hold("L", 96)), (48, "DU")))

pos("quad", "all four panels", seq("LDUR"), 1)
near("quad", "three panels", seq("LDU"))

JUMPSTREAM = seq("LD U R D LR D U L D R U L D U R D", S)
HANDSTREAM = seq("LDU R D U LR D U L D R U L D U R D", S)
pos("jumpstream", "a measure of 16ths with two jumps", JUMPSTREAM, {HANDS: 1}, info={HANDS: {"chords": 2}})
near("jumpstream", "a stream with no jumps", run_of(16, S), {HANDS: 0})
near("jumpstream", "a hand in it makes it a handstream", HANDSTREAM, {HANDS: 0})

pos("handstream", "a measure of 16ths with a hand", HANDSTREAM, {HANDS: 1})
near("handstream", "jumps only", JUMPSTREAM, {HANDS: 0})

pos("chordjack", "the same chord three times", seq("LD LD LD"), {HANDS: 1})
near("chordjack", "chords that share no panel", seq("LD UR LD"), {HANDS: 0})
near("chordjack", "only two chords", seq("LD LD"), {HANDS: 0})

# ================================================================================================
# holds, rolls, mines and the other note types
# ================================================================================================
pos("hold", "a two-beat hold", [(0, hold("L", 96))], 1)
near("hold", "a hold too short to hold", [(0, hold("L", 12))])
near("hold", "a roll", [(0, hold("L", 96, "roll"))])

pos("hold_fake", "a hold a 16th long", [(0, hold("L", 12))], 1)
near("hold_fake", "a real hold", [(0, hold("L", 96))])

pos("rail", "a hold two measures long", [(0, hold("L", 384))], 1)
near("rail", "a one-measure hold", [(0, hold("L", 192))])

pos("rail_tricky", "the free foot has to cross to tap under the rail",
    ((0, "R"), (48, hold("D", 480)), (96, "L"), (192, "L")), {ALT: 1, FF: 0, HANDS: 0})
near("rail_tricky", "taps on the free foot's own side",
     ((0, "L"), (48, hold("D", 480)), (96, "L"), (192, "L")), {ALT: 0, FF: 0, HANDS: 0})

pos("roll", "a roll", [(0, hold("L", 96, "roll"))], 1)
near("roll", "a hold", [(0, hold("L", 96))])

pos("mine", "a mine between two steps", [(0, "L"), (24, "MD"), (48, "R")], 1)
pos("mine", "a mine that signals a footswitch", FOOTSWITCH, {ALT: 1, FF: 1}, info={"*": {"signal": True}})
near("mine", "no mines", seq("L D U R"))

pos("lift", "a lift note", [(0, [("L", "lift", 0)])], 1)
near("lift", "a tap", seq("L"))

pos("fake", "a fake note", [(0, "L"), (24, [("D", "fake", 0)]), (48, "R")], 1)
near("fake", "no fakes", seq("L D R", Q))

# ================================================================================================
# rhythm and timing
# ================================================================================================
QUARTERS = seq("L D U R", Q)
pos("simplify", "quarter notes over a song that plays 8ths", QUARTERS, 1,
    songmap=smap(onsets=onsets(range(0, BAR, E))), info={"*": {"song_snap": 8, "snap": 4}})
near("simplify", "the chart plays every sound", QUARTERS, songmap=smap(onsets=onsets(range(0, BAR, Q))))
near("simplify", "no song map", QUARTERS)

SYNCOPATED = ((0, "L"), (24, "D"), (96, "U"))
pos("syncopation", "an off-beat step with the next beat left empty", SYNCOPATED, 1,
    songmap=smap(onsets=onsets([0, 24, 96])))
pos("syncopation", "the same from the chart alone", SYNCOPATED, 1)
near("syncopation", "the next beat is stepped", seq("L D U"))
near("syncopation", "no sound under the off-beat step", SYNCOPATED, songmap=smap(onsets=onsets([0, 96])))

pos("swing", "swung 8ths", [(0, "L"), (32, "D"), (48, "U"), (80, "R")], 1, info={"*": {"snap": 12}})
near("swing", "straight 8ths", seq("L D U R"))

pos("gimmick", "a stop", QUARTERS, 1, timing={"bpms": [[0, 120.0]], "stops": [[2, 0.5]]},
    info={"*": {"kind": "stop"}})
pos("gimmick", "a tempo change", QUARTERS, 1, timing={"bpms": [[0, 120.0], [2, 150.0]], "stops": []},
    info={"*": {"kind": "bpm"}})
near("gimmick", "one tempo, no stops", QUARTERS, timing={"bpms": [[0, 120.0]], "stops": []})

# ================================================================================================
# structure and form
# ================================================================================================
TWO_SECTIONS = [section(0, 0, 4 * BAR), section(1, 4 * BAR, 8 * BAR, repeats="S0")]
SAME_RHYTHM = seq("L D U R", Q) + seq("R U D L", Q, start=4 * BAR)
EXACT_COPY = seq("L D U R", Q) + seq("L D U R", Q, start=4 * BAR)
OTHER_RHYTHM = seq("L D U R", Q) + seq("R U D L", Q, start=4 * BAR + E)

pos("consistency", "a repeated section keeps its rhythm", SAME_RHYTHM, 1, songmap=smap(sections=TWO_SECTIONS),
    info={"*": {"section": "S1", "repeats": "S0"}})
near("consistency", "the repeat is charted on the off-beats", OTHER_RHYTHM, songmap=smap(sections=TWO_SECTIONS))
near("consistency", "no song map", SAME_RHYTHM)

pos("variation", "a repeated section with different arrows", SAME_RHYTHM, 1, songmap=smap(sections=TWO_SECTIONS))
near("variation", "a note-for-note copy", EXACT_COPY, songmap=smap(sections=TWO_SECTIONS))

pos("rest", "four empty beats", [(0, "L"), (192, "R")], 1, info={"*": {"beats": 4.0, "musical": None}})
pos("rest", "a rest on a silence", [(0, "L"), (192, "R")], 1, songmap=smap(silences=[span(24, 180, kind="silence")]),
    info={"*": {"musical": True}})
near("rest", "three empty beats", [(0, "L"), (144, "R")])
near("rest", "a hold fills the gap", [(0, hold("L", 96)), (192, "R")])

SPARSE_BLOCK = tuple((m * BAR, "LDUR"[m % 4]) for m in range(4))
WAVE = SPARSE_BLOCK + run_of(32, E, start=4 * BAR) + tuple((8 * BAR + t, p) for t, p in SPARSE_BLOCK)
pos("waves", "a dense block between two sparse ones", WAVE, 1, info={"*": {"shape": "peak"}})
near("waves", "the same density throughout", run_of(96, E))

SIX = seq("L D U R L D", Q)
pos("layer", "every note follows the low band", SIX, 1, songmap=smap(onsets=onsets(range(0, 6 * Q, Q), "low")),
    info={"*": {"band": "low", "share": 1.0}})
near("layer", "the notes are spread over three bands", SIX,
     songmap=smap(onsets=onsets([0, 48], "low") + onsets([96, 144], "mid") + onsets([192, 240], "high")))
near("layer", "no song map", SIX)

pos("accent", "a jump on a crash", [(0, "L"), (48, "D"), (96, "LR"), (144, "U")], 1,
    songmap=smap(accents=[accent(96)]), info={"*": {"accent": "crash"}})
near("accent", "the jump is a beat early", [(0, "L"), (48, "LR"), (96, "D"), (144, "U")],
     songmap=smap(accents=[accent(96)]))

pos("pitch", "panels move right as the melody rises", seq("L D U R"), 1,
    songmap=smap(notes=melody([0, 24, 48, 72], [60, 62, 64, 65])), info={"*": {"direction": "up"}})
near("pitch", "panels move left as the melody rises", seq("R U D L"),
     songmap=smap(notes=melody([0, 24, 48, 72], [60, 62, 64, 65])))
near("pitch", "no song map", seq("L D U R"))

# ================================================================================================
# anti-patterns
# ================================================================================================
RAIL_FORCED = ((0, "R"), (48, hold("D", 480)), (96, "L"), (144, "R"), (192, "L"))
pos("anti_doublestep", "a crossover that ends facing away", seq("L R D L R"), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"reason": "unresolved_crossover"}})
pos("anti_doublestep", "a foot forced off its side under a hold", RAIL_FORCED, {FF: 1},
    info={FF: {"reason": "side_leave"}})
pos("anti_doublestep", "an unmarked doublestep", seq("L D R"), {ALT: 1}, footing=NO_CROSSING,
    info={ALT: {"reason": "doublestep"}})
near("anti_doublestep", "a crossover that comes back", seq("L D R D L"), {ALT: 0, FF: 0, HANDS: 0})
near("anti_doublestep", "a doublestep a mine signals is intended", DOUBLESTEP, {ALT: 0, FF: 0, HANDS: 0})

pos("anti_ambiguity", "a footswitch nothing signals", seq("L D D R"), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"reasons": ["unmarked_footswitch"]}})
pos("anti_ambiguity", "after a jump either foot could take Down", seq("LD D R", Q), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"reasons": ["ambiguous_footing"]}})
near("anti_ambiguity", "a mine says which foot", FOOTSWITCH, {ALT: 0, FF: 0, HANDS: 0})

HEARD = smap(onsets=onsets([0, 48, 96]))
pos("anti_overstep", "a note with no sound under it", seq("L D U R", Q), 1, songmap=HEARD)
near("anti_overstep", "every note has a sound", seq("L D U", Q), songmap=HEARD)
near("anti_overstep", "no song map", seq("L D U R", Q))

pos("anti_no_rest", "66 beats without a breather", run_of(67, Q), 1)
near("anti_no_rest", "a four-beat rest in the middle", run_of(30, Q) + run_of(33, Q, start=34 * Q))
near("anti_no_rest", "too short to need one", run_of(16, Q))

HOP_ROWS = run_of(16, Q)
pos("anti_layer_hop", "the band the notes follow changes every bar", HOP_ROWS, 1,
    songmap=smap(onsets=[o for b in range(4) for o in onsets(range(b * BAR, (b + 1) * BAR, Q), "low" if b % 2 == 0 else "high")]))
near("anti_layer_hop", "one band throughout", HOP_ROWS, songmap=smap(onsets=onsets(range(0, 4 * BAR, Q), "low")))

pos("anti_excess", "every row is a jump", tuple((i * Q, "LR") for i in range(30)), {ALT: 1, FF: 1, HANDS: 0},
    info={ALT: {"pattern": "jump", "scope": "per_100_notes"}})
pos("anti_excess", "two bursts in one section", run_of(4, T) + run_of(4, T, start=BAR), {ALT: 1, FF: 1},
    songmap=smap(sections=[section(0, 0, 4 * BAR)]), info={ALT: {"pattern": "burst", "scope": "per_section"}})
near("anti_excess", "four jumps among sixty notes",
     tuple((i * Q, "LR" if i % 14 == 0 else "LDUR"[i % 4]) for i in range(56)), {ALT: 0, FF: 0, HANDS: 0})

STOP = {"bpms": [[0, 120.0]], "stops": [[4, 0.5]]}
pos("anti_gimmick", "a stop with nothing in the music near it", run_of(8, Q), 1, timing=STOP, songmap=smap())
near("anti_gimmick", "a stop on a silence", run_of(8, Q), timing=STOP, songmap=smap(silences=[span(180, 200, kind="silence")]))
near("anti_gimmick", "no song map", run_of(8, Q), timing=STOP)

SPIKE = (run_of(2, 96) + run_of(2, 96, start=BAR) + run_of(16, S, start=2 * BAR)
         + run_of(2, 96, start=3 * BAR) + run_of(2, 96, start=4 * BAR))
pos("anti_spike", "a measure of 16ths among half notes", SPIKE, 1)
near("anti_spike", "the music rises for it", SPIKE,
     songmap=smap(energy={"per_beat": [0.2] * 8 + [0.9] * 4 + [0.2] * 8, "raw": [], "confidence": 0.9, "backend": "test"}))
near("anti_spike", "even density", run_of(40, E))

pos("anti_long_jack", "five on one panel at Hard", seq("L L L L L"), {ALT: 1, FF: 1, HANDS: 0},
    info={ALT: {"limit": 3}})
near("anti_long_jack", "three on one panel at Hard", seq("L L L"), {ALT: 0, FF: 0, HANDS: 0})

FIGURE = seq("L D U R", Q)
THRICE = FIGURE + seq("L D U R", Q, start=4 * BAR) + seq("L D U R", Q, start=8 * BAR)
MOTIF = smap(motifs=[{"id": "M0", "bars": 1, "occurrences": [0, 4 * BAR, 8 * BAR], "signature": [[1, 0, 0, 0] * 4],
                      "layer": "mid", "strength": 0.8, "confidence": 0.9, "backend": "test"}])
pos("anti_same_thrice", "a motif charted the same way three times", THRICE, 1, songmap=MOTIF)
near("anti_same_thrice", "the third time is different",
     FIGURE + seq("L D U R", Q, start=4 * BAR) + seq("R U D L", Q, start=8 * BAR), songmap=MOTIF)
near("anti_same_thrice", "no song map", THRICE)

pos("anti_candle_stream", "Up and Down traded by one foot in 16ths", seq("U L D L U L D L", S), {ALT: 1, FF: 0, HANDS: 0},
    info={ALT: {"candles": 3}})
near("anti_candle_stream", "a 16th stream with no candles", run_of(8, S), {ALT: 0, FF: 0, HANDS: 0})
near("anti_candle_stream", "the same arrows on quarter notes", seq("U L D L U L D L", Q), {ALT: 0, FF: 0, HANDS: 0})

pos("anti_jump_neighbours", "a step a 16th before a jump", [(0, "D"), (12, "LR")], 1)
near("anti_jump_neighbours", "a step a beat before a jump", [(0, "D"), (48, "LR")])

pos("anti_fake_difficulty", "an off-beat note with no sound under it", seq("L D U"), 1, songmap=smap(onsets=onsets([0, 48])))
near("anti_fake_difficulty", "the off-beat note has a sound", seq("L D U"), songmap=smap(onsets=onsets([0, 24, 48])))
near("anti_fake_difficulty", "the unsupported note is on the beat", seq("L D U", Q), songmap=smap(onsets=onsets([0, 96])))

pos("anti_dump", "a measure of 24ths over four sounds", run_of(24, T), 1, songmap=smap(onsets=onsets(range(0, BAR, Q))))
near("anti_dump", "every note has a sound", run_of(24, T), songmap=smap(onsets=onsets(range(0, BAR, T))))
near("anti_dump", "too few notes to be a dump", run_of(8, E), songmap=smap(onsets=onsets(range(0, BAR, Q))))
