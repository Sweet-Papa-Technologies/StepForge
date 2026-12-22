# StepForge Polisher: requirements and design

Dec 16, 2026 @Forrester Terry

## Summary and goals

The polisher is a deterministic second stage that takes a finished StepForge chart plus the song audio and returns a more musical, less bland chart. The base generator stays exactly as it is today, and nothing is trained.

The polisher listens to the song with rule-based detectors and writes a cue sheet: a ranked list of things the song calls for. It reads the base chart to find which cues the chart already expresses. It then loops over ordered passes that edit the chart to meet the unmet cues. Every edit goes through a flow check and is kept only if a score improves. The Step Bible supplies the pattern definitions, triggers, limits and audience rules as data.

### Goals

| ID | Goal |
| --- | --- |
| G1 | Fix blandness by adding musically triggered patterns, accents, holds, rests and form. |
| G2 | Hold up across genres by reading each song’s own features. |
| G3 | Never make flow worse than the base chart. |
| G4 | Let every detector, pass and gate be switched on, off or bypassed, so each part’s effect can be measured. |
| G5 | Apply separate rule profiles for the pad crowds and for keyboard players. |
| G6 | Be deterministic: the same audio, chart, config and seed give the same output. |
| G7 | Work on any 4-panel chart, not only StepForge output. |

### Success criteria

These are proposed targets to confirm.

- No test chart gains an unintended doublestep.
- Polished charts beat their base charts in blind play preference on the bland-chart set.
- Variety and music-match metrics improve on the benchmark songs while flow metrics hold or improve.
- With every module off, the output chart equals the input chart byte for byte.

### Companion document

The Step Bible is the human-readable rulebook. This design turns it into a data file that the polisher loads. Pattern IDs in this document match the Bible’s IDs.

## Scope, non-goals and constraints

The build covers the whole polisher end to end: audio analysis, chart analysis, cue sheet, every polish pass, the revision loop, all five audience profiles, reporting and app integration.

### In scope

- A polish stage that runs after StepForge Flow produces its chart, in sequence.
- Audio detectors with a rule-based DSP backend as the default, plus optional pretrained stem-separation and note-transcription backends.
- Chart analysis: a foot model, a facing model and one pattern detector per Step Bible entry.
- The Step Bible as a versioned data file.
- Twenty polish passes, each switchable.
- A revision loop with scoring, accept or revert, and a full edit log.
- Five audience profiles: DDR, ITG tech, ITG stamina, StepMania casual and keyboard.
- Difficulty scaling from Beginner to Challenge.
- A command-line tool, a report, an ablation runner and a toggle in the app.
- Dance-single 4-panel charts in `.sm` and `.ssc`.

### Non-goals

- Changing, retraining or calling the Flow model. The polisher never invokes the neural decoder.
- Training any new model. Learned cue ranking and distilled detectors are possible later modules, outside this build.
- Timing gimmicks. The polisher never edits BPM, stops, warps, offset or scroll data.
- Doubles, other panel layouts and Beat Saber. Contracts should not block them later.

### Constraints

| ID | Constraint |
| --- | --- |
| C1 | The base chart is never modified in place. The polished chart is a new output. |
| C2 | Timing data passes through untouched. |
| C3 | No randomness without the configured seed. No wall-clock or machine-dependent behaviour. |
| C4 | The DSP backend needs no model weights and runs on CPU. |
| C5 | Model backends are optional, loaded only when configured, and never required for a run. |
| C6 | Thresholds, budgets and pattern rules live in data files, not in code. |
| C7 | The polisher matches the language and runtime of the existing StepForge pipeline. Contracts below are given as JSON so they are runtime-neutral. |

## Pipeline overview

The polisher runs as stage two, after the base generator has written a complete chart. It has seven steps and one loop.

*Diagram: Every edit is checked by gates and a score before it is kept (polisher pipeline · 2 inputs, 1 loop)*

Audio and chart are analysed separately. The cue builder compares them, and the loop then edits the chart one checked change at a time.

1. **Load.** Parse the simfile into the chart model. Decode the audio. Build the tick-to-seconds map from the simfile’s own timing data.
2. **Audio analysis.** Run the enabled detectors. Write the song map: sections, energy, onsets, drum events, sustained tones, silences, fills, motifs, phrases and pitch.
3. **Chart analysis.** Assign feet, track facing, find every Bible pattern, and measure density and rhythm per bar. Write the chart map.
4. **Cue building.** Turn song-map events into cues and rank them. Mark each cue as already expressed by the chart, or unmet. Write the cue sheet.
5. **Revision loop.** In each round, run the enabled passes in order. Each pass proposes edits for its unmet cues. The arrow selector chooses panels. Gates can veto. The score decides keep or revert.
6. **Final validation.** Enforce difficulty rules, repair flow and confirm the hard constraints.
7. **Write.** Save the polished chart, the edit log, the cue sheet and the report.

Steps 2 and 3 do not depend on each other and may run in parallel. Step 2 output is cached by audio hash, backend and detector version, so all difficulties of one song share one analysis.

The loop ends when a round accepts no edits, or when the round cap is reached.

## Data contracts

Five data shapes pass between stages. All are JSON-serializable, and every stage can dump its output to disk for inspection.

### Chart model

The chart model holds one difficulty of one song on the simfile’s own tick grid.

```json
{
  "meta": {"title": "Example", "difficulty": "Hard", "meter": 9, "style": "dance-single"},
  "timing": {"offset": -0.012, "bpms": [[0, 140.0]], "stops": []},
  "ticks_per_measure": 192,
  "notes": [
    {"id": 412, "tick": 9600, "time_s": 85.714, "column": 0, "type": "tap",
     "snap": 16, "length_ticks": 0, "foot": "L", "origin": "base", "cue_id": null}
  ]
}
```

- `column` runs 0 to 3 for L, D, U, R.
- `type` is `tap`, `hold`, `roll` or `mine`. Holds and rolls carry `length_ticks`.
- `origin` is `base`, or the ID of the pass that added or changed the note.
- `foot` is filled by chart analysis: `L` or `R` on pad profiles, a finger index on the keyboard profile.
- Notes sharing a tick form a jump or chord.
- `timing` is copied through to the output unchanged.

### Song map

The song map is everything the detectors heard. Every item carries ticks and seconds, a confidence from 0 to 1, and the backend that produced it.

| Field | Contents |
| --- | --- |
| `sections` | Start, end, cluster label, which earlier section it repeats, energy rank from 0 to 1 |
| `energy` | One value per beat |
| `onsets` | Tick, band (low, mid, high, full), strength |
| `drums` | Tick, kind (kick, snare, hat, crash, unknown), strength |
| `sustains` | Start, end, layer (vocal, lead, bass, pad, harmonic), pitch when known |
| `silences` | Start, end, kind (full silence or percussion dropout) |
| `fills` | Start, end, note rate as a snap |
| `builds` | Start, end, how it resolves (drop or dropout) |
| `motifs` | Motif ID, every occurrence, rhythm signature per bar |
| `phrases` | Start, end, layer, and which phrase it answers when call-and-response is found |
| `notes` | Start, end, pitch, layer. Present only with the transcription backend or the monophonic pitch tracker |
| `feel` | Per section: swing amount, syncopation amount, straight or triplet grid |

### Cue

A cue is one thing the song calls for, tied to the pass that can act on it.

```json
{"id": "C0147", "type": "sustain", "start_tick": 9600, "end_tick": 9984,
 "strength": 0.74, "confidence": 0.62, "detector": "sustain", "backend": "dsp",
 "layer": "vocal", "section": "S3", "candidates": ["hold"], "pass": "P05_holds",
 "status": "unmet", "reason": null}
```

`status` is one of:

- `expressed`: the base chart already does this.
- `unmet`: a pass should try.
- `applied`: an edit for it was accepted.
- `rejected`: an edit was tried and vetoed. `reason` names the gate or the score.
- `skipped`: the pass is off, the profile disallows it, or confidence is under the floor.

### Edit

An edit is one proposed change to a window of the chart, with its outcome.

```json
{"id": "E0093", "cue_id": "C0147", "pass": "P05_holds", "round": 1,
 "window": [9600, 9984],
 "ops": [{"op": "retype", "note_id": 412, "type": "hold", "length_ticks": 384},
         {"op": "remove", "note_id": 413}],
 "score_before": 61.2, "score_after": 62.0, "accepted": true,
 "gates": {"flow": "pass", "difficulty": "pass", "budget": "pass"}, "reject_reason": null}
```

The five operations are `add`, `remove`, `move`, `retype` and `set_column`. Every accepted and rejected edit is written to the edit log.

### Profile

A profile is one audience’s rule set.

| Field | Contents |
| --- | --- |
| `id` | `ddr`, `itg_tech`, `itg_stamina`, `sm_casual` or `keyboard` |
| `footing` | `alternating`, `facing_forward` or `hands` |
| `patterns` | Per Bible ID and difficulty: `allow`, `deny` or `marked_only` |
| `budgets` | Per Bible ID: maximum per section and per 100 notes |
| `weights` | Score term weights |
| `passes` | Default state of each pass |
| `gates` | Thresholds for each gate |
| `edit_budget` | Largest share of a section’s notes that may change |

## Audio analysis

Fourteen detectors turn the audio into the song map. Each has a rule-based DSP method that runs by default, and some can use a pretrained model backend when it is switched on.

### Backends

| Backend | What it adds | Needs |
| --- | --- | --- |
| `dsp` | Everything below, from the mixed audio | No weights. CPU only. |
| `stems` | Separate drum, bass, vocal and other tracks, so each detector listens to a cleaner signal | A pretrained separator. Demucs is the candidate. Its weights run to hundreds of MB and it is slow on CPU. |
| `notes` | Per-stem note start, end and pitch | A pretrained transcriber. Basic Pitch is the candidate. It is small and ships an ONNX build. |

The `notes` backend runs on stems when `stems` is on, and on the harmonic component when it is off. Verify each model’s licence before bundling it.

### Detectors

| ID | Produces | DSP method | Gains from models |
| --- | --- | --- | --- |
| `grid` | Tick and beat positions | Taken from the simfile’s timing data. Tempo is never re-estimated. | None |
| `hpss` | Harmonic and percussive signals | Median-filter harmonic and percussive split | Replaced by stems |
| `onsets` | Onsets per band | Spectral flux peaks in low, mid and high bands, snapped to the nearest tick within a tolerance | Per-stem onsets |
| `drums` | Kick, snare, hat, crash events | Band rules on the percussive signal: low-band hit is a kick, mid broadband burst is a snare, short high-band hit is a hat, high-band hit with long decay is a crash | Drum stem |
| `energy` | Energy per beat and per section | Loudness plus onset density, smoothed and ranked within the song | None |
| `sections` | Boundaries, labels, repeats | Self-similarity of beat-synced chroma and timbre features, with boundaries snapped to 4 or 8 bar lines, then clustering | None |
| `silence` | Full silences and percussion dropouts | Loudness under a song-relative floor for at least one beat; percussive energy falling away while harmony continues | Drum stem |
| `sustain` | Held tones | Stable pitch and steady energy in the harmonic signal for at least a set number of beats | Vocal and lead stems, note lengths |
| `fills` | Drum fills and rolls | Onset rate rising in the last beats before a section or bar line; rapid even mid-band onsets | Drum stem |
| `builds` | Builds, drops | Energy, onset rate and brightness ramping over four or more bars, followed by a jump or a dropout | None |
| `accents` | Standout hits, phrase starts and ends | Onset strength well above the local median; crash events; first and last strong onset of a phrase | Stems |
| `motifs` | Repeated rhythmic and melodic figures | Per-bar onset patterns on a 16th grid, matched across the song | Pitch contour from notes |
| `phrases` | Phrase spans and call-and-response pairs | Activity segments in the harmonic mid band; adjacent phrases of similar length and different content | Vocal stem |
| `pitch` | Melodic contour | Monophonic pitch tracking on the harmonic signal | Per-stem notes |
| `feel` | Swing, syncopation, grid type | Fit of onsets to straight versus triplet grids per section; share of onset weight off the beat | None |

`hpss` is a helper that feeds the others, which makes fourteen detectors that write to the song map.

### Rules for every detector

- Each detector is a module with one interface: audio and grid in, song-map items out.
- Each can be set to `off`, `dsp`, or a model backend it supports.
- Every item carries a confidence. Cues built from items under the confidence floor are skipped, not guessed.
- Every time is stored in seconds and in ticks. Snapping uses the simfile’s timing map and records the snap error.
- Results are cached by audio hash, backend and detector version.
- A detector that fails writes nothing and logs the failure. The run continues without its cues.
- Thresholds live in a detector config file, with one default set and optional per-genre overrides.

## Chart analysis

Chart analysis reads the chart the way a player’s body would, and writes the chart map. The same code scores the base chart, checks every edit and measures the result.

### Foot model

The foot model assigns every note to a foot and prices the movement.

- It is a dynamic-programming search over states: left-foot panel, right-foot panel, last foot used and which feet are held.
- It returns the cheapest assignment for a span, the total cost, and a list of priced events.
- It takes the profile’s footing model as input. Under `alternating`, a repeated foot is expensive. Under `facing_forward`, a foot leaving its side is expensive.
- It models holds and mines. A held foot cannot move, and a mine on a panel pushes the foot off it. Community parsers that skip this miscount doublesteps as crossovers.
- The boundary state can be pinned, so a window can be solved to match the untouched notes on either side.

| Priced event | Notes |
| --- | --- |
| Doublestep | Hard fault unless the profile allows it, or it is marked intentional |
| Crossover, half and full | Allowed by profile and difficulty |
| Facing away from the screen | Spin territory. Very expensive outside Challenge |
| Candle | Cost grows with note speed |
| Jack | Cost grows with length and speed |
| Footswitch, sideswitch | Tech profiles only, and only when signalled |
| Bracket | Tech profiles only |
| Facing flip into a jump | Cost grows with note speed |
| Travel distance | Small cost per panel moved |

If StepForge’s existing foot model or flow guard exposes its cost function as a library call, reuse it so both stages agree. Otherwise build this one. Either way the polisher does not call the neural decoder.

The starting reference is the foot-assignment algorithm in the bblum ITG paper and the ITGmania tech counters: crossovers, footswitches, sideswitches, jacks, brackets and doublesteps.

### Hand model

The keyboard profile uses a hand model instead. Columns 0 and 1 belong to the left hand, 2 and 3 to the right. It prices jack speed, one-handed trills, chord size and chord density.

### Facing track

Facing is derived from the two foot positions at each note. The chart map stores facing per note and facing changes per phrase.

### Pattern detectors

There is one detector per Step Bible ID. Each reads the foot-assigned chart and returns instances with start, end and member notes.

- Counting thresholds come from the Bible data: a drill is five or more alternating notes, a stream is a full measure of 16ths, a jack is two or more repeats.
- Detection depends on footing. The same arrows can be a crossover under one model and a doublestep under another.
- The detectors double as the vocabulary for measurement and for the variety pass.

### Other chart measurements

| Measurement | Use |
| --- | --- |
| Notes per beat, per measure and per section | Density shaping, difficulty checks |
| Rhythm signature per bar on a 16th grid | Section consistency, motif matching |
| Layer attribution: which onset and band each note lines up with | Finds the followed layer per section, and notes with no musical source |
| Pattern n-grams per section | Blandness and variety scoring |
| Share of notes per foot, and per held foot | Fatigue balance |
| Estimated meter | Difficulty ceiling |

### Incremental updates

After an accepted edit, only the edit window and a margin either side are re-analysed. A full re-analysis runs at the end of each round as a consistency check.

## Step Bible as data

The polisher loads the Step Bible from one versioned data file. Pattern rules, thresholds and budgets are read from it at run time and never hard-coded.

### One entry

```yaml
- id: hold
  family: sustain
  names: [hold, freeze]
  detect:
    kind: note_type
    type: hold
    min_length_beats: 0.5
  generate:
    op: retype
    to: hold
    length_from: cue.end
  triggers: [sustain, fade_out]
  audiences:
    ddr:         {beginner: allow, easy: allow, medium: allow, hard: allow, challenge: allow}
    itg_tech:    {beginner: allow, easy: allow, medium: allow, hard: allow, challenge: allow}
    itg_stamina: {beginner: allow, easy: allow, medium: allow, hard: allow, challenge: allow}
    sm_casual:   {beginner: allow, easy: allow, medium: allow, hard: allow, challenge: allow}
    keyboard:    {beginner: allow, easy: allow, medium: allow, hard: allow, challenge: allow}
  budget:
    per_section: null
    per_100_notes: null
    provisional: true
  hazards: [free_foot_taps_only, no_crossover_on_exit, balance_hold_foot]
  confidence: well_sourced
  synthesis: false
  sources: [galamoth, daiz]
```

### Fields

| Field | Meaning |
| --- | --- |
| `id` | Matches the ID in the Step Bible document |
| `family` | Building block, flow, jump, sustain, rhythm or structure |
| `detect` | How the pattern detector recognizes it, with its counting thresholds |
| `generate` | How a pass creates it: an operation and a template |
| `triggers` | Cue types that call for it |
| `audiences` | Per profile and difficulty: `allow`, `deny` or `marked_only` |
| `budget` | Most allowed per section and per 100 notes |
| `hazards` | Named checks the flow gate runs for this pattern |
| `confidence`, `synthesis`, `sources` | Carried over from the Bible, so a rule’s evidence travels with it |

### Rules

- The file has a version. Every report records the Bible version it ran with.
- A loader validates the file against a schema and refuses to run on an invalid file.
- A check script confirms that every ID in the document exists in the file, and the reverse.
- Any numeric limit the Bible could not source is stored with `provisional: true`. These are the first values to tune from chart data and play tests.
- Structure-level rules, such as rests, waves and section consistency, are entries too. Their `generate` block names the pass that enforces them.
- A trigger table maps each cue type to candidate pattern IDs in preference order, per profile. It is generated from the entries’ `triggers` fields and can be overridden.

## Cue building

The cue builder turns the song map into a ranked list of things the chart should express, and checks the base chart against each one before any pass runs.

### Cue types and their passes

| Cue type | Built from | Pass |
| --- | --- | --- |
| `flow_fault` | Chart map: unintended doublesteps, ambiguous footing | `P00_flow_repair` |
| `silence`, `dropout` | Silence detector | `P01_rests` |
| `overstep` | Chart map: notes lined up with no onset | `P02_layer` |
| `energy_level`, `build`, `drop` | Energy, sections and builds detectors | `P03_density` |
| `section_repeat` | Sections detector | `P04_consistency` |
| `sustain`, `fade_out` | Sustain and energy detectors | `P05_holds` |
| `drum_roll` | Fills detector | `P06_rolls` |
| `crash`, `accent`, `phrase_end` | Drums, accents and phrases detectors | `P07_accents` |
| `repeat_hit`, `ostinato`, `pickup` | Drums, onsets and pitch detectors | `P08_repeats` |
| `swing`, `syncopation` | Feel detector | `P09_feel` |
| `fill` | Fills detector | `P10_fills` |
| `drive` | Drums and energy detectors: steady 16th percussion in a high-energy section | `P11_streams` |
| `motif` | Motifs detector | `P12_motifs` |
| `contour` | Pitch detector | `P13_contour` |
| `phrase`, `call_response`, `section_start` | Phrases and sections detectors | `P14_bodyflow` |
| `tech_spot` | Repeated hits and chord accents inside dense passages | `P15_tech` |
| `cutoff`, `staccato` | Silence and onsets detectors | `P16_mines` |
| `blandness`, `budget_overrun` | Chart map: repeated pattern runs, patterns over budget | `P17_variety` |

`P18_difficulty` and `P19_final_flow` work on the whole chart and take no cues.

### Strength and confidence

- **Strength** is how much the moment stands out in this song. It is the detector’s raw strength converted to a rank within its cue type for the song, from 0 to 1. Every song therefore has strong and weak cues of each kind.
- **Confidence** is how sure the detector is. It comes straight from the detector. A cue built from several items takes the lowest.
- Cues are ordered by strength times confidence.

### Expressed or unmet

Each cue type has a test against the chart map. Examples:

| Cue | Counts as expressed when |
| --- | --- |
| `sustain` | A hold starts within tolerance of the cue’s start and covers most of its span |
| `crash` | A jump or chord sits on the cue’s tick |
| `silence` | No notes fall inside the span |
| `motif` | Its occurrences share one step phrase, allowing a mirrored or rotated variant |
| `section_repeat` | The two sections’ rhythm signatures match above a threshold |
| `fill` | Note density in the span rises to the fill’s rate, within what the difficulty allows |

Tolerances and thresholds for these tests live in the Bible data file.

### Difficulty filter

Each difficulty slot has a strength floor. Cues under it are marked skipped. Low slots keep only the strongest cues, and Challenge keeps most.

### Refresh

Chart-derived cues, such as `flow_fault`, `overstep` and `blandness`, are rebuilt at the end of every round. Song-derived cues are built once and only have their status updated.

## Polish passes

Twenty passes do the editing. Each pass owns certain cue types, proposes edits for them, and can be switched independently.

### Pass list, in run order

| Pass | Acts on | What it does | Changes |
| --- | --- | --- | --- |
| `P00_flow_repair` | Flow faults in the base chart | Re-selects panels to remove unintended doublesteps and ambiguous footing | Panels only |
| `P01_rests` | Silences, percussion dropouts | Removes notes where the music rests. Clears the beat before a hit that follows a stop | Removes notes |
| `P02_layer` | Notes with no musical source | Picks the followed layer per section. Removes or moves notes that line up with no onset | Removes, moves |
| `P03_density` | Section energy, builds, drops | Thins low-energy sections. Adds steps on the strongest unused onsets in high-energy ones. Keeps a recovery stretch before the hardest section | Adds, removes |
| `P04_consistency` | Repeated sections | Gives repeats the same rhythm skeleton, copied from the best-scoring occurrence | Rhythm only |
| `P05_holds` | Sustained tones, fade-outs | Turns the note at a sustain’s start into a hold. Uses rails on long pads and fades. Thins taps under holds at low difficulties | Retypes, removes |
| `P06_rolls` | Drum rolls, tremolo | Places rolls | Retypes |
| `P07_accents` | Crashes, standout hits, phrase ends | Places a jump on pad or a chord on keyboard. Chooses the jump type from context | Adds notes |
| `P08_repeats` | Repeated hits, two-sound ostinatos, pickups | Shapes jacks and minijacks, drills and gallops | Panels, adds |
| `P09_feel` | Swing, syncopation | Re-snaps swung sections to a triplet grid. Moves steps onto off-beat accents the followed layer plays | Moves |
| `P10_fills` | Drum fills | Writes a run, a triple chain or a staircase into the fill, ending on the downbeat accent. Bursts at Hard and above | Adds notes |
| `P11_streams` | Driving percussion in high-energy sections | Builds stream sections that follow the drums, with few candles | Adds notes |
| `P12_motifs` | Repeated motifs | Gives each occurrence of a motif the same step phrase. Varies the third occurrence by mirroring, rotating or switching layer | Panels |
| `P13_contour` | Melodic contour | Biases panel direction to follow rising and falling lines | Panels |
| `P14_bodyflow` | Phrases, call-and-response, section starts | Sets facing per phrase: sways, mirrored flow, crossovers in choruses, more turning on later repeats | Panels |
| `P15_tech` | Repeated sounds, chord accents | Places footswitches and sideswitches with mine signals, brackets, and marked intentional doublesteps | Panels, adds mines |
| `P16_mines` | Cut-offs, staccato hits | Places mines as punctuation, with a minimum spacing from notes | Adds mines |
| `P17_variety` | Blandness, budget overruns | Swaps repeated pattern runs for equal-cost alternatives. Breaks habits such as the same accent shape every time | Panels |
| `P18_difficulty` | The whole chart | Removes note values and patterns the difficulty does not allow. Simplifies consistently. Holds the meter under its ceiling | Removes, retypes |
| `P19_final_flow` | The whole chart | Repairs any remaining flow fault and checks the hard constraints | Panels |

### Why this order

1. Repair first, so later passes start from clean footing.
2. Decide where notes are before deciding what they are: rests, layer, density and consistency settle the rhythm.
3. Add sustained and accented notes next, because they constrain the feet.
4. Shape local rhythm patterns, fills and streams.
5. Choose panels for meaning: motifs, contour, body flow and tech.
6. Finish with variety, difficulty and a last flow check.

### States

Every pass, detector and gate has three states.

| State | Behaviour |
| --- | --- |
| `on` | Runs and may change the chart |
| `off` | Does not run. Its cues are marked skipped |
| `bypass` | Runs and logs every edit it would make, but changes nothing |

### Gates

A gate can veto an edit before scoring.

| Gate | Vetoes when |
| --- | --- |
| `flow` | The foot model finds a new hard fault in the window, or cost rises past the profile’s threshold |
| `difficulty` | The edit adds a note value or pattern the difficulty does not allow, or lifts the estimated meter past its ceiling |
| `budget` | A pattern budget or the section’s edit budget would be exceeded |
| `confidence` | The cue’s confidence is under the floor |
| `density` | The section would leave the density band for its energy rank and difficulty |
| `hazard` | A named hazard from the Bible entry applies, such as a step next to a jump, a mine too close to a note, or a crossover out of a hold |
| `conflict` | The window overlaps an edit already accepted this round for a stronger cue |

The hard-constraint check inside `P19_final_flow` always runs, whatever the pass’s state. Only its repair step can be switched off.

### Contract for every pass

- Input: chart model, chart map, song map, the pass’s unmet cues, profile, Bible, seeded random source.
- Output: a list of proposed edits, at most a configured number of candidates per cue.
- A pass never writes to the chart itself. The loop applies edits.
- A pass sets rhythm and note type. It asks the arrow selector for panels, unless the Bible template fixes them.
- A pass states, per edit, which cue it serves and which Bible ID it used.

## Revision loop and scoring

The loop is greedy hill climbing with gates: it tries the strongest unmet cue first, and keeps an edit only when the score goes up. It always terminates, and every change is explained in the log.

### Loop

```text
build cue sheet
for round in 1..max_rounds:
    accepted_this_round = 0
    for pass in enabled passes, in order:
        checkpoint chart
        cues = pass's unmet cues, sorted by strength x confidence, strongest first
        for cue in cues:
            candidates = pass.propose(cue)            # rhythm and note types
            for each candidate:
                choose panels with the arrow selector
                run gates; drop the candidate on any veto
                compute local score change
            best = candidate with the largest positive change
            if best exists: apply it, log it, mark cue applied
            else: log the rejection and its reason
        re-analyse touched windows
        if global score < score at checkpoint:
            revert this pass's edits, lowest-value first, until it is not
        accepted_this_round += edits kept
    run P18_difficulty and P19_final_flow
    refresh cue statuses against the new chart
    if accepted_this_round == 0: stop
```

- `max_rounds` defaults to 3.
- Ties are broken by tick, then by cue ID, so runs are repeatable.
- A cue rejected in one round may be retried in the next, because other edits may have cleared its obstacle. A cue rejected by the same gate twice is closed.
- A pass in `bypass` runs the same steps and logs its best candidates, but applies none.

### Score

The score is a weighted sum. Weights come from the profile.

| Term | Direction | Measures |
| --- | --- | --- |
| Cue coverage | Up | Summed strength of cues the chart expresses |
| Onset alignment | Up | Share of notes that line up with an onset of the followed layer |
| Density and energy match | Up | Correlation of per-section density with energy rank |
| Rest alignment | Up | Share of silence that is free of notes |
| Section consistency | Up | Rhythm similarity between repeated sections |
| Pattern variety | Up, capped | Entropy of pattern n-grams per section |
| Phrase and facing match | Up | Facing changes that land on phrase boundaries. Pad profiles only |
| Flow cost | Down | Foot or hand model total cost |
| Ambiguity | Down | Spots where two footings cost about the same |
| Budget overrun | Down | Patterns past their Bible budget |
| Difficulty overshoot | Down | Estimated meter above the target |
| Distance from base | Down, small | Share of base notes changed. Keeps the polisher from rewriting the chart |

Pattern variety is capped so the loop cannot farm it by adding noise.

### Hard constraints

These are never traded against score. An edit that breaks one is dropped.

- No unintended doublestep under the profile’s footing. Marked intentional ones are allowed only where the profile says `marked_only`.
- No note that needs a held foot to move.
- No note on a panel while a hold occupies it.
- No pattern or note value the difficulty denies.
- No change to timing data.
- The section edit budget is respected.

### Local and global scoring

A candidate is scored on its window plus a margin, which keeps the loop fast. Terms that span the song, such as density match and section consistency, are recomputed at each pass checkpoint. That checkpoint is where a pass that looked good locally but hurt the whole is rolled back.

### Determinism

All randomness comes from one generator seeded by the config seed, the song hash and the difficulty. No pass reads the clock, thread timing or iteration order of an unordered collection.

## Arrow selection and flow guard

Passes decide when a note falls and what type it is. The arrow selector decides which panel, using the foot model as its cost function. This keeps the base chart’s flow intact around every edit.

### Arrow selector

- **Input:** a window of time slots, each with a note type and optional pins, plus the foot state entering and leaving the window.
- **Output:** a panel for every unpinned slot, the resulting foot assignment and its cost.
- **Method:** a beam or dynamic-programming search over panel choices that minimizes foot-model cost under the profile’s footing.

A pin is a constraint a pass places on a slot:

| Pin | Meaning |
| --- | --- |
| `column` | This slot must be this panel |
| `template` | These slots follow a Bible shape, such as a staircase or a drill, in any of its legal variants |
| `same_as` | These slots reuse the panels of an earlier phrase, optionally mirrored or rotated |
| `direction` | Prefer panels that move left or right across these slots |
| `facing` | Prefer a facing over these slots |
| `not_column` | This slot must avoid a panel, for example one under a hold |

Pins of type `column`, `template`, `same_as` and `not_column` are hard. `direction` and `facing` are soft and enter as cost terms.

### Boundaries

- The selector takes the foot state from the untouched notes before the window, and must hand back a state the notes after it can continue from.
- If no clean hand-back exists, the selector may re-select panels for up to a configured number of notes either side of the window. The default margin is two notes.
- If that still fails, the candidate is rejected with reason `flow`.

### Variety inside the selector

- Among solutions within a small cost tolerance of the best, the selector prefers one whose panel sequence differs from recent windows in the same section.
- Remaining ties are broken with the seeded random source.

### Flow guard

The flow gate runs after selection, on the window plus margin, with the full foot model. It rejects a candidate that:

- adds a doublestep the profile does not allow
- leaves a crossover unresolved
- turns the body away from the screen where the profile and difficulty do not allow spins
- flips facing into a jump at a note speed above the profile’s threshold
- places a tap the free foot cannot reach during a hold
- exits a hold straight into a crossover
- leaves a spot where two footings cost about the same, unless a mine or hold disambiguates it

### Keyboard profile

The selector uses the hand model. Crossovers, facing and brackets do not apply. Jack speed, one-handed trill length and chord density take their place as cost terms.

### Subtractive edits

Removing a note can also break flow, because the feet that alternated across it no longer do. Every removal goes through the same selector and guard, with re-selection allowed inside the margin.

## Audience profiles and difficulty scaling

Five profile files ship with the polisher, one per crowd in the Step Bible. A run uses exactly one profile.

### Passes on for every profile

`P00_flow_repair`, `P01_rests`, `P02_layer`, `P03_density`, `P04_consistency`, `P05_holds`, `P07_accents`, `P08_repeats`, `P09_feel`, `P10_fills`, `P12_motifs`, `P13_contour`, `P17_variety`, `P18_difficulty` and `P19_final_flow`.

### What differs

| Profile | Footing | Extra passes on | Passes off | Pattern rules |
| --- | --- | --- | --- | --- |
| `ddr` | `alternating` | `P14_bodyflow` at full strength | `P06_rolls`, `P11_streams`, `P15_tech`, `P16_mines` | Crossovers by level. Spins at Challenge only, a couple per song. Hands, brackets and footswitches denied |
| `sm_casual` | `alternating` | `P14_bodyflow` at light strength | `P06_rolls`, `P11_streams`, `P15_tech`, `P16_mines` | Simple crossovers only. Short jacks only. Spins, tech and hands denied |
| `itg_tech` | `alternating` | `P06_rolls`, `P11_streams` at Hard and above, `P14_bodyflow`, `P15_tech` | `P16_mines` | Footswitches, sideswitches, brackets and intentional doublesteps are `marked_only` |
| `itg_stamina` | `alternating` | `P06_rolls`, `P11_streams` | `P14_bodyflow`, `P15_tech`, `P16_mines` | Candles heavily priced. Crossovers denied in fast streams. Bursts tightly budgeted |
| `keyboard` | `hands` | `P11_streams`, `P16_mines` | `P06_rolls`, `P14_bodyflow`, `P15_tech` | Jacks, jumpstream, handstream and chordjack allowed. Accents become chords |

`sm_casual` is the default pad profile. It has one override, `footing: facing_forward`, for players who keep each foot on its own side.

### Difficulty gates

The slot rules from the Step Bible are stored in each entry’s `audiences` block and enforced twice: by the `difficulty` gate on every edit, and by `P18_difficulty` over the whole chart.

| Slot | Note values a pass may add | Notable denials |
| --- | --- | --- |
| Beginner | Quarter notes | Doublesteps, corner jumps, crossovers, 8ths and faster, mines |
| Easy | Quarter notes, 8ths sparingly | Corner jumps, complex patterns faster than quarter notes |
| Medium | Quarter notes, 8ths, a few 16ths | Streams, bursts, spins |
| Hard | Through 16ths | Half-turns, odd crosses, complex step-jumps, when a Challenge chart exists |
| Challenge | Any | Only what the profile denies |

### Limits that scale with difficulty

These defaults are provisional and live in the profile files.

- **Meter ceiling.** The polished chart’s estimated meter may exceed the base chart’s by at most 1.
- **Note count.** The total may change by at most 15 percent. The polisher mainly redistributes notes toward the music.
- **Section edit budget.** At most 40 percent of a section’s notes may change, with a lower share at Beginner and Easy.
- **Simplification.** When `P18_difficulty` removes notes from a dense figure, it removes the same slots from every occurrence of that figure.

### Several difficulties of one song

The song map is shared. Each difficulty gets its own cue sheet, because the same cues pass different gates. Easy slots end up expressing only the strongest cues: section form, rests, big accents and long holds. Challenge expresses most of them.

## Configuration and module switches

One config file controls a run. Every detector, pass and gate appears in it by ID with a state, so any part can be turned on, off or bypassed without a code change.

### Example

```yaml
profile: sm_casual
seed: 1
bible: step_bible.yaml

backends:
  stems: off          # off | demucs
  notes: off          # off | basic_pitch

detectors:
  onsets:   {state: on}
  drums:    {state: on}
  energy:   {state: on}
  sections: {state: on}
  silence:  {state: on}
  sustain:  {state: on, min_beats: 2}
  fills:    {state: on}
  builds:   {state: on}
  accents:  {state: on}
  motifs:   {state: on}
  phrases:  {state: on}
  pitch:    {state: on}
  feel:     {state: on}

passes:
  P00_flow_repair: {state: on}
  P05_holds:       {state: on, max_candidates: 3}
  P11_streams:     {state: off}
  P14_bodyflow:    {state: bypass, strength: light}
  # passes not listed keep the profile default

gates:
  flow:       {state: on}
  difficulty: {state: on}
  budget:     {state: on}
  confidence: {state: on, floor: 0.5}
  density:    {state: on}
  hazard:     {state: on}
  conflict:   {state: on}

loop:
  max_rounds: 3
  window_margin_notes: 2

output:
  keep_base_chart: true
  write_report: true
```

### Precedence

Settings resolve in this order, later wins: built-in defaults, the profile file, the config file, command-line flags.

### Presets

| Preset | Meaning |
| --- | --- |
| `passthrough` | Every pass off. Output equals input. This is the regression check |
| `dsp_full` | Profile defaults with the DSP backend. The standard run |
| `model_full` | Profile defaults with stems and notes backends on |
| `analysis_only` | Detectors and chart analysis run, every pass in bypass. Produces the cue sheet and a what-would-change report |
| `subtractive_only` | Only `P00`, `P01`, `P02`, `P18` and `P19`. Shows what cleanup alone achieves |

### Rules

- An unknown ID in the config is an error, not a silent no-op.
- The fully resolved config is written into every report and edit log, so any run can be reproduced.
- Turning a detector off marks the cues it would have produced as unavailable. Passes that depend on them log that they had nothing to act on.
- Turning the `flow` gate off is allowed for experiments. The report then carries an unsafe flag, and the hard-constraint check still runs at the end.

## CLI, outputs, logging and app integration

The polisher is a library with a command-line front end, and the app calls the same library. Everything it decides is written to disk in a form a person can read.

### Commands

| Command | Does |
| --- | --- |
| `polish <audio> <simfile>` | Runs the full pipeline and writes the polished chart |
| `analyze <audio> <simfile>` | Runs detectors and chart analysis only. Writes the song map, chart map and cue sheet |
| `ablate <audio> <simfile>` | Runs a matrix of configs and writes one comparison table |
| `measure <simfile>` | Runs chart analysis and prints the Bible metrics for any chart |
| `check-bible` | Validates the Bible data file against its schema and against the document’s ID list |

Common flags: `--profile`, `--config`, `--preset`, `--seed`, `--difficulty` to pick one slot or all, `--out`, and `--set pass.P11_streams.state=off` for one-off overrides.

### Outputs of a polish run

| File | Contents |
| --- | --- |
| Polished simfile | `.ssc` or `.sm`, matching the input format. Timing data unchanged |
| Base chart | Kept beside the polished one when `keep_base_chart` is on, so both can be played back to back |
| `cues.json` | The full cue sheet with final statuses |
| `edits.json` | Every proposed edit, accepted or rejected, with gates and scores |
| `songmap.json`, `chartmap.json` | Analysis dumps, before and after for the chart map |
| `report.html` | The readable summary |

### Report

The report answers what the polisher heard, what it changed and why.

- Run header: song, difficulty, profile, seed, Bible version, resolved config, backends used.
- A timeline of the song: sections and energy on top, cues in the middle, accepted and rejected edits below.
- Before and after values for every Bible metric.
- Per pass: cues seen, edits proposed, accepted, rejected, and the rejection reasons counted.
- Cue coverage: how many cues of each type ended expressed, applied, rejected or skipped.
- Any warnings: detector failures, low-confidence sections, the unsafe flag.

### Logging

- One structured log line per edit decision, carrying the cue ID, pass, gates and score change.
- Detector timings and cache hits.
- A final line with the round count and the reason the loop stopped.

### App integration

- The polisher runs as an optional stage after Flow in the existing app.
- The app exposes a polish toggle, a profile choice and a backend choice. Advanced switches stay in the config file.
- The stage reports progress per step and per pass, and can be cancelled.
- The app can open the report and can play the base and polished charts back to back.
- Model backends are a separate optional download. The app works without them.

How the stage is hosted, in process or as a sidecar, follows whatever the Flow decoder does today.

## Evaluation, ablation and play testing

Three layers of testing answer three questions: is each part correct, does each part help, and do players prefer the result.

### Correctness tests

| Target | Test |
| --- | --- |
| Detectors | Synthetic audio with known answers: click tracks, a sine held for known beats, inserted silence, a programmed drum fill, a swung hat pattern, a repeated two-bar motif |
| Foot model | Hand-written step sequences with known footing: each Bible pattern, each fault, holds and mines included |
| Pattern detectors | Golden chart snippets, one positive and one near-miss per Bible ID, under each footing model |
| Arrow selector | Windows with pinned boundaries. The result must hand back the pinned exit state |
| Each pass | A small chart plus a hand-made cue. The proposed edit must match the expected shape |
| Simfile I/O | Load then save with no edits gives a file that parses to the same chart |

### Properties that must always hold

These run over the whole test corpus on every build.

- The `passthrough` preset returns the input chart unchanged.
- The same inputs and seed give byte-identical output.
- No output chart has an unintended doublestep the base chart lacked.
- No output chart breaks a hard constraint.
- Timing data is identical to the input.
- Polishing an already polished chart accepts few edits. A large second-pass edit count means the loop is not converging.
- Every accepted edit in the log is present in the chart, and every chart difference is explained by a log entry.

### Ablation

The `ablate` command answers which parts earn their place.

1. Run the full default config.
2. Run it again with each pass switched off, one at a time.
3. Run it with each detector switched off, one at a time.
4. Run the DSP backend against the stems and notes backends.
5. Run each profile on the same songs.

The output is one table per song: config against every Bible metric, plus edit counts and run time. A pass whose removal changes nothing measurable is a candidate to cut or rework.

### Corpus

- The 13-song benchmark set already used for StepForge comparisons.
- FoFo’s own sort of existing charts into bland and fine. This is the anchor set: polished bland charts should move toward the fine ones.
- A genre spread chosen to include the styles where current charts fail.
- A few human-made charts, to confirm the polisher leaves good charts mostly alone.

### Play testing

- Blind pairs: base and polished versions of the same song and difficulty, order shuffled, labels hidden.
- Players record which they prefer and one line on why.
- Pad players and keyboard players are tested on their own profiles, and results are never pooled.
- Preference results are compared with the Bible metrics. A metric that does not track preference is demoted from the score.

### Acceptance for this build

- All correctness and property tests pass.
- The ablation table exists for the benchmark set and every pass has a measured effect recorded.
- Polished charts win the blind comparison on the bland set. The winning margin needed is a decision for FoFo.

## Numbered requirements

Each requirement is testable and is traced to a test in the build order.

### Pipeline and data

| ID | Requirement |
| --- | --- |
| FR-1 | The polisher accepts an audio file and a simfile, and polishes one named difficulty or all of them. |
| FR-2 | It reads and writes `.sm` and `.ssc`, and writes the format it was given. |
| FR-3 | It runs on any dance-single chart, whatever produced it. |
| FR-4 | It never calls the Flow model or any chart-generating model. |
| FR-5 | Timing data in the output is identical to the input. |
| FR-6 | Chart model, song map, chart map, cue and edit follow the contracts in this document and can each be dumped as JSON. |
| FR-7 | Every note in the output records its origin: base, or the pass that added or changed it. |

### Audio analysis

| ID | Requirement |
| --- | --- |
| FR-10 | All fourteen detectors are implemented with a DSP method that needs no model weights. |
| FR-11 | The beat grid comes from the simfile’s timing data and is never re-estimated. |
| FR-12 | The stems backend and the notes backend are optional, selected by config, and absent from a default install. |
| FR-13 | Every song-map item carries seconds, ticks, confidence and backend. |
| FR-14 | Detector output is cached by audio hash, backend and detector version. |
| FR-15 | A failing detector logs its failure and the run continues without its cues. |

### Chart analysis and the Bible

| ID | Requirement |
| --- | --- |
| FR-20 | The foot model supports `alternating` and `facing_forward` footing, and models holds and mines. |
| FR-21 | The hand model serves the keyboard profile. |
| FR-22 | A pattern detector exists for every Step Bible ID. |
| FR-23 | The Bible is loaded from one versioned, schema-validated data file. |
| FR-24 | No pattern rule, threshold or budget is hard-coded. |
| FR-25 | `check-bible` fails when the document’s IDs and the data file’s IDs differ. |

### Cues, passes and the loop

| ID | Requirement |
| --- | --- |
| FR-30 | The cue builder marks every cue as expressed or unmet against the base chart before any pass runs. |
| FR-31 | All twenty passes are implemented to the pass contract. |
| FR-32 | Every detector, pass and gate supports the states `on`, `off` and `bypass`. |
| FR-33 | A pass proposes edits and never writes to the chart directly. |
| FR-34 | Panels for every added or changed note come from the arrow selector, unless a Bible template pins them. |
| FR-35 | An edit is kept only if no gate vetoes it and the score rises. |
| FR-36 | A pass whose edits lower the global score is rolled back at its checkpoint. |
| FR-37 | The loop stops when a round accepts no edits or `max_rounds` is reached. |
| FR-38 | The hard constraints are checked at the end of every run, whatever the config. |
| FR-39 | Removals go through the arrow selector and flow guard, the same as additions. |

### Profiles, config and outputs

| ID | Requirement |
| --- | --- |
| FR-40 | Five profiles ship: `ddr`, `itg_tech`, `itg_stamina`, `sm_casual` and `keyboard`. |
| FR-41 | Difficulty rules are enforced on every edit and again over the whole chart. |
| FR-42 | Config resolves in the order defaults, profile, config file, command-line flags. |
| FR-43 | An unknown ID in a config is an error. |
| FR-44 | The five presets exist, and `passthrough` returns the input chart unchanged. |
| FR-45 | Each run writes the polished chart, cue sheet, edit log, analysis dumps and report. |
| FR-46 | The report shows before and after values for every Bible metric, per-pass edit counts and rejection reasons. |
| FR-47 | The commands `polish`, `analyze`, `ablate`, `measure` and `check-bible` exist. |
| FR-48 | The app offers a polish toggle, a profile choice and a backend choice, with progress and cancel. |

### Non-functional

| ID | Requirement |
| --- | --- |
| NFR-1 | Same inputs, config and seed give byte-identical output on the same build. |
| NFR-2 | The default run needs no GPU and no downloaded weights. |
| NFR-3 | The polisher never leaves a chart with an unintended doublestep the base chart lacked. |
| NFR-4 | Adding a detector, pass, gate or Bible entry needs no change to the loop. |
| NFR-5 | Every chart difference between input and output is explained by an entry in the edit log. |
| NFR-6 | Run time per chart with the DSP backend is measured and reported. A budget is set after the first measurements. |

## Build order and acceptance checks

Everything below is in scope. The order exists so each step can be tested on the ones before it.

1. **Contracts and simfile I/O.** Check: a load and save with no edits parses to the same chart. The `passthrough` preset returns the input unchanged.
2. **Foot model, hand model and facing track.** Check: the golden footing tests pass under both footing models, holds and mines included.
3. **Bible data file, loader, `check-bible` and the pattern detectors.** Check: one positive and one near-miss snippet per Bible ID.
4. **Bible metrics and the `measure` command.** Check: metrics print for the benchmark charts. This gives baseline numbers for today’s base charts before any polishing exists.
5. **Audio detectors on the DSP backend, with caching, and the `analyze` command.** Check: the synthetic audio tests pass, and song maps dump for the benchmark songs.
6. **Cue builder.** Check: hand-made cases are marked expressed or unmet correctly. Cue sheets dump for the benchmark songs.
7. **Arrow selector and the seven gates.** Check: pinned-boundary tests pass, and each gate vetoes its hand-made bad edit.
8. **Loop, scoring and edit log, with `P00_flow_repair`, `P01_rests` and `P19_final_flow`.** Check: an end-to-end run changes a chart, and every difference is in the log.
9. **Rhythm-setting passes:** `P02_layer`, `P03_density`, `P04_consistency`.
10. **Sustain and accent passes:** `P05_holds`, `P06_rolls`, `P07_accents`.
11. **Local rhythm passes:** `P08_repeats`, `P09_feel`, `P10_fills`, `P11_streams`.
12. **Panel-meaning passes:** `P12_motifs`, `P13_contour`, `P14_bodyflow`, `P15_tech`, `P16_mines`.
13. **Closing passes:** `P17_variety`, `P18_difficulty`.
14. **The five profiles and the difficulty tables.** Check: the same song polished under each profile differs in the ways the profile table says.
15. **Report and the `ablate` command.** Check: the report explains a full run, and the ablation table builds for one song.
16. **Model backends:** stems, then notes. Check: the same detector tests pass on each backend, and a default install still runs without them.
17. **App integration.** Check: toggle, profile choice, progress, cancel and report link all work.
18. **Full evaluation.** Run the ablation over the benchmark set and build the blind play-test pairs.

For steps 9 to 13, each pass is done when its unit test passes, the property tests still hold, and its line in the ablation table shows what it changed.

## Risks and open questions

The main risk is that rule-based listening is wrong often enough to add patterns the song did not call for. Confidence floors, the bypass state and the ablation table are the defences.

### Risks

| Risk | Effect | Mitigation |
| --- | --- | --- |
| DSP detectors misread dense mixes | Cues in the wrong place | Confidence floors, per-detector ablation, optional model backends |
| Rules become habits | Every crash gets the same jump, which is a new kind of bland | Per-section budgets, `P17_variety`, seeded choice among equal options |
| The loop farms a score term | Charts that score well and play badly | Capped variety term, hard constraints, metrics validated against blind preference |
| Rule-chosen panels feel mechanical | Edited windows stand out from Flow’s panels | Margin re-selection, variety inside the selector, direct comparison in play tests |
| Over-editing | A good base chart is rewritten | Distance-from-base term, section edit budget, human charts in the corpus |
| Provisional limits are wrong | Too many or too few of a pattern | Every limit is data, flagged provisional, tuned from the corpus |
| Greedy order sensitivity | An early pass blocks a better later edit | Multiple rounds, checkpoint rollback, order experiments in ablation |
| Footing mismatch | A chart that is clean for one player is a doublestep for another | Footing is a profile setting with a casual override |
| Model backend cost | Large downloads, slow CPU runs | Backends are optional and off by default |
| Removing notes breaks flow | Feet no longer alternate across a gap | Removals use the same selector and guard as additions |

### Open questions

- [ ] Does StepForge’s existing foot model or flow guard expose its cost function for reuse?
- [ ] Which language and runtime host the polisher, and is it in process or a sidecar in the app?
- [ ] Which difficulty slots does Flow emit, and how do they map to Beginner through Challenge?
- [ ] Is `sm_casual` the right default pad profile for the app?
- [ ] Should the `ddr` profile ever add a doublestep? This design says no.
- [ ] Is the base chart kept as a second slot in the same simfile, or as a separate file?
- [ ] What winning margin in the blind test counts as success?
- [ ] What run-time budget per chart is acceptable on the DSP backend?
- [ ] Does the FoFoDance Index stay alongside the Bible metrics in `measure` and in the report?
- [ ] Which licences apply to the stem and transcription models, and can they be bundled?

### Later modules, outside this build

- A learned cue ranker, trained on which cues human charters honoured in existing charts.
- Small distilled detectors that learn the stem and transcription models’ outputs, so the app need not ship them.
- A Beat Saber placement profile on the same cue sheet.
