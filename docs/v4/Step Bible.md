# Step Bible

Dec 16, 2026 @Forrester Terry

## How to use this Bible

This Bible lists the step patterns players and charters name, what in a song calls for each one, and how much is too much. It is the rulebook for the StepForge polisher and the definition set for chart measurement.

Version 0.1. It is built from one research pass over charting guides, contest rubrics and forum talk, plus the StepMania wiki page Pattern for Dance. It has not yet been checked against chart data or merged with FoFo’s own findings.

### Entry format

Every pattern entry uses the same fields.

| Field | Meaning |
| --- | --- |
| ID | Short code name. The polisher’s data file uses the same ID. |
| What | The step shape in plain words. |
| Feel | Why players like or dislike it. |
| Trigger | What in the song calls for it. |
| Difficulty | Where it belongs. |
| Audience | Which crowd wants it and which rejects it. |
| Limit | How much is too much. |
| Hazards | Flow problems, and what it must not sit next to. |
| Basis | Sources by short name, plus a confidence label. |

### Audience tags

| Tag | Crowd |
| --- | --- |
| DDR | Arcade-style players of official DDR-like charts |
| ITG-T | ITG tech pad players |
| ITG-S | ITG stamina and stream pad players |
| SM | StepMania and OutFox casual and simfile community, on pad |
| KB | Keyboard 4-key players, including Etterna and osu!mania habits |

### Confidence labels

- **Well sourced:** several sources agree, or a published rubric says it.
- **Partly sourced:** one strong guide or essay says it.
- **Thin:** a passing mention only.
- **Synthesis:** an inference made here, not a sourced claim. Treat it as a hypothesis.

Panels are written L, D, U, R. A plus sign means two panels hit together. Source short names are listed in full under Sources.

## Core principles

Charts are judged first on flow, musical justification and structure. Novelty only counts on top of those three.

1. **Flow comes first.** A player must be able to execute the chart intuitively. The Technical Showcase 4 rubric gives 30 of 100 points to flow and patterning, and requires that no improper or unintended doublesteps are present. The Stamina Showcase asks whether a chart is free of doublesteps.
2. **Every pattern needs a musical reason.** Technical Showcase 4 gives another 30 points to artistic direction and musical justification. Heavier patterns need a convincing reason in the song.
3. **Structure matters as much as local patterns.** Similar sections get similar treatment, rests fall where the music rests, and intensity rises and recovers in waves.
4. **Add contrast, not spice.** Players describe auto-generated charts as having no relation to the music, being too basic, or spamming off-sync notes. Random decoration reproduces that complaint.
5. **Flow has two meanings.** Most people mean foot alternation with no ambiguity. DDR veterans also mean body facing: turns and sways that match the phrase. A chart that only alternates cleanly can still feel bland.
6. **Follow one layer per section.** Pick vocals, melody, percussion or bass for a section and stay on it. Switching layers without a reason is a named complaint.
7. **Do not average the audiences.** The crowds disagree on doublesteps, tech, jacks, gimmicks and mines. Every rule in this Bible carries an audience tag for that reason.

Basis: TS4 rubric, Stamina Showcase rules, Daiz essay, Galamoth guide, autogen complaint threads. Well sourced.

## Audience profiles

Five crowds want different charts, so every rule here is tagged, and the polisher carries one rule profile per crowd.

| Profile | Tag | Wants | Rejects | Footing |
| --- | --- | --- | --- | --- |
| DDR arcade style | DDR | Body turns that match phrases, intensity waves, breathers, memorable moments | Stream-only charts, ITG tech | Faces forward, tolerates doublesteps |
| ITG tech | ITG-T | Footswitches, sideswitches, brackets and crossovers, all signalled and justified | Unmarked tech, unintended doublesteps | Strict alternation |
| ITG stamina | ITG-S | Long 16th streams with comfortable patterning that follows the drums | Doublesteps, candles and crossovers in fast streams, long gaps, excess bursts | Strict alternation |
| StepMania casual | SM | Basic alternating patterns, accents on clear beats, consistency | Ambiguity, forced doublesteps, gimmicks, packs full of top-level charts | Alternation, easy crossovers only |
| Keyboard | KB | Jumpstream, handstream, chordjacks, jacks, columns that follow pitch, high density | Memorization gimmicks | No feet: a hand and finger model |

### Where the crowds split

| Issue | DDR | ITG-T | ITG-S | SM | KB |
| --- | --- | --- | --- | --- | --- |
| Doublesteps | Present in official charts, tolerated | Only intentional and marked | Fatal flaw | Avoid | Not applicable |
| Crossovers and turns | Core dance flow | Valued tech | Minimized in fast streams | Moderate | No meaning |
| Footswitches and brackets | Rare, hard to read | Core | Rare | Contested | A minijack only |
| Jacks | Short ones | Marked, or minijacks | Avoided | Short only | Core skill |
| Hands and chords | Rare, banned in DDR-style contests | Occasional | Rare | Rare | Core |
| Stops, BPM and scroll tricks | Accepted identity | Mixed | Disliked | Disliked | Often disliked |
| Mines | Rare | Signals for tech | Few | Split | Musical punctuation |
| Density | Waves and breathers | Musically justified | Long streams are fine | Moderate | High is fine |

### Two footing models

Pad sources assume one of two ways of stepping, and the same arrows read differently under each.

- **Alternating.** Feet alternate on every step. A staircase L, D, U, R is stepped left, right, left, right. ITG players and the Galamoth guide assume this.
- **Facing forward.** Each foot keeps its side of the pad. The Pattern for Dance wiki page steps the same staircase left, left, right, right, and calls full staircases awkward.

A pattern that is clean under one model is a doublestep under the other. The footing model is therefore a profile setting.

### Bias to keep in mind

- Loud forum complaints come mostly from strong players discussing hard charts.
- Beginner and Easy evidence comes mostly from one guide plus DDR level folklore.
- Keyboard players call pad charts bland by comparison, and keyboard charts are close to unplayable on pad. The two need separate rules.

Basis: research report audience table, Galamoth guide, Pattern for Dance wiki, StepMania GitHub issue 172. Well sourced for the splits; partly sourced for the footing models.

## Building blocks

These are the single-note shapes most charts are made of. Basic alternating patterns should be the bulk of every chart.

### Step

- **ID:** `step`
- **What:** One arrow on its own.
- **Trigger:** A beat or a clear sound. On a well-synced chart most on-beat steps are quarter notes.
- **Limit:** Avoid mixing many note values in a short span with no musical reason. The wiki calls the result a rainbow.
- **Basis:** Pattern for Dance wiki. Thin.

### Triple (saw)

- **ID:** `triple`
- **What:** Three notes with alternating feet that return to the first panel, such as L, D, L or R, U, R. Triples chain into longer runs.
- **Feel:** Common in nearly all DDR charts and easy to read.
- **Trigger:** Three-note rhythmic figures. A 16th triple is also the standard way to simplify a full 16th run.
- **Difficulty:** All levels at slow note values. 16th triples from Medium up.
- **Audience:** DDR and SM.
- **Limit:** No cap sourced.
- **Hazards:** A chain of triples on one side loads one foot.
- **Basis:** Pattern for Dance wiki, Galamoth guide. Partly sourced.

### Staircase

- **ID:** `staircase`
- **What:** All four panels once, left to right or right to left: L, D, U, R and its three variants.
- **Feel:** Under alternating footing it is a basic pattern, readable and among the most fun. Under facing-forward footing each foot takes two panels, and the wiki calls it awkward.
- **Trigger:** A steady pulse. A rising or falling melodic run (synthesis, by analogy with pitch relevance on keyboard).
- **Difficulty:** All levels under alternating footing.
- **Audience:** ITG and SM like it. The wiki tells facing-forward players to prefer half staircases.
- **Limit:** No cap sourced. Monotony is penalized under creativity and fun.
- **Hazards:** Candles can hide inside stair sequences.
- **Basis:** Galamoth guide, Pattern for Dance wiki, Stamina Showcase rules. Well sourced, with a recorded conflict.

### Half staircase

- **ID:** `half_staircase`
- **What:** Three panels across the pad through only one of Up or Down: L, D, R or L, U, R. Repeated back and forth it becomes a ping-pong.
- **Feel:** Easy to follow. It moves the player from one side to the other without leaving a gap.
- **Trigger:** A shift of focus between phrases (synthesis).
- **Difficulty:** Low levels up.
- **Audience:** SM and DDR.
- **Limit:** No cap sourced.
- **Hazards:** The same three arrows are the classic crossover when feet alternate, and a doublestep when they do not. The intended footing must be clear.
- **Basis:** Pattern for Dance wiki. Partly sourced.

### Drill

- **ID:** `drill`
- **What:** Two panels alternating repeatedly. The wiki counts a drill from five consecutive notes, typically 16ths. A shorter one is a mini-drill. Keyboard players say trill.
- **Feel:** The most intuitive pattern. Long drills are physically hard, and players tend to rush them.
- **Trigger:** Two alternating sounds, such as hat and snare, or a two-note ostinato.
- **Difficulty:** Mini-drills are recommended for easy charts. Long drills belong at higher levels.
- **Audience:** SM endorses them. KB rates one-handed trills harder than two-handed.
- **Limit:** Better in short sections.
- **Hazards:** A long drill on one pair fatigues one side.
- **Basis:** Galamoth guide, Pattern for Dance wiki, cosmovibe glossary. Partly sourced.

### Jack

- **ID:** `jack`
- **What:** Two or more consecutive notes on the same panel with the same foot or finger. A minijack is two notes.
- **Feel:** On pad, jacks slightly disrupt flow, tire one foot and get boring when repeated. On keyboard they are a core skill and can build tension before a release.
- **Trigger:** A sound that repeats, such as a synth stab or the same drum hit.
- **Difficulty:** Pad: minijacks at mid levels, with DDR players placing jackhammers around level 7. Keyboard: from easy up, scaling fast with speed.
- **Audience:** Core for KB. Pad crowds tolerate short ones.
- **Limit:** Long jacks on pad are tiring and usually uncalled for. Placement must be consistent. osu!mania advises against quarter-snap jacks of three or more notes inside chordstream at Insane.
- **Hazards:** On pad a jack can be misread as a footswitch. The wiki offers a triple or a roll as the gentler substitute.
- **Basis:** Galamoth guide, cosmovibe jack page, Etterna skillsets, osu!mania criteria, Pattern for Dance wiki. Well sourced.

### Gallop

- **ID:** `gallop`
- **What:** Two different panels in quick succession, typically a 16th or 12th apart, like a horse’s rhythm.
- **Feel:** Adds bounce. Fairly hard to time.
- **Trigger:** Dotted or swung figures, grace notes and kick pickups (synthesis for the specific figures).
- **Difficulty:** Mid levels up. 16ths start appearing in DDR around level 5, often as gallops.
- **Limit:** No cap sourced.
- **Hazards:** On 12ths and 24ths, readability depends on note colour.
- **Basis:** Galamoth guide, Pattern for Dance wiki, beatspace blog (low weight). Partly sourced.

### Candle

- **ID:** `candle`
- **What:** One foot travels across the centre between Up and Down, with a step by the other foot between, such as U, L, D. There are four variants.
- **Feel:** The longest foot travel of any three-note pattern. Tiring, and it lowers quality in fast or hard charts.
- **Trigger:** None. A candle is a cost, not a feature (synthesis).
- **Difficulty:** Tolerable when slow or easy.
- **Audience:** SM and ITG-S dislike candles in fast streams.
- **Limit:** Avoid repeated candles in fast streams. No numeric threshold sourced.
- **Hazards:** Candles hide inside stairs and streams. They are found only by simulating foot assignment.
- **Basis:** Galamoth guide, Pattern for Dance wiki. Partly sourced.

### Stream

- **ID:** `stream`
- **What:** Continuous notes at one interval with alternating feet. The wiki counts a stream from one full measure of 8ths or 16ths. Simply Love counts a measure holding 16 notes as a stream measure. A keyboard streamlet is under 16 notes.
- **Feel:** The core of stamina play. Fun when the patterning is comfortable and follows the drums, boring when monotonous.
- **Trigger:** Sustained driving percussion, rolling basslines, choruses and drops.
- **Difficulty:** Hard and Challenge. Official medium charts mostly stay at 8ths.
- **Audience:** ITG-S loves them. DDR and casual players find stream-only charts bland.
- **Limit:** Judges check pacing between streams, and that similar-sounding sections get similar streams.
- **Hazards:** A doublestep inside a stream is a disqualifying flaw. Entries and exits need a clean foot setup.
- **Basis:** ITG guide, Stamina Showcase rules, Galamoth guide, Pattern for Dance wiki, ZiV StepManiaX thread. Well sourced.

### Burst

- **ID:** `burst`
- **What:** A short run of 24ths or 32nds, clearly harder than its surroundings.
- **Feel:** Exciting as an accent.
- **Trigger:** Drum fills, snare rolls and risers (synthesis for the specific triggers).
- **Difficulty:** Hard up.
- **Audience:** ITG-T uses them. ITG-S judges penalize excess.
- **Limit:** Excess 24th bursts are named as a fun-killer. No numeric cap sourced.
- **Hazards:** Entry and exit must keep foot alternation.
- **Basis:** ITG wiki tech notation, Stamina Showcase rules. Partly sourced.

## Flow and foot control

These patterns are about which foot goes where and which way the body faces. They are pad-only: on keyboard a crossover has no meaning and a footswitch is just a minijack.

### Crossover

- **ID:** `crossover`
- **What:** The left foot steps on Right, or the right foot on Left. The classic is L, D, R or L, U, R with alternating feet. ITGmania separates half crossovers (about 45 degrees) from full ones (90 degrees).
- **Feel:** Gives body movement and a dance feel. A sightreading risk: beginners doublestep it.
- **Trigger:** Chorus energy and melodic sweeps. Daiz cites crossovers arriving in a chorus.
- **Difficulty:** DDR players place crossovers around level 9. The Galamoth guide avoids complex crosses for beginners, and uses simple ones on quarter notes from Easy up to add difficulty.
- **Audience:** DDR loves turning flow. ITG-T values it as tech. ITG-S and older SM forums dislike crossover streams at speed.
- **Limit:** Avoid chained crossovers at very high BPM. A crossover into a jump at speed is cited as bad.
- **Hazards:** It must resolve cleanly, so the player never has to guess between crossing and doublestepping. Do not cross straight out of a hold with no transition.
- **Basis:** Galamoth guide, Daiz essay, ZiV difficulty thread, ITGmania tech discussion, Pattern for Dance wiki. Well sourced.

### Crossover sweep

- **ID:** `crossover_sweep`
- **What:** One foot stays anchored on Up or Down while the other swings side to side across it: L, D, R, D, L, D, R with the right foot on Down. The whole body turns back and forth.
- **Feel:** A sustained turning motion. The wiki’s advice is to move the entire body.
- **Trigger:** A swaying or sweeping line (synthesis).
- **Difficulty:** Where crossovers are allowed.
- **Audience:** DDR.
- **Limit:** No cap sourced.
- **Hazards:** Same as crossover. The anchor foot repeats a panel, which reads as a jack under some footing.
- **Basis:** Pattern for Dance wiki. Thin.

### Spin

- **ID:** `spin`
- **What:** Crossovers that continue until the body turns at least 180 degrees, away from the screen. L, D, R, U, L is a full spin.
- **Feel:** Showy and recognizable. Most players doublestep it to keep their balance.
- **Trigger:** A climactic or theatrical moment (synthesis).
- **Difficulty:** Challenge only. The Galamoth guide keeps half-turns out of Hard when a Challenge chart exists.
- **Audience:** DDR nostalgia. ZiV players name excessive spins as a dislike.
- **Limit:** Most songs have none. Those that do use a couple per song. Spins rarely appear in fast songs.
- **Hazards:** Chart authors avoid making players face away from the screen.
- **Basis:** Galamoth guide, DDR Community advanced patterns guide, Pattern for Dance wiki, ZiV best and worst thread, Dance Dance Convolution paper. Well sourced.

### Doublestep

- **ID:** `doublestep`
- **What:** One foot hits two different consecutive panels.
- **Feel:** It interrupts flow and costs energy. Most players do not find it fun.
- **Trigger:** None by default. An intentional doublestep can accent a sound, and the Galamoth guide calls that advanced.
- **Difficulty:** Never at low levels.
- **Audience:** ITG and SM reject unintended ones; this is a rubric item. Official DDR charts use them, and critics call that haphazard.
- **Limit:** Zero unintended. Intentional ones must be marked with a mine or a hold.
- **Hazards:** An unresolved crossover creates a forced doublestep. Parsers often miscount doublesteps as crossovers when holds and mines are not modelled.
- **Basis:** Galamoth guide, TS4 rubric, Stamina Showcase rules, FFR thread, ITGmania discussion 161, Pattern for Dance wiki. Well sourced.

### Footswitch, sideswitch and kickswitch

- **ID:** `footswitch`, `sideswitch`, `kickswitch`
- **What:** A footswitch repeats Up or Down with alternating feet. A sideswitch does the same on Left or Right, usually entered through a crossover. A kickswitch is a doublestep onto the panel the other foot occupies.
- **Feel:** The signature of ITG tech. Critics find footswitches awkward without a bar, and sideswitches harder to read.
- **Trigger:** A repeated sound where the chart wants alternation to continue.
- **Difficulty:** ITG tech, roughly meter 10 to 14, the contest range.
- **Audience:** ITG-T loves them. DDR and casual players find them hard to identify.
- **Limit:** No numeric cap sourced. They must be signalled.
- **Hazards:** Mark the switch with a mine on the panel the second foot must land on. An unmarked repeat reads as a jack.
- **Basis:** ITG wiki tech notation, DDR Community advanced patterns guide, bblum foot-assignment paper, ITG critique essay. Well sourced.

### Bracket

- **ID:** `bracket`
- **What:** Two adjacent panels hit by one foot, heel and toe on a corner, such as L+U.
- **Feel:** Contentious. Tech players enjoy brackets; others find them physically unnatural. The wiki notes not every pad can do it.
- **Trigger:** Fast chord accents inside streams (synthesis).
- **Difficulty:** High ITG tech.
- **Audience:** ITG-T. DDR-style contests exclude ITG elements.
- **Limit:** No cap sourced.
- **Hazards:** L+R and U+D jumps cannot be bracketed. Brackets combined with crossovers or footswitches need a mine or hold signal.
- **Basis:** bblum paper, ITGmania discussion 726, ITG critique essay, Pattern for Dance wiki. Partly sourced.

### Body flow: sway, reversal and mirrored flow

- **ID:** `sway`, `reversal`, `mirrored_flow`
- **What:** The chart controls which way the torso faces. A sway alternates facing with the phrase. A reversal stops the momentum and swings back, such as L, D, L then U, D, R. Mirrored flow reverses facing on the answering phrase: L, D, R, D, L then R, D, L, D, R.
- **Feel:** This is the DDR-side meaning of flow. A turn the music implies and the chart withholds is felt as a disappointment.
- **Trigger:** Vocal phrases, call-and-response and energy rises. Body changes should land where the song changes.
- **Difficulty:** All levels, with more turning at higher levels.
- **Audience:** DDR strongly. ITG-S cares less.
- **Limit:** Escalate gradually: turn per measure first, then within measures.
- **Hazards:** A fast facing flip into a jump is unfun at speed.
- **Basis:** Daiz essay. Partly sourced, and consistent with authors avoiding facing-away patterns.

## Jumps and chords

A jump is two panels at once. On pad it is the main accent tool and the easiest one to overuse. On keyboard, chords are everyday vocabulary.

### Jump

- **ID:** `jump`
- **What:** Two panels hit together. A 4-panel pad has six: L+R, U+D and four corner jumps. A chain-jump keeps one foot on its panel into the next jump. A step-jump puts a single tap between jumps. The wiki calls a jump an air.
- **Feel:** Good for accents. It can easily disrupt a song’s flow or momentum.
- **Trigger:** Louder, more distinct beats: crashes, big kicks and the end of a vocal phrase.
- **Difficulty:** Beginner gets sparse jumps and no corner jumps. Medium gets corner jumps sparingly. DDR players place first corner jumps around level 5 and consecutive jumps around level 6. Hard charts avoid complex step-jumps.
- **Audience:** All pad crowds. DDR players name excessive jumps as a worst-chart trait. KB calls a jump a double.
- **Limit:** An excessive amount can ruin a chart. The wiki advises no steps immediately before or after a jump.
- **Hazards:** A jump that forces the body to flip facing is unfun at speed.
- **Basis:** Galamoth guide, Daiz essay, ZiV difficulty and worst-chart threads, Pattern for Dance wiki. Well sourced.

### Neutral jump

- **ID:** `jump_neutral`
- **What:** L+R, feet on their home sides.
- **Feel:** The most neutral jump. The wiki says it can be used to rest the player.
- **Trigger:** An accent where the chart wants to reset facing (synthesis).
- **Difficulty:** All levels.
- **Audience:** All pad crowds.
- **Hazards:** It cannot be bracketed.
- **Basis:** Pattern for Dance wiki. Thin.

### Pendulum

- **ID:** `pendulum`
- **What:** A neutral jump, then a left-side step or jump, a neutral jump, then a right-side step or jump. The weight swings left and right through the neutral position.
- **Feel:** A rocking, balanced motion.
- **Trigger:** A swinging, alternating accent pattern (synthesis).
- **Difficulty:** Not stated.
- **Audience:** DDR and SM.
- **Limit:** No cap sourced.
- **Hazards:** A U+D jump breaks the pendulum.
- **Basis:** Pattern for Dance wiki. Thin. The name may be that page’s own.

### Cross jump (Sakuya)

- **ID:** `jump_cross`
- **What:** L+R, then U+D, then back to L+R, turning the hips a quarter turn each time.
- **Feel:** A distinctive hip-driven move. Named after a Touhou-themed DDR song that uses it heavily.
- **Trigger:** A repeated strong accent pair (synthesis).
- **Difficulty:** Not stated.
- **Audience:** DDR.
- **Limit:** No cap sourced.
- **Hazards:** Each jump flips facing, which is the motion Daiz calls unfun at speed.
- **Basis:** Pattern for Dance wiki. Thin.

### Diagonal jump

- **ID:** `jump_diagonal`
- **What:** A corner jump followed by the opposite corner: L+D then U+R, or L+U then D+R.
- **Feel:** Looks hard but is a simple jump with a hip turn.
- **Trigger:** Paired accents (synthesis).
- **Difficulty:** From the level where corner jumps are allowed.
- **Audience:** DDR and SM.
- **Limit:** No cap sourced.
- **Basis:** Pattern for Dance wiki. Thin.

### Hand

- **ID:** `hand`
- **What:** Three panels at once. On pad the third is hit by hand, or by one foot bracketing two panels.
- **Feel:** Awkward on pad. The wiki tells charters to avoid hands unless that is the point.
- **Trigger:** Not sourced for pad.
- **Difficulty:** Rare on pad at any level.
- **Audience:** Core for KB. Banned in DDR-style contests.
- **Basis:** Pattern for Dance wiki, ITG Wikipedia article, ZiV contest rules. Well sourced.

### Box (quad)

- **ID:** `quad`
- **What:** All four panels at once.
- **Limit:** The wiki’s advice on pad is not to use it at all.
- **Audience:** KB only.
- **Basis:** Pattern for Dance wiki. Thin.

### Jumpstream, handstream and chordjack

- **ID:** `jumpstream`, `handstream`, `chordjack`
- **What:** Streams mixed with two-note chords, with three-note chords, or built from repeated chords.
- **Feel:** The core of keyboard stamina play.
- **Trigger:** Dense drums plus melody layers. A crash becomes a chord. A jack after a kick chord builds pressure that the snare releases.
- **Difficulty:** Keyboard intermediate and up.
- **Audience:** KB only. Never port keyboard chord density to a pad chart.
- **Limit:** osu!mania caps chords in long chordstreams at Insane.
- **Basis:** Etterna skillsets and course thread, StrategyWiki terminology, cosmovibe connotation and jack pages, osu!mania criteria. Well sourced.

## Holds, rolls and mines

Holds express sustained sound and control how the body pivots. Mines are punctuation for some crowds and signals for others.

### Hold (freeze)

- **ID:** `hold`
- **What:** A panel held down for a duration, often while the other foot keeps stepping. StepMania allows a small release margin.
- **Feel:** Emphasizes a sustained sound and lets the body pivot around the held foot.
- **Trigger:** Sustained notes, held vocal vowels, pads, and quieter or somber sections.
- **Difficulty:** All levels. Beginners get few steps during long holds. DDR players note interesting freeze patterns around level 7.
- **Audience:** All crowds, when it matches the music.
- **Limit:** Do not hold on every sustained sound. Daiz praises repeated taps in place of a freeze on a held word, to accent the break before a chorus.
- **Hazards:** Taps during a hold must be playable by the free foot, and can force crossovers. Plan the exit so it does not lead straight into a crossover. Balance which foot holds across the song, so one leg is not fatigued.
- **Basis:** Galamoth guide, Daiz essay, ZiV difficulty thread, Pattern for Dance wiki. Well sourced.

### Fake hold

- **ID:** `hold_fake`
- **What:** A hold so short that a plain tap clears it. Its purpose is visual.
- **Trigger:** A slightly lengthened note that is too short for a real hold (synthesis).
- **Basis:** Pattern for Dance wiki. Thin.

### Rail

- **ID:** `rail`
- **What:** A very long hold, long enough to step other notes, holds or rails against it.
- **Feel:** Rests the player without leaving an awkward silence.
- **Trigger:** A long pad or drone. The end of a song that fades out.
- **Difficulty:** All levels.
- **Hazards:** As for hold. One foot is pinned for the whole span.
- **Basis:** Pattern for Dance wiki. Thin. The name may be that page’s own.

### Tricky rail

- **ID:** `rail_tricky`
- **What:** A rail that forces the wrong foot onto a side panel, so the player must rotate, switch feet on the held panel, or cross over.
- **Limit:** The wiki says not to use it unless forcing a tricky move is the point.
- **Audience:** Tech-minded players only.
- **Basis:** Pattern for Dance wiki. Thin.

### Roll

- **ID:** `roll`
- **What:** A hold that must be tapped repeatedly to stay alive. It needs no exact rhythm.
- **Feel:** The midpoint between a hold and a jack: easier than a jack, and it gives no rest.
- **Trigger:** Drum rolls, tremolo and buzzing synths (synthesis).
- **Difficulty:** ITG mid to high.
- **Audience:** ITG accepts them. DDR-style contests ban them.
- **Limit:** Not sourced.
- **Basis:** ITG series Wikipedia article, ZiV contest rules, Pattern for Dance wiki. Thin.

### Mine

- **ID:** `mine`
- **What:** An anti-note that punishes a foot standing or holding on its panel.
- **Feel:** A strong psychological pull, and easily abused. ITG2-era players were split on mines appearing in nearly every expert chart.
- **Trigger:** On keyboard: abrupt stops, silences, instrument cut-offs, staccato hits and sounds dropping out. On pad tech: a signal for a footswitch, a doublestep or a bracket.
- **Difficulty:** Signals at tech levels. Avoid at beginner levels (synthesis).
- **Audience:** ITG-T as cues. KB as musical punctuation. DDR and casual players are mixed.
- **Limit:** Use in moderation. Do not place a mine so close to a note that it forces an absurdly quick lift.
- **Hazards:** Mine dodging is its own tech skill, separate from signal mines.
- **Basis:** cosmovibe mines page, ITG wiki tech notation, DDR Freak thread, Galamoth guide. Well sourced.

### Lifts, fakes and attacks

- **ID:** `lift`, `fake`, `attack`
- **What:** Notes scored on release, notes that must not be hit, and forced modifiers.
- **Limit:** Rarely used in casual play. Technical Showcase 4 allows them but does not recommend them. Off by default.
- **Basis:** StepMania forum thread, TS4 rubric. Thin.

## Rhythm and timing

These rules cover where notes fall in time, as opposed to which panel they land on.

### Quantization and simplification

- **ID:** `simplify`
- **What:** Placing notes on a simpler grid than the audio: 8ths in place of 16ths, or 16th triples in place of a full 16th run.
- **Feel:** Keeps lower difficulties fair. Judges accept rhythms that are consistently truncated for comfort.
- **Trigger:** A dense passage charted at a low difficulty.
- **Difficulty:** Beginner to Hard especially.
- **Limit:** It must be consistent: the same figure simplified the same way each time. osu!mania allows simplification when exact transcription would be unplayable, inconsistent, or a difficulty spike.
- **Basis:** Galamoth guide, TS4 rubric, osu!mania criteria. Well sourced.

### Syncopation

- **ID:** `syncopation`
- **What:** Stepping off-beat accents that are in the music. The Galamoth guide also uses the word for adding steps where no sound is.
- **Feel:** Creates groove when it mirrors the music. It is artificial difficulty when it does not.
- **Trigger:** Funk and hip-hop off-beat accents. The keyboard guide says to capture the groove by keeping the syncopated feel.
- **Difficulty:** Mid levels up for 16th syncopation.
- **Limit:** Never add syncopation purely for difficulty.
- **Hazards:** Defaulting to the percussion layer because it is the most obvious kills the groove.
- **Basis:** Galamoth guide, cosmovibe groove page. Partly sourced.

### Triplets and swing

- **ID:** `swing`
- **What:** 12ths and 24ths represent triplets, compound meter and fast swing. Note colour shows the snap, and schemes vary by noteskin.
- **Feel:** Readability depends on colour. Odd snaps can signal a different layer.
- **Trigger:** Swung hi-hats, shuffle, 6/8 time and triplet fills.
- **Difficulty:** 12ths from mid-level DDR. 24th runs at top levels.
- **Limit:** No numeric cap sourced. osu! says to snap swing to sixths or twelfths.
- **Hazards:** Do not mix straight and swung snaps inside one figure without a musical cause (synthesis).
- **Basis:** ITG wiki note values, cosmovibe colour page, osu!mania criteria, beatspace blog. Partly sourced.

### Stops, BPM changes and scroll gimmicks

- **ID:** `gimmick`
- **What:** Timing data that pauses the scroll or changes its speed.
- **Feel:** Divisive. Supporters say they mark real changes in the music, and players came to love stops that land on strong notes. Opponents call anything that needs memorizing a gimmick.
- **Trigger:** A real musical stop or break, or a real change of tempo or energy. When the speed changes, the chart’s style should change too.
- **Difficulty:** Never at Beginner (synthesis).
- **Audience:** DDR accepts them as identity. A niche ITG scene loves them. KB and ITG-S often dislike them. SM asks for no annoying gimmicks.
- **Limit:** A speed change with no change in mood or energy is the named bad case.
- **Hazards:** Many stops can drift sync on older engines.
- **Basis:** Daiz essay, FFR gimmick thread, ITG wiki gimmicks page, Steam discussion, ZiV thread. Well sourced.

The polisher does not create gimmicks. This entry is here for measurement and for charts that already contain them.

## Structure and form

These rules work at the level of sections and the whole song. They are where a clean but bland chart most often falls short.

### Section consistency

- **ID:** `consistency`
- **What:** Sections that sound alike get like treatment: the same rhythm source, with jumps and holds in the same relative places.
- **Feel:** Familiarity, readability and a sense of intent.
- **Trigger:** The song’s own form: a second verse matches the first, a second chorus matches the first.
- **Audience:** SM guide and ITG-S judges both ask for it.
- **Hazards:** Pure copy and paste conflicts with variation on repeats. Keep rhythm and density the same and vary panels modestly (synthesis).
- **Basis:** Galamoth guide, Stamina Showcase rules. One open-source generator’s README admits it cannot repeat a motif deliberately. Well sourced.

### Variation on repeats

- **ID:** `variation`
- **What:** Changing how a repeated melody is charted across its appearances.
- **Feel:** Prevents boredom. A DDR chart is praised for switching patterns every few measures in ways that make sense.
- **Trigger:** The third repetition of a hook, and the final chorus.
- **Limit:** Using the same chart for a melody that occurs three times is a poor idea. One approach: simpler the first time, exact the second, a less obvious layer the third.
- **Audience:** DDR veterans.
- **Basis:** Daiz essay, ZiV best and worst thread. Partly sourced.

### Rest (silence, break)

- **ID:** `rest`
- **What:** Empty beats where the music is empty or low.
- **Feel:** A positive design element. It adds a dramatic pause or a respite. Veterans are infuriated by charters who never leave a few beats without an arrow.
- **Trigger:** Vocal pauses, breakdowns and silences. The wiki suggests one before or after a stream.
- **Limit:** Rests must be musical. Stamina judges penalize significant gaps between streams or a long wait before the first one. osu!mania allows breaks only where the music is very calm or silent.
- **Basis:** Daiz essay, Stamina Showcase rules, osu!mania criteria, Pattern for Dance wiki. Well sourced.

### Waves, recovery and the final run

- **ID:** `waves`
- **What:** Alternating harder and easier blocks, a recovery stretch before the climax, and the hardest section last.
- **Feel:** Gives breathers and a game-like arc. More body movement raises difficulty without changing the rhythm.
- **Trigger:** Builds, drops and the final chorus.
- **Limit:** No unjustified difficulty spikes. Difficulty should track the song’s intensity, and patterning should reflect the build-up.
- **Basis:** Daiz essay, osu!mania criteria, Stamina Showcase rules. Well sourced.

### Layer choice

- **ID:** `layer`
- **What:** Choosing which sound the steps follow: vocals, melody, percussion or bass. Layering adds a second instrument on top.
- **Feel:** Unexplained switching makes a chart hard to follow.
- **Trigger:** The most prominent sound. Easy charts follow one layer, such as vocals, and skip the gaps.
- **Limit:** Decide where the layer changes, let patterns breathe, and do not default to percussion. Stamina judges point streams at the drums.
- **Basis:** Galamoth guide, cosmovibe layering and groove pages, itch.io comment (low weight). Partly sourced.

### Accents and consistent mapping

- **ID:** `accent`
- **What:** An extra note or jump on a big downbeat, and a fixed mapping from a sound to a pattern, so players learn it.
- **Trigger:** Cymbal crashes, impacts and phrase starts.
- **Limit:** Apply each mapping consistently within a chart.
- **Basis:** cosmovibe connotation page, Galamoth guide. Partly sourced.

### Pitch relevance

- **ID:** `pitch`
- **What:** Columns follow the melodic contour. On pad the analogue is the direction of stairs and sweeps.
- **Feel:** Makes patterns more fun. It is a means, not an end, and gives way where flow needs it.
- **Audience:** KB natively. The pad use is synthesis.
- **Basis:** cosmovibe pitch relevance page. Partly sourced.

### Genre notes

Genre guidance is thin. What was found:

- **Dance and EDM:** recommended as the easiest genre to step well, at roughly 120 to 180 BPM. Slow songs easily feel boring.
- **Funk and hip-hop:** keep the syncopation, and do not default to percussion.
- **Fast boss songs:** use a wave structure.
- **Ballads and slow sections:** holds and quarter notes at lower density.
- **Not found:** rock, trance, happy hardcore, swing and jazz.

Basis: Galamoth guide, cosmovibe groove page, Daiz essay. Thin.

## Difficulty scaling

What a chart may contain depends on its difficulty slot. The slot rules below come from the Galamoth guide.

| Slot | Note values | Patterns | Jumps |
| --- | --- | --- | --- |
| Beginner | Quarter notes only, about two per measure, sometimes three or four | Mostly Left and Right. No doublesteps | Sparse. No corner jumps |
| Easy | Quarter notes, 8ths sparingly | Complex patterns only at quarter-note speed | No corner jumps |
| Medium | Quarter notes and 8ths, 16ths sparingly and with care | Basic patterns | Corner jumps sparingly |
| Hard, when a Challenge chart exists | Quarters, 8ths and 16ths | Easier patterns than Challenge in equally dense parts. No half-turns, odd crosses or complex step-jumps | Free |
| Challenge | Anything | Anything | Free |

### DDR level landmarks

Players on ZiV describe where features first show up on the DDR scale.

| DDR level | Feature |
| --- | --- |
| 5 | Corner jumps. 16ths begin, often as gallops |
| 6 | Consecutive jumps and 8th runs |
| 7 | Jackhammers and interesting freeze patterns |
| 9 | Crossovers |
| 10 | Interesting rhythms |
| 13 | Clusters of 16ths |

### Other scaling rules

- A folk conversion puts an ITG rating at roughly the DDR rating minus 5. It is rough.
- When a dense passage is simplified for a lower slot, simplify the same figure the same way every time.
- Each keyboard mode needs its own difficulty spread.
- Mini-drills, triples and holds with few taps under them are the recommended tools at low slots.

Basis: Galamoth guide, ZiV difficulty thread, Japanese DDR-side guide, osu!mania criteria, beatspace blog (low weight). Well sourced for the slot rules; the level landmarks are player folklore.

## Musical trigger table

This table reads the Bible from the song’s side: for each kind of musical moment, the patterns charters and judges pair with it.

| Musical moment | Pattern | IDs | Audience | Basis |
| --- | --- | --- | --- | --- |
| Crash, big downbeat, phrase start | Jump on pad, two or three note chord on keyboard | `jump`, `accent` | All | Galamoth, cosmovibe connotation |
| End of a vocal phrase | Jump on the last word | `jump` | DDR, SM | Daiz |
| Held vocal or sustained synth | Hold, with light taps for the other foot | `hold` | All | Galamoth, Daiz |
| Held word just before a chorus | Repeated taps in place of a hold, to accent the break | `step` | DDR | Daiz |
| Long pad, drone or fade-out ending | Very long hold | `rail` | SM | Wiki |
| Repeated identical hit | Jack or minijack, short on pad | `jack` | All, KB most | Galamoth, cosmovibe jack |
| Repeated hit where alternation should continue | Footswitch with a mine signal | `footswitch` | ITG-T | ITG wiki |
| Two alternating sounds | Drill or trill | `drill` | All | Galamoth |
| Three-note figure | Triple | `triple` | DDR, SM | Wiki |
| Dotted figure or pickup | Gallop | `gallop` | DDR, SM | Galamoth, wiki; figures are synthesis |
| Driving hats or drums in a chorus or drop | Stream, with more turning or tech on later repeats | `stream` | ITG-S, ITG-T | Stamina Showcase, Daiz |
| Drum fill or riser | Burst of 24ths or 32nds, sparingly | `burst` | ITG-T | ITG wiki, Stamina Showcase |
| Drum roll or tremolo | Roll | `roll` | ITG | Synthesis |
| Swing, shuffle or 6/8 | 12th and 24th snaps, used consistently | `swing` | All | ITG wiki, osu!mania |
| Funk or syncopated groove | Off-beat steps that keep the syncopation | `syncopation` | All | cosmovibe groove |
| Vocal call-and-response | Mirrored flow: face one way, then the other | `mirrored_flow` | DDR | Daiz |
| Phrase boundary | Change of facing | `sway` | DDR | Daiz |
| Chorus arriving | Crossovers and more body movement | `crossover` | DDR | Daiz |
| Silence or the music stopping | Rest | `rest` | All | Daiz, wiki |
| Before or after a stream | Rest | `rest` | All | Wiki |
| Abrupt cut-off or staccato hit | Mine after the note | `mine` | KB | cosmovibe mines |
| Quiet or somber section | Quarter notes and holds at lower density | `hold`, `waves` | DDR | Daiz |
| Second occurrence of a section | Same rhythm treatment as the first | `consistency` | All | Galamoth, Stamina Showcase |
| Third occurrence of a hook | A varied rhythm or a different layer | `variation` | DDR | Daiz |
| Build | Rising density or movement | `waves` | All | Stamina Showcase |
| Climax or final chorus | The hardest section, placed after a recovery | `waves` | DDR | Daiz |
| Melodic run up or down | Stairs or a sweep in that direction | `staircase`, `pitch` | KB; pad is synthesis | cosmovibe pitch |
| A point where the chart should reset facing | Neutral jump | `jump_neutral` | Pad | Wiki; trigger is synthesis |

## Anti-patterns

These are the things judges and players name when they call a chart bad. Each is a check the polisher must pass, not only a thing to avoid adding.

| ID | Anti-pattern | Who objects | Basis |
| --- | --- | --- | --- |
| `anti_doublestep` | Unintended doublesteps and crossovers that do not resolve | ITG, SM; a rubric-level fault | TS4 rubric, Stamina Showcase, Galamoth |
| `anti_ambiguity` | Footing the player has to guess. Tech that is not signalled with a mine or hold | ITG, SM | Galamoth, bblum paper |
| `anti_overstep` | Notes with no sound behind them | KB, all | osu!mania criteria, TV Tropes summary (low weight) |
| `anti_no_rest` | Never leaving a few beats empty | DDR | Daiz |
| `anti_layer_hop` | Switching the followed instrument at random. Quarter notes with no real rhythm | All | itch.io comment, ZiV worst-chart thread |
| `anti_excess` | Too many jumps, spins or bursts | DDR, ITG-S | ZiV worst-chart thread, Stamina Showcase |
| `anti_gimmick` | Stops and speed changes with no musical reason | All | Daiz |
| `anti_spike` | A difficulty spike the song does not justify | KB, all | osu!mania criteria |
| `anti_long_jack` | Long jacks on pad | Pad crowds | Galamoth |
| `anti_same_thrice` | The same chart for a melody that occurs three times | DDR | Daiz |
| `anti_candle_stream` | Repeated candles in fast streams | SM, ITG-S | Galamoth |
| `anti_jump_neighbours` | Steps crowded right before and after a jump | SM | Wiki |
| `anti_fake_difficulty` | Syncopation or density added only to make a chart harder | SM | Galamoth |
| `anti_dump` | Maximum density with no regard for playability | SM, KB | TV Tropes summary (low weight) |

### How players describe auto-generated charts

These are the complaints to design against, since the polisher exists to answer them.

- The steps have no relation to the music.
- The chart is far too basic.
- It spams notes that are off sync.
- Nothing in it is enjoyable on pad.
- One open-source generator’s own README says its pattern model has no sense of phrase or section and cannot repeat a motif on purpose.
- ZiV contests ban auto-generated steps outright.

Basis: StepMania forum thread, ZiV thread 12165, StepMania GitHub issue 682, stepgen README, ZiV contest rules. Partly sourced; some quotes came from search snippets and should be re-verified by hand.

### Words players use, and what they seem to measure

| Word | Seems to mean | Possible measure |
| --- | --- | --- |
| Flow | Alternation without forced doublesteps. On the DDR side, also facing changes that match phrases | Unintended doublestep count; facing changes per phrase |
| Readable, sightreadable | One obvious footing, tech signalled, consistent snaps | Ambiguous-footing count; unmarked tech count |
| Follows the music | Notes line up with audible onsets; heavy patterns sit at musical peaks | Onset alignment; density against energy |
| Consistent | Similar sections get similar treatment | Rhythm similarity across repeats |
| Pacing, breathers | Rests placed musically, no long dead stretches | Rest alignment with silence; gap lengths |
| Bland | Stream-only or stairs-only, few memorable moments | Low pattern entropy; few accents |
| Boring, too basic | Low variety, no relation to music | Repeated n-grams; low onset alignment |
| Fake difficulty | Hardness that does not come from the song | Density above energy; syncopation with no onset |

The measures in the last column are synthesis.

## Measurement signals

The community already counts and scores charts in ways a program can copy. These give the Bible its measurable side.

### Counting thresholds found in sources

| Pattern | Counts from | Source |
| --- | --- | --- |
| Drill | 5 consecutive alternating notes, typically 16ths | Wiki |
| Stream | 1 full measure of 8ths or 16ths | Wiki |
| Stream measure | A measure holding 16 notes | Simply Love |
| Streamlet (keyboard) | Under 16 notes | cosmovibe glossary |
| Jack | 2 or more notes on one panel | Wiki |
| Minijack | Exactly 2 | ITG wiki |
| Spin | Body turned at least 180 degrees | Wiki |
| Spins per song | None in most songs, a couple in those that have them | Wiki |

### Contest rubrics

| Contest | Crowd | Categories and points |
| --- | --- | --- |
| Technical Showcase 4 | ITG-T | Mechanics and structure 10, flow and patterning 30, artistic direction and musical justification 30, ingenuity 30. Five judges, lowest dropped. Target meter 10 to 14 |
| Stamina Showcase 3 | ITG-S | Patterning 25, chart presentation 15, value 10, plus small bias and miscellaneous adjustments. Four judges, lowest dropped, entries anonymized |
| ZiV contests | SM, DDR | Peer voting. Auto-generated steps banned. Pad charts only, arcade length. The 2020 freestyle showcase bans rolls, hands, fakes and scroll tricks |

Stamina Showcase patterning is judged on consistency, creativity, fun, musical justification, progression and uniqueness. Presentation adds correctness, replayability, pacing and professionalism.

### Counters that already exist in tools

- **ITGmania tech counts:** crossovers split into half and full, footswitches split into up and down, sideswitches, jacks, brackets and doublesteps. They come from a foot-assignment algorithm. Its known weakness is holds and mines, where doublesteps get counted as crossovers.
- **Simply Love:** a density graph, and a stream breakdown that lists stream and break measures and the share of the chart that is stream.
- **Etterna:** seven skillset ratings: stream, jumpstream, handstream, stamina, jackspeed, chordjack and technical.
- **Tech notation tags:** the ITG community’s own shorthand for what a chart contains, such as DS, XO, FS, SS, BR, JA, BU and STR.
- **osu!mania ranking criteria:** every note should match a sound, no unjustified spikes, and per-difficulty limits on chords and jacks.

### Proposed Bible metrics

These are synthesis, built from the sources above. None is a community standard.

| Metric | Reads | Target direction |
| --- | --- | --- |
| Unintended doublesteps | Foot model | Zero |
| Ambiguous footings | Foot model | Down |
| Tech counts per 100 notes, by type | Pattern detectors | Inside the profile’s band |
| Onset alignment rate | Notes against onsets | Up |
| Density against energy, per section | Density and energy curves | Correlation up |
| Rest alignment | Notes against silences | Up |
| Repeated-section rhythm similarity | Rhythm signatures | Up |
| Repeated-section panel variation | Pattern n-grams | Moderate, not zero |
| Pattern n-gram entropy | Pattern detectors | Up, to a cap |
| Jumps on accents versus off accents | Jumps against accent cues | Up |
| Facing changes on phrase boundaries | Facing track against phrases | Up for DDR |
| Burst, spin and candle counts | Pattern detectors | Inside budget |
| Hold foot balance | Foot model | Near even |

A metric only earns its place once it agrees with blind player preference. Until then these are instruments, not grades.

## Open questions and gaps

This version has known holes. The biggest is that almost no numeric limit is sourced.

### Conflicts between sources

- **Staircases.** The Galamoth guide treats stairs as a basic, fun pattern. The Pattern for Dance wiki tells charters to avoid full staircases. The difference traces to the footing model, but which one casual players use is not settled.
- **Doublesteps in DDR-style charts.** Official charts contain them and critics object. Whether a DDR profile should ever add one is open.
- **Mines.** Players disagree on whether mines belong in every expert chart.

### Unsourced limits

No source gave a number for any of these. They need chart data or play testing.

- Maximum consecutive crossovers, by tempo
- Jump share per section, by difficulty
- Burst frequency
- Candle tolerance in streams, by tempo
- Jack length on pad, by tempo
- How long a rest may run before it reads as a dead stretch
- Minimum sustain length that deserves a hold

### Unverified items

- The names air, pendulum, rail and tricky rail appear only on the wiki page. They may be that editor’s own labels.
- The wiki shows a jump it says to avoid, but the image did not survive in the saved copy.
- Triggers marked synthesis throughout are guesses that fit the pattern, not things a source said.
- Some forum quotes came from search snippets or mirrors and were not read in full.

### Where to search next

- [ ] Reddit: r/Stepmania, r/DanceDanceRevolution and r/ITG were not fetchable. Search for what makes a good chart, candles in streams, doublesteps in DDR charts, and reactions to auto-generated charts.
- [ ] ZiV threads to read by hand: 11190 (worst chart tournament), 12165 (autogen), 10614 (doubles principles), 9976 (difficulty descriptions), 492 (best and worst), 7374, 11632.
- [ ] Per-chart judge comments from the Technical Showcase and Stamina Showcase results pages.
- [ ] The Terminology Guide that accompanies the Galamoth guide.
- [ ] The DDR Community basic patterns article that the wiki page credits.
- [ ] The Club Fantastic podcast episode on charting philosophy.
- [ ] The rest of the cosmovibe guide: purpose, counterpoint and colour pages.
- [ ] Genre-specific charting advice for rock, trance, happy hardcore, swing and jazz.
- [ ] Stamina-community norms for candle-free streams and box patterns.
- [ ] A direct pad-versus-keyboard discussion of jacks and footswitches.
- [ ] ZiV thread 11287 on DDR step data, for real distributions behind the unsourced limits.
- [ ] The StepForge issue tracker’s own chart reports, as a direct complaint source.

## Sources

These were collected by one research pass on 2026-12-16. The wiki page was read from a saved copy. Short names on the left are the ones used in the entries.

### Guides and essays

| Short name | Link |
| --- | --- |
| Galamoth guide | [Beginner’s guide to stepping](https://docs.google.com/document/u/0/d/1Yb9hiewZFs27F3mB6V3reiRBA3E00zb_xfjGVcsnYhg/mobilebasic) |
| Daiz essay | [ZiV thread 5011](https://zenius-i-vanisher.com/v5.2/thread?threadid=5011) |
| Pattern for Dance wiki | [StepMania Wiki: Pattern for Dance](https://stepmania.fandom.com/wiki/Pattern_for_Dance) |
| DDR Community basic patterns | [Basic patterns that you need to know](https://ddrcommunity.com/basic-patterns-that-you-need-to-know/), credited by the wiki page and not yet read |
| DDR Community advanced patterns guide | [Advanced patterns guide](https://ddrcommunity.com/advanced-patterns-guide/) |
| ITG guide | [emkooz ITG guide](https://emkooz.github.io/itg-guide/) |
| ITG wiki tech notation | [Tech notation](https://itgwiki.dominick.cc/en/playstyles/tech/notation) |
| ITG wiki note values | [Note values](https://itgwiki.dominick.cc/en/game-mechanics/note-values) |
| ITG wiki gimmicks page | [Gimmicks](https://itgwiki.dominick.cc/en/packs-and-simfiles/gimmicks) |
| ITG critique essay | [In The Groove was a mistake](https://scriptkitty.horse/itg_sucks.html) |
| Japanese DDR-side guide | [note.com article](https://note.com/iuyoka/n/n651e0fed4b32?hl=en) |
| cosmovibe guide | [Glossary](https://www.cosmovibe.com/ncguide/glossary.html), [jack](https://www.cosmovibe.com/ncguide/jack.html), [mines](https://www.cosmovibe.com/ncguide/mines.html), [groove](http://cosmovibe.com/ncguide/groove.html), [layering](https://www.cosmovibe.com/ncguide/layering.html), [connotation](https://www.cosmovibe.com/ncguide/connotation.html), [pitch relevance](http://www.cosmovibe.com/ncguide/pr.html), [colour](https://www.cosmovibe.com/ncguide/color.html) |
| StrategyWiki terminology | [StepMania terminology](https://strategywiki.org/wiki/StepMania/Terminology) |
| beatspace blog | [How to play DDR](https://beatspace.wordpress.com/how-to-play-ddr/) |

### Rubrics, rules and criteria

| Short name | Link |
| --- | --- |
| TS4 rubric | [Technical Showcase 4 guidelines](https://xrgtmx.github.io/Technical-Showcase-4/guidelines.html) |
| Stamina Showcase rules | [Stamina Showcase rules](https://staminanation.com/stamina-showcase-2020/rules) |
| ZiV contest rules | [Thread 11612](https://zenius-i-vanisher.com/v5.2/thread?threadid=11612&page=1), [thread 10760](https://zenius-i-vanisher.com/v5.2/thread?threadid=10760), [thread 12063](https://zenius-i-vanisher.com/v5.2/thread?threadid=12063) |
| osu!mania criteria | [Ranking criteria](https://osu.ppy.sh/wiki/en/Ranking_criteria/osu%21mania) |

### Tools and technical references

| Short name | Link |
| --- | --- |
| bblum paper | [ITG foot-assignment paper](http://www.contrib.andrew.cmu.edu/~bblum/itg3.pdf) |
| ITGmania discussions | [Discussion 726](https://github.com/itgmania/itgmania/discussions/726), [discussion 161](https://github.com/itgmania/itgmania/discussions/161) |
| Simply Love | [Release notes](https://github.com/Simply-Love/Simply-Love-SM5/releases/tag/5.0.0), [stream breakdown article](https://planetbanatt.net/articles/itsa17.html) |
| Etterna skillsets | [Skillset list](https://docs.rs/etterna/latest/etterna/enum.Skillset8.html), [course thread](https://community.etternaonline.com/t/dan-signicials-courses-etterna-release/3157) |
| Dance Dance Convolution paper | [ICML 2017 paper](https://cseweb.ucsd.edu/~jmcauley/pdfs/icml17.pdf) |
| stepgen README | [stepgen](https://github.com/Inggo/stepgen) |
| StepMania GitHub issue 682 | [Issue 682](https://github.com/stepmania/stepmania/issues/682) |
| ITG Wikipedia articles | [Game](<https://en.wikipedia.org/wiki/In_the_Groove_(video_game)>), [series](<https://en.wikipedia.org/wiki/In_the_Groove_(series)>) |

### Forum threads and comments

| Short name | Link |
| --- | --- |
| ZiV difficulty thread | [Thread 9976](https://zenius-i-vanisher.com/v5.2/thread?threadid=9976) |
| ZiV worst-chart thread | [Thread 11190](https://zenius-i-vanisher.com/v5.2/thread?threadid=11190) |
| ZiV best and worst thread | [Thread 492](https://zenius-i-vanisher.com/v5.2/thread?page=1&threadid=492) |
| ZiV StepManiaX thread | [Thread 8319, page 33](https://zenius-i-vanisher.com/v5.2/thread?threadid=8319&page=33) |
| ZiV thread 12165 | [Autogen thread](https://zenius-i-vanisher.com/v5.2/thread?threadid=12165&page=0) |
| ZiV thread 7374 | [Thread 7374](https://zenius-i-vanisher.com/v5.2/thread?threadid=7374) |
| ZiV step data thread | [Thread 11287](https://zenius-i-vanisher.com/v5.2/thread?threadid=11287) |
| FFR thread | [Doublestep thread](https://www.flashflashrevolution.com/vbz/showthread.php?t=107220) |
| FFR gimmick thread | [Gimmick thread](https://www.flashflashrevolution.com/vbz/showthread.php?t=129648) |
| DDR Freak thread | [Mines thread](http://www.ddrfreak.com/phpBB2/viewtopic.php?p=8398735&sid=116cdd99d6d413ea13c5d7f1a017531e) |
| Steam discussion | [Speed-change complaints](https://steamcommunity.com/app/340960/discussions/0/487876568226885765/) |
| StepMania forum threads | [Lifts and fakes](https://stepmania.com/forums/general-stepmania/show/4518), [autogen](https://stepmania.com/forums/songs/show/1814) |
| itch.io comment | [Comment](https://itch.io/post/13237833) |
| TV Tropes summary | [StepMania page](https://tvtropes.org/pmwiki/pmwiki.php/VideoGame/StepMania) |

StepMania GitHub issue 172, cited for the pad-versus-keyboard remark, was named in the research pass without a link.
