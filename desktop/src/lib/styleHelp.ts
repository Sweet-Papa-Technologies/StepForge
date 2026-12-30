/** What the style presets and sliders do, in plain words. The keys are the
 *  engine's (`neural-status` lists them); the numbers behind each preset and the
 *  difficulties a trait is allowed on are in its `conditioning.py` and
 *  `grammar.BUDGETS`. One this table does not know is shown without a text. */
export const LET_MODEL_DECIDE = "Picks a style from the song itself.";

export const PRESET_HELP: Record<string, string> = {
  casual_flow: "Relaxed pace with some jumps and holds, few streams and light crossovers.",
  itg_stamina: "Long runs with few jumps or holds. Built for endurance.",
  tech_footswitch:
    "Technical footwork: crossovers, footswitches and repeated arrows, where the difficulty allows them.",
  jumpstream: "Fast runs with lots of jumps mixed in.",
};

export const SLIDER_HELP: Record<string, string> = {
  nps: "How busy the chart is. Higher means more steps.",
  stream_share: "How much of the chart is runs of 16th notes. High values produce stamina-grade 16th runs.",
  jump_share: "Two arrows at once. Lower this for less impact on your legs.",
  hold_share: "Arrows you keep your foot on.",
  crossover_share: "Steps where one foot crosses in front of or behind the other. Medium and above.",
  jack_share: "The same arrow two or more times in a row with the same foot. Medium and above.",
  footswitch_share: "The same arrow twice, switching feet. Hard and Challenge only.",
  mine_share: "Arrows to avoid stepping on. Hard and Challenge only.",
};

/** A warning for a slider set at least this high. Streams: from 45% up the
 *  engine writes Hard and Challenge in Stream mode (STREAM_ROUTE_MIN_SHARE). */
export const SLIDER_WARNING: Record<string, { from: number; note: string }> = {
  stream_share: {
    from: 0.45,
    note: "From 45% up, Hard and Challenge are written as long 16th-note runs with real breaks: stamina-grade charts.",
  },
};
