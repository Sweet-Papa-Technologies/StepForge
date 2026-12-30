import type { PolishSummary, Settings } from "./types";

/**
 * The chart model, and the polish stage that is the difference between the two.
 *
 * StepForge Flow v1.9 is the Flow v1.6 model followed by the StepForge
 * Polisher: after a StepMania generation the engine runs the polisher over the
 * song folder it has just written. It listens to the song again and edits the
 * charts to follow it more closely; the chart as generated is kept in
 * `polisher/base` beside a report of every change. Flow v1.6 ("Classic") is the
 * model's chart exactly as it wrote it. The engine stamps each chart with the
 * release that made it (`stepforge --chart-model`), so the two can be told
 * apart on the song wheel.
 *
 * These are the choices the Generate screen offers. The keys are the engine's
 * own (`--chart-model`, `--polish-profile`, `--polish-stems`,
 * `--polish-notes`); the Rust side checks them again before anything runs.
 */
export const CHART_MODELS = [
  {
    key: "flow-v1.9",
    label: "Flow v1.9",
    name: "StepForge Flow v1.9",
    polish: true,
    hint: "The Flow v1.6 model, then the StepForge Polisher: it listens to the song again and edits the charts to follow it more closely.",
  },
  {
    key: "flow-v1.6",
    label: "Flow v1.6 — Classic",
    name: "StepForge Flow v1.6",
    polish: false,
    hint: "The model's chart exactly as it writes it. The Polisher does not run.",
  },
] as const;
export type ChartModel = (typeof CHART_MODELS)[number]["key"];

/** The saved model, or the default (Flow v1.9) for anything else: a blank, a
 *  settings file from before the choice existed, a model this version lacks. */
export function chartModelOf(raw: unknown): (typeof CHART_MODELS)[number] {
  return CHART_MODELS.find((m) => m.key === raw) ?? CHART_MODELS[0];
}

export function chartModel(raw: unknown): ChartModel {
  return chartModelOf(raw).key;
}

/** Does the saved model polish its charts? */
export function polishes(s: Pick<Settings, "chartModel">): boolean {
  return chartModelOf(s.chartModel).polish;
}

/** What each profile asks for is in the engine's `polisher/data/profiles`. */
export const POLISH_PROFILES = [
  {
    key: "sm_casual",
    label: "Casual",
    hint: "Comfortable to play. Simple crossovers only, no technical patterns.",
  },
  {
    key: "ddr",
    label: "DDR",
    hint: "More turning and body movement, with crossovers that suit the level.",
  },
  {
    key: "itg_tech",
    label: "ITG tech",
    hint: "Rolls and technical footwork, plus streams on Hard and above.",
  },
  {
    key: "itg_stamina",
    label: "ITG stamina",
    hint: "Built around streams on Hard and above, with steady footwork at speed.",
  },
  {
    key: "keyboard",
    label: "Keyboard",
    hint: "For playing with your hands: chords, jumpstreams and jacks.",
  },
] as const;
export type PolishProfile = (typeof POLISH_PROFILES)[number]["key"];

/** What the polisher listens with. Only the first needs nothing installed:
 *  the model backends are optional packages in the engine's Python. */
export const POLISH_BACKENDS = [
  {
    key: "dsp",
    label: "DSP only",
    stems: "off",
    notes: "off",
    hint: "Signal analysis on this computer. Nothing extra to install.",
  },
  {
    key: "stems",
    label: "Stems",
    stems: "demucs",
    notes: "off",
    hint: "Separates the song into drums, bass, vocals and the rest first. Slower, and needs Demucs installed in the engine's Python.",
  },
  {
    key: "stems_notes",
    label: "Stems + notes",
    stems: "demucs",
    notes: "basic_pitch",
    hint: "Also transcribes the notes each part plays. Slowest, and needs Demucs and Basic Pitch installed in the engine's Python.",
  },
] as const;
export type PolishBackend = (typeof POLISH_BACKENDS)[number]["key"];

/** A saved profile, or the default for anything else (a blank, an old file). */
export function polishProfile(raw: unknown): PolishProfile {
  return POLISH_PROFILES.find((p) => p.key === raw)?.key ?? POLISH_PROFILES[0].key;
}

export function polishBackend(raw: unknown): PolishBackend {
  return POLISH_BACKENDS.find((b) => b.key === raw)?.key ?? POLISH_BACKENDS[0].key;
}

export function polishProfileLabel(raw: unknown): string {
  return POLISH_PROFILES.find((p) => p.key === raw)?.label ?? String(raw ?? "");
}

export function polishProfileHint(raw: unknown): string {
  return POLISH_PROFILES.find((p) => p.key === raw)?.hint ?? "";
}

/** The model part of a `generate_charts` request: which release charts the
 *  song, and with it whether and how its charts are polished. */
export interface PolishRequest {
  chartModel?: string;
  polish: boolean;
  polishProfile?: string;
  polishStems?: string;
  polishNotes?: string;
}

/** The saved choice as it is sent. Classic sends its name and nothing else. */
export function polishRequest(s: Pick<Settings, "chartModel" | "polishProfile" | "polishBackend">): PolishRequest {
  const model = chartModelOf(s.chartModel);
  if (!model.polish) return { chartModel: model.key, polish: false };
  const key = polishBackend(s.polishBackend);
  const backend = POLISH_BACKENDS.find((b) => b.key === key) ?? POLISH_BACKENDS[0];
  return {
    chartModel: model.key,
    polish: true,
    polishProfile: polishProfile(s.polishProfile),
    polishStems: backend.stems,
    polishNotes: backend.notes,
  };
}

/** `beginner 16 · easy 29 · hard 72`: edits accepted per difficulty. */
export function polishEditsLine(summary: PolishSummary | null | undefined): string {
  return (summary?.charts ?? [])
    .filter((c) => c.slot)
    .map((c) => `${c.slot} ${c.editsAccepted ?? 0}`)
    .join(" · ");
}

/** A chart's tech counters after the polish, in the order they are shown. */
export const TECH_COUNTERS = [
  { key: "crossovers", label: "Crossovers" },
  { key: "footswitches", label: "Footswitches" },
  { key: "sideswitches", label: "Sideswitches" },
  { key: "jacks", label: "Jacks" },
  { key: "brackets", label: "Brackets" },
  { key: "doublesteps", label: "Doublesteps" },
] as const;

/** `412 (was 420)`: a count of the polished chart beside the generated chart's. */
export function withBase(now: unknown, base: unknown): string {
  const text = String(now);
  return typeof base === "number" && base !== now ? `${text} (was ${base})` : text;
}
