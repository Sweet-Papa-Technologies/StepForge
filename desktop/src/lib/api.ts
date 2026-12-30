import { invoke } from "@tauri-apps/api/core";
import type {
  Analysis,
  ArgonCheck,
  Chart,
  DeletePreview,
  EngineStatus,
  GeminiModel,
  InklingCheck,
  InklingProbe,
  NeuralStatus,
  PackInfo,
  ResultDetail,
  ResultSet,
  Settings,
  SongAssets,
  SongCost,
  Target,
  Track,
  SongSuggestion,
} from "./types";

export const api = {
  listTracks: () => invoke<Track[]>("list_tracks"),
  /** What files about to be imported would be called: their tags, else their file names. */
  suggestSongNames: (paths: string[]) => invoke<SongSuggestion[]>("suggest_song_names", { paths }),
  importTrack: (source: string, title?: string, artist?: string) =>
    invoke<Track>("import_track", { source, title, artist }),
  convertTrack: (path: string) => invoke<Track>("convert_track", { path }),

  /** What deleting these songs would touch besides the app's own data. */
  deletePreview: (bases: string[]) => invoke<DeletePreview[]>("delete_preview", { bases }),
  /** Delete a song and everything made for it; with `fromGame` its copies in the game too. */
  deleteSong: (base: string, fromGame: boolean) => invoke<void>("delete_song", { base, fromGame }),

  getAnalysis: (base: string) => invoke<Analysis | null>("get_analysis", { base }),
  trackAudioPath: (base: string) => invoke<string | null>("track_audio_path", { base }),

  difficultiesFor: (target: Target) => invoke<string[]>("difficulties_for", { target }),
  defaultDifficultiesFor: (target: Target) => invoke<string[]>("default_difficulties_for", { target }),

  analyzeTrack: (jobId: string, trackId: string, backend: string, force: boolean) =>
    invoke<void>("analyze_track", { jobId, trackId, backend, force }),
  generateCharts: (opts: {
    jobId: string;
    trackId: string;
    target: Target;
    difficulties: string[];
    deterministic: boolean;
    iHaveRights: boolean;
    backend: string;
    /** StepMania target only: neural | llm | deterministic. Omitted, the
     *  engine is derived from `deterministic`. */
    engine?: string;
    /** Neural engine only. */
    stylePreset?: string | null;
    /** Neural engine only: a JSON object of just the sliders the user set. */
    styleJson?: string | null;
    /** Neural engine only: decoder options (lib/decodeOptions.optionsJson). */
    optionsJson?: string | null;
    /** StepMania target only (lib/polish.polishRequest): the Flow release
     *  that charts the song, which the engine stamps on the charts. Flow v1.9
     *  polishes them in place once they are written, as the three choices
     *  below say; Flow v1.6 does not. */
    chartModel?: string | null;
    polish?: boolean;
    polishProfile?: string | null;
    polishStems?: string | null;
    polishNotes?: string | null;
  }) => invoke<void>("generate_charts", opts),
  /** Re-roll bars `startBar..endBar` (0-based, end exclusive) of an existing
   *  neural chart in place, starting from the style the chart was generated
   *  with (the engine reads it back from report.json). With `regenerate` the
   *  notes of the range are written again, not only their arrows, under
   *  `styleJson` / `optionsJson` given for that range alone. */
  inpaintChart: (opts: {
    jobId: string;
    trackId: string;
    difficulty: string;
    startBar: number;
    endBar: number;
    seed?: number | null;
    regenerate?: boolean;
    styleJson?: string | null;
    optionsJson?: string | null;
  }) => invoke<void>("inpaint_chart", opts),
  cancelJob: (jobId: string) => invoke<boolean>("cancel_job", { jobId }),

  getChartNotes: (base: string, difficulty: string) =>
    invoke<Chart>("get_chart_notes", { base, difficulty }),
  geminiModels: () => invoke<GeminiModel[]>("gemini_models"),
  llmModes: () => invoke<GeminiModel[]>("llm_modes"),
  chunkModes: () => invoke<GeminiModel[]>("chunk_modes"),

  listResults: (base: string) => invoke<ResultSet[]>("list_results", { base }),
  getResult: (base: string, target: Target, difficulty: string) =>
    invoke<ResultDetail>("get_result", { base, target, difficulty }),

  costReport: () =>
    invoke<{ rollup: any; markdown: string | null; hasLedger: boolean }>("cost_report"),
  costBySong: () => invoke<SongCost[]>("cost_by_song"),

  // Packs & game install
  listPacks: () => invoke<PackInfo>("list_packs"),
  setSongPack: (base: string, pack: string) => invoke<void>("set_song_pack", { base, pack }),
  installToGame: (opts: { base?: string; pack?: string }) =>
    invoke<{ installed: string[]; skipped: string[] }>("install_to_game", opts),

  // Song artwork. It can be set before the song has charts; its first chart then uses it.
  getSongAssets: (base: string) => invoke<SongAssets>("get_song_assets", { base }),
  setSongAsset: (base: string, kind: "banner" | "background", source: string) =>
    invoke<{ file: string; isVideo: boolean }>("set_song_asset", { base, kind, source }),
  generateSongAsset: (opts: {
    jobId: string;
    base: string;
    kind: "banner" | "background";
    media: "image" | "video";
    prompt: string;
  }) => invoke<void>("generate_song_asset", opts),
  attachGeneratedAsset: (base: string, kind: "banner" | "background") =>
    invoke<{ file: string }>("attach_generated_asset", { base, kind }),
  refreshCostReport: (jobId: string) => invoke<void>("refresh_cost_report", { jobId }),

  /** Memoized in Rust (~0.7s to probe); pass force to re-run the checks. */
  engineStatus: (force = false) => invoke<EngineStatus>("engine_status", { force }),
  /** The "Copy diagnostics" text: app, OS, CPU, engine self-test, last error.
   *  Runs the self-test (a few seconds). No audio, song names or user folders. */
  engineDiagnostics: () => invoke<string>("engine_diagnostics"),
  getSettings: () => invoke<Settings>("get_settings"),
  saveSettings: (settings: Settings) => invoke<void>("save_settings", { settings }),

  /** Resolve Modal proxy-token auth + the served model string. Uses the SAVED
   *  settings, so save before calling. */
  inklingCheck: () => invoke<InklingCheck>("inkling_check"),
  /** Differential audio probe: two clips, one prompt, temperature 0. Slow on a
   *  cold Managed Endpoint (they scale to zero). */
  inklingProbe: () => invoke<InklingProbe>("inkling_probe"),
  /** Gemini 4 Argon: resolve transport + credentials, then the two-tone audio
   *  probe at low thinking (about a cent). Uses the SAVED settings. */
  argonCheck: () => invoke<ArgonCheck>("argon_check"),
  /** The local neural engine: weights installed?, where, presets and sliders.
   *  Free and offline. Uses the SAVED settings (the model folder). */
  neuralStatus: () => invoke<Partial<NeuralStatus>>("neural_status"),
  /** Save what the user sets about a song. The charts it already has are updated.
   *  A blank `folder` means the default name, a blank `pack` none. `move`: the
   *  copy in the game is still under the old pack or folder name. */
  saveSong: (song: { trackId: string; title: string; artist: string; folder: string; pack: string }) =>
    invoke<{ charts: number; inGame: boolean; move: boolean }>("save_song", song),
  /** The folder name a song called this gets unless the user picks one. */
  defaultFolder: (trackId: string, title: string, artist: string) =>
    invoke<string>("default_folder", { trackId, title, artist }),
  exportSongFolder: (base: string, target: Target, destDir: string) =>
    invoke<string>("export_song_folder", { base, target, destDir }),
};
