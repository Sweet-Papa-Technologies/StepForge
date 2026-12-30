<script setup lang="ts">
import { computed, onBeforeUnmount, reactive, ref, shallowRef, watch } from "vue";
import { onBeforeRouteLeave, useRouter } from "vue-router";
import { open } from "@tauri-apps/plugin-dialog";
import { useLibrary } from "../stores/library";
import { api } from "../lib/api";
import { fmtBpm, fmtDuration, fmtSize } from "../lib/format";
import { optionsJson } from "../lib/decodeOptions";
import { chartModelOf, polishProfileLabel, polishRequest } from "../lib/polish";
import { useEngine } from "../stores/engine";
import { useSettings } from "../stores/settings";
import { useNeural } from "../stores/neural";
import { useBatch } from "../stores/batch";
import type { Analysis, ChartEngine, PackInfo, SongAssets, Track } from "../lib/types";
import { chosenDifficulties } from "../lib/difficulties";
import DifficultyPicker from "../components/DifficultyPicker.vue";
import { IMAGE_EXTS, isAudio, useFileDrop, VIDEO_EXTS } from "../lib/fileDrop";
import { loadView, matches, saveView, SORTS, sorted, type Filter } from "../lib/libraryView";
import ArtworkBox from "../components/ArtworkBox.vue";
import PackCombobox from "../components/PackCombobox.vue";
import SongDetails from "../components/SongDetails.vue";
import DropZone from "../components/DropZone.vue";
import ImportSongs from "../components/ImportSongs.vue";
import DeleteSongs from "../components/DeleteSongs.vue";
import TrackCard from "../components/TrackCard.vue";
import Spinner from "../components/Spinner.vue";
import AnalysisCanvas from "../components/AnalysisCanvas.vue";
import EngineBanner from "../components/EngineBanner.vue";
import ContextMenu, { type MenuItem } from "../components/ContextMenu.vue";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";

const menu = ref<InstanceType<typeof ContextMenu> | null>(null);

/** Pack a given song is filed under, if any. */
function packOf(base: string): string {
  return packInfo.value?.assignments[base] ?? "";
}

/** Right-click actions for a track card, gated on what the track can do. */
async function trackMenu({ event, track }: { event: MouseEvent; track: Track }) {
  if (!(await lib.select(track.base))) return;
  const base = track.base;
  const items: MenuItem[] = [
    {
      label: "Generate charts…",
      icon: "auto_awesome",
      disabled: !track.isOgg,
      action: () => void router.push({ name: "generate", params: { base } }),
    },
    {
      label: "View results",
      icon: "analytics",
      disabled: !track.targets.length,
      action: () => void router.push({ name: "results", params: { base } }),
    },
    {
      label: "View analysis",
      icon: "graphic_eq",
      disabled: !track.isOgg,
      action: () => void router.push({ name: "analyze", params: { base } }),
    },
    {
      label: "Re-analyze now",
      icon: "play_arrow",
      disabled: !track.isOgg || !lib.engineReady,
      action: () => void router.push({ name: "analyze", params: { base }, query: { run: "1" } }),
    },
    {
      label: checked.value.has(base) ? "Deselect" : "Select",
      icon: "done_all",
      separatorBefore: true,
      disabled: !track.isOgg,
      action: () => toggleCheck({ base, range: false }),
    },
    {
      label: "Install song to game",
      icon: "download",
      separatorBefore: true,
      disabled: !track.targets.includes("stepforge"),
      action: () => install(),
    },
    {
      label: packOf(track.base) ? `Install pack “${packOf(track.base)}”` : "Install pack",
      icon: "library_music",
      disabled: !packOf(track.base),
      action: () => install(packOf(track.base)),
    },
    {
      label: "Convert to .ogg",
      icon: "sync_alt",
      separatorBefore: true,
      disabled: track.isOgg,
      action: () => convert(track),
    },
    {
      label: isMac ? "Reveal in Finder" : "Show in folder",
      icon: "folder_open",
      action: () => void revealItemInDir(track.path),
    },
    {
      label: "Copy track id",
      icon: "content_copy",
      action: async () => {
        await writeText(track.id);
        notice.value = `Copied "${track.id}"`;
      },
    },
    {
      label: "Delete song…",
      icon: "delete",
      separatorBefore: true,
      danger: true,
      disabled: !!heldBy([track]),
      action: () => askDelete([track]),
    },
  ];
  menu.value?.open(event, items);
}

const isMac = /mac/i.test(navigator.platform || navigator.userAgent);
const tickHint = `Tick songs to generate or delete several at once. Shift-click ticks a range, ${isMac ? "⌘" : "Ctrl+"}A all.`;
const lib = useLibrary();
const engine = useEngine();
const settings = useSettings();
const neural = useNeural();
const batch = useBatch();
const router = useRouter();
const query = ref("");
const converting = ref<string | null>(null);
const notice = ref<string | null>(null);

// Real waveform + analysis overlay for the selected track (not a placeholder).
// shallowRef so Vue doesn't deep-proxy the large analysis payload.
const selectedAudio = shallowRef<string | null>(null);
const selectedAnalysis = shallowRef<Analysis | null>(null);
let inspectorTimer: number | undefined;

watch(
  () => lib.selectedBase,
  (base) => {
    const t = lib.selected;
    selectedAudio.value = null;
    selectedAnalysis.value = null;
    // Debounced: clicking through the grid shouldn't queue an audio decode per card.
    window.clearTimeout(inspectorTimer);
    void loadSongManager(base);
    if (!base || !t) return;
    inspectorTimer = window.setTimeout(async () => {
      const [audio, analysis] = await Promise.all([
        t.isOgg ? api.trackAudioPath(base) : Promise.resolve(null),
        api.getAnalysis(base),
      ]);
      if (lib.selectedBase !== base) return; // selection moved on
      selectedAudio.value = audio;
      selectedAnalysis.value = analysis;
    }, 180);
  },
  { immediate: true },
);

onBeforeUnmount(() => window.clearTimeout(inspectorTimer));

// Declared here: the first watcher above fills it at once.
const packInfo = ref<PackInfo | null>(null);

const view = reactive(loadView());
watch(view, saveView);
const picked = ref<Filter>("");
/** Packs with songs in the library, to filter by. */
const packsHere = computed(() =>
  [...new Set(lib.tracks.map((t) => packOf(t.base)).filter(Boolean))].sort((a, b) => a.localeCompare(b)),
);
/** The filter, unless its pack has no songs any more. */
const filter = computed<Filter>({
  get: () => (picked.value.length > 5 && picked.value.startsWith("pack:") && !packsHere.value.includes(picked.value.slice(5)) ? "" : picked.value),
  set: (f) => (picked.value = f),
});
const count = (f: Filter) => lib.tracks.filter((t) => matches(t, f, packOf(t.base))).length;

/** The songs on screen: filtered, searched and sorted. */
const filtered = computed(() => {
  const q = query.value.trim().toLowerCase();
  const hit = (t: Track) =>
    !q || t.title.toLowerCase().includes(q) || t.artist.toLowerCase().includes(q) || t.base.includes(q);
  return sorted(lib.tracks.filter((t) => hit(t) && matches(t, filter.value, packOf(t.base))), view.sort, packOf);
});
function showAll() {
  query.value = "";
  picked.value = "";
}

/* ------------------------------- deleting -------------------------------- */
/** The songs the delete dialog is about. */
const deleting = ref<Track[] | null>(null);
/** Why these songs cannot be deleted right now. */
function heldBy(tracks: Track[]): string {
  if (batch.running) return "Songs are being generated. You can delete when that is done.";
  if (!tracks.some((t) => engine.busyFor(t.id))) return "";
  return tracks.length === 1 ? "StepForge is still working on this song." : "StepForge is still working on one of these songs.";
}
function askDelete(tracks: Track[]) {
  if (tracks.length && !heldBy(tracks)) deleting.value = tracks;
}
async function afterDelete(r: { songs: Track[]; fromGame: boolean; inGame: number }) {
  const gone = new Set(r.songs.map((t) => t.base));
  // Stay where the user was in the list: on the next song, or the one before.
  if (lib.selectedBase && gone.has(lib.selectedBase)) {
    const list = filtered.value;
    const i = list.findIndex((t) => t.base === lib.selectedBase);
    const left = (t: Track) => !gone.has(t.base);
    lib.selectedBase = (list.slice(i + 1).find(left) ?? list.slice(0, Math.max(i, 0)).reverse().find(left))?.base ?? null;
  }
  await Promise.all([lib.refresh(), loadPacks()]);
  notice.value =
    (r.songs.length === 1 ? `Deleted “${r.songs[0].title}”.` : `Deleted ${r.songs.length} songs.`) +
    (!r.inGame
      ? ""
      : r.fromGame
        ? ` ${r.inGame === 1 ? "The copy in your game is" : "The copies in your game are"} gone too. To update the game’s song list, choose Reload Songs/Courses in its options.`
        : ` Your game still has ${r.songs.length === 1 ? "its copy" : r.inGame === 1 ? "a copy of 1 of them" : `copies of ${r.inGame} of them`}.`);
}

const importer = ref<InstanceType<typeof ImportSongs> | null>(null);
/** Importing selects the new song, so the one that is open is left first. */
const importSongs = async () => {
  if (await lib.leave()) void importer.value?.pick();
};
onBeforeRouteLeave(() => lib.leave());

/** Files dropped on the window: artwork on its box, songs anywhere else. */
const drag = useFileDrop(async (paths, target) => {
  if (deleting.value) return;
  if (target === "banner" || target === "background") {
    if (paths.length > 1) lib.error = `Drop one file at a time on the ${target}.`;
    else await setAsset(target, paths[0]);
  } else if (!lib.canImport) {
    lib.error = "Songs cannot be imported until the charting engine is ready.";
  } else if (await lib.leave()) {
    await importer.value?.add(paths);
  }
});
const songsHeld = computed(() => {
  const d = drag.value;
  return d && lib.canImport && !["banner", "background"].includes(d.over) ? d.paths.filter(isAudio).length : 0;
});

async function convert(t: Track) {
  if (!(await lib.leave())) return; // converting selects the song
  converting.value = t.base;
  lib.error = null;
  try {
    await lib.convert(t.path);
    notice.value = `Converted ${t.file} to ${t.base}.ogg`;
  } catch (e) {
    lib.error = String(e);
  } finally {
    converting.value = null;
  }
}

/* ---------------- song manager: packs, artwork, game install -------------- */
const assets = ref<SongAssets | null>(null);
const installing = ref(false);
const artPrompt = ref("");
const artKind = ref<"banner" | "background">("banner");
const artMedia = ref<"image" | "video">("image");
const artJobId = ref<string | null>(null);
const artJobRunning = computed(() => !!artJobId.value && !!engine.job(artJobId.value)?.running);

// Artwork generation needs a Google backend; the OpenAI path has no image model.
// AI artwork went through Google's image models; StepForge uses no online
// service, so the generator is not offered (picking your own images still is).
const canGenerateArt = computed(() => false);

/** Cache-bust so a replaced file doesn't show the stale image. From the clock:
 *  counting from 0 would repeat the numbers of the last visit to this screen. */
const assetVersion = ref(Date.now());
/** ITGmania reads PNG, JPG, GIF and BMP images; a WebP one shows only here. */
const webpArt = computed(() => [assets.value?.banner, assets.value?.background].some((p) => /\.webp$/i.test(p ?? "")));

async function loadPacks() {
  // Fetched into a local first: this runs from an immediate watcher above the
  // `packInfo` declaration, and `packInfo.value = await …` would touch the ref
  // before the await, i.e. before it exists.
  const info = await api.listPacks();
  packInfo.value = info;
}
async function loadSongManager(base: string | null) {
  if (!settings.loaded) await settings.load();
  await loadPacks();
  assets.value = base ? await api.getSongAssets(base) : null;
  assetVersion.value++;
}

/** Packs to offer: ones songs are filed under here, and folders that already
 *  exist in the game's Songs directory. */
const packOptions = computed(() => {
  const info = packInfo.value;
  if (!info) return [];
  const counts: Record<string, number> = {};
  for (const p of Object.values(info.assignments)) counts[p] = (counts[p] ?? 0) + 1;
  const inGame = new Set(info.installedPacks ?? []);
  const names = [...new Set([...info.packs, ...inGame])].sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
  return names.map((name) => ({
    name,
    note: [counts[name] ? `${counts[name]} here` : "", inGame.has(name) ? "in game" : ""].filter(Boolean).join(" · "),
  }));
});

/* -------------------- selection: tick songs to generate or delete several - */
/** Ticked songs (by base). A new Set on every change keeps it simply reactive. */
const checked = ref<Set<string>>(new Set());
let lastChecked: string | null = null;
/** Songs that can be ticked in the current view (converted, search applied). */
const selectable = computed(() => filtered.value.filter((t) => t.isOgg));
const checkedTracks = computed(() => lib.tracks.filter((t) => t.isOgg && checked.value.has(t.base)));
const allChecked = computed(() => selectable.value.length > 0 && selectable.value.every((t) => checked.value.has(t.base)));
const someChecked = computed(() => !allChecked.value && selectable.value.some((t) => checked.value.has(t.base)));

function toggleCheck({ base, range }: { base: string; range: boolean }) {
  const next = new Set(checked.value);
  const list = selectable.value.map((t) => t.base);
  if (range && lastChecked && list.includes(lastChecked) && list.includes(base)) {
    const [a, b] = [list.indexOf(lastChecked), list.indexOf(base)].sort((x, y) => x - y);
    for (const s of list.slice(a, b + 1)) next.add(s);
  } else if (next.has(base)) {
    next.delete(base);
  } else {
    next.add(base);
  }
  lastChecked = base;
  checked.value = next;
}
/** Tick every song in view, or untick them if all are ticked. */
function toggleAll() {
  const next = new Set(checked.value);
  if (allChecked.value) selectable.value.forEach((t) => next.delete(t.base));
  else selectable.value.forEach((t) => next.add(t.base));
  checked.value = next;
}
function clearChecked() {
  checked.value = new Set();
  lastChecked = null;
}
// Forget ticks for songs that are gone (deleted, renamed on disk).
watch(
  () => lib.tracks,
  (tracks) => {
    const alive = new Set(tracks.map((t) => t.base));
    if ([...checked.value].some((b) => !alive.has(b)))
      checked.value = new Set([...checked.value].filter((b) => alive.has(b)));
  },
);
// Cmd/Ctrl+A ticks every song in view; Escape clears. Not while typing.
function onKey(e: KeyboardEvent) {
  const el = e.target as HTMLElement | null;
  if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable)) return;
  if (document.querySelector('[aria-modal="true"]')) return; // the list is behind a dialog
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "a") {
    e.preventDefault();
    const next = new Set(checked.value);
    selectable.value.forEach((t) => next.add(t.base));
    checked.value = next;
  } else if (e.key === "Escape" && checked.value.size && !batchOpen.value) {
    clearChecked();
  }
}
window.addEventListener("keydown", onKey);
onBeforeUnmount(() => window.removeEventListener("keydown", onKey));

/* --------------------- batch: generate the ticked songs ------------------- */
const batchOpen = ref(false);
const batchPack = ref("");
const batchInstall = ref(true);
/** The difficulties to make: the selection the Generate screen uses too. */
const batchOffered = ref<string[]>([]);
const batchDiffs = ref<string[]>([]);
function pickBatchDiffs(picked: string[]) {
  batchDiffs.value = picked;
  settings.value.difficulties = picked;
  void settings.save();
}
/** Ticked songs that have charts, when the run would not make every difficulty:
 *  a run writes the song folder anew, so the rest are gone afterwards. */
const batchDropsFrom = computed(() =>
  batchDiffs.value.length && batchDiffs.value.length < batchOffered.value.length
    ? batchTracks.value.filter((t) => t.targets.includes("stepforge")).length
    : 0,
);
/** The engine a batch uses: StepForge charts with its onboard model only. */
const batchEngine = computed<ChartEngine>(() => "neural");
const batchEngineLabel = computed(() =>
  batchEngine.value === "neural" ? "StepForge Flow" : batchEngine.value === "deterministic" ? "Deterministic DSP" : "AI Designer",
);
/** What a batch charts: the ticked songs. */
const batchTracks = computed(() => checkedTracks.value);
const batchBlocker = computed(() => {
  if (!lib.engineReady) return "The engine environment is not ready.";
  if (!batchTracks.value.length) return "Tick the songs to chart first.";
  if (!batchDiffs.value.length) return "Pick at least one difficulty.";
  if (batchEngine.value === "llm")
    return "A batch runs only on a local engine, so it can never run up a bill. Choose Neural or Deterministic on the Generate screen.";
  if (batchEngine.value === "neural" && !neural.ready) return "The neural model is not installed. See Settings.";
  if (engine.anyRunning) return "Another run is in progress.";
  return null;
});
async function openBatch() {
  if (!settings.loaded) await settings.load();
  await neural.load();
  if (!packInfo.value) packInfo.value = await api.listPacks();
  batchPack.value = settings.value.lastPack ?? "";
  const [offered, defaults] = await Promise.all([api.difficultiesFor("stepforge"), api.defaultDifficultiesFor("stepforge")]);
  batchOffered.value = offered;
  batchDiffs.value = chosenDifficulties(settings.value.difficulties, offered, defaults);
  batchOpen.value = true;
}
async function startBatch() {
  if (batchBlocker.value) return;
  const pack = batchPack.value.trim();
  if (pack && settings.value.lastPack !== pack) {
    settings.value.lastPack = pack;
    void settings.save();
  }
  const style: Record<string, number> = {};
  for (const f of neural.fields) {
    const v = settings.value.neuralStyle[f.key];
    if (typeof v === "number" && Number.isFinite(v)) style[f.key] = Math.min(f.max, Math.max(f.min, v));
  }
  const preset = settings.value.neuralStylePreset;
  batchOpen.value = false;
  lib.error = null;
  const tracks = [...batchTracks.value];
  clearChecked();
  await batch.start({
    tracks,
    engine: batchEngine.value,
    difficulties: [...batchDiffs.value],
    stylePreset: preset && neural.presets.includes(preset) ? preset : null,
    styleJson: Object.keys(style).length ? JSON.stringify(style) : null,
    optionsJson: optionsJson(settings.value.neuralOptions),
    polish: polishRequest(settings.value),
    pack: pack || undefined,
    install: batchInstall.value && !!packInfo.value?.songsDirExists,
  });
  await lib.refresh();
  packInfo.value = await api.listPacks();
}

async function pickAsset(kind: "banner" | "background") {
  const extensions = kind === "banner" ? IMAGE_EXTS : [...IMAGE_EXTS, ...VIDEO_EXTS];
  const f = await open({ multiple: false, filters: [{ name: "Artwork", extensions }] });
  if (f) await setAsset(kind, f as string);
}
async function setAsset(kind: "banner" | "background", file: string) {
  const t = lib.selected;
  if (!t) return;
  lib.error = null;
  try {
    await api.setSongAsset(t.base, kind, file);
    const now = await api.getSongAssets(t.base);
    if (lib.selectedBase === t.base) assets.value = now;
    assetVersion.value++;
    const what = kind === "banner" ? "Banner" : "Background";
    notice.value = t.targets.includes("stepforge")
      ? `${what} set. Install the song to use it in your game.`
      : `${what} set. The song’s charts will use it.`;
  } catch (e) {
    lib.error = String(e);
  }
}

async function generateArt() {
  const t = lib.selected;
  if (!t) return;
  try {
    const j = await engine.startAssetGen({
      base: t.base,
      kind: artKind.value,
      media: artMedia.value,
      prompt: artPrompt.value,
      trackId: t.id,
    });
    artJobId.value = j.id;
  } catch (e) {
    lib.error = String(e);
  }
}

// When generation finishes, point the simfile at the new file and refresh.
watch(
  () => (artJobId.value ? engine.job(artJobId.value)?.running : undefined),
  async (running, was) => {
    const t = lib.selected;
    if (!(was && !running) || !t) return;
    if (engine.job(artJobId.value!)?.success) {
      try {
        await api.attachGeneratedAsset(t.base, artKind.value);
        assets.value = await api.getSongAssets(t.base);
        assetVersion.value++;
        notice.value = "Artwork generated and attached";
      } catch (e) {
        lib.error = String(e);
      }
    } else {
      lib.error = engine.failureOf(artJobId.value) ?? "Artwork generation failed";
    }
  },
);

/** The pack this song is actually saved under (not the unsaved input value). */
const savedPack = computed(() => {
  const b = lib.selectedBase;
  return b ? (packInfo.value?.assignments[b] ?? "") : "";
});
const packSongCount = computed(() => {
  const p = savedPack.value;
  if (!p || !packInfo.value) return 0;
  return Object.values(packInfo.value.assignments).filter((v) => v === p).length;
});

/** Install one song, or every charted song in `pack`. */
async function install(pack?: string) {
  const t = lib.selected;
  if (!t && !pack) return;
  // The pack and folder name say where it goes: settle unsaved ones first.
  if (!(await lib.leave())) return;
  installing.value = true;
  lib.error = null;
  try {
    const r = pack
      ? await api.installToGame({ pack })
      : await api.installToGame({ base: t!.base });
    notice.value =
      r.installed.length === 1
        ? `Installed to ${r.installed[0]}`
        : `Installed ${r.installed.length} songs to the game`;
    if (r.skipped.length) lib.error = `Not installed: ${r.skipped.join("\n")}`;
  } catch (e) {
    lib.error = String(e);
  } finally {
    installing.value = false;
  }
}
</script>

<template>
  <div class="h-full flex flex-col">
    <ContextMenu ref="menu" />
    <DeleteSongs v-if="deleting" :tracks="deleting" @close="deleting = null" @deleted="afterDelete" />
    <header class="h-16 border-b border-outline-variant flex items-center justify-between px-margin-desktop shrink-0 bg-surface">
      <div class="flex items-center gap-4 flex-1 max-w-md">
        <div class="relative w-full">
          <span class="material-symbols-outlined absolute left-3 top-1/2 -translate-y-1/2 text-on-surface-variant">search</span>
          <input
            v-model="query"
            class="w-full bg-surface-container-low border border-outline-variant rounded-full py-2 pl-10 pr-4 text-on-surface focus:outline-none focus:border-secondary focus:ring-1 focus:ring-secondary transition-colors"
            placeholder="Search library..."
            type="text"
          />
        </div>
      </div>
      <div class="flex items-center gap-4">
        <button
          class="w-10 h-10 rounded-full flex items-center justify-center text-on-surface-variant hover:bg-surface-variant transition-colors"
          title="Rescan track folders"
          :disabled="lib.loading"
          @click="lib.refresh()"
        >
          <span class="material-symbols-outlined" :class="{ spinner: lib.loading }">refresh</span>
        </button>

        <button
          class="bg-primary-container text-on-primary-container px-6 py-2 rounded-full font-label-mono hover:bg-primary hover:text-on-primary transition-colors flex items-center gap-2 disabled:opacity-50"
          :disabled="!lib.canImport"
          :title="lib.canImport ? 'Import audio' : lib.statusLoading ? 'Starting the charting engine…' : 'The charting engine is not ready (see the banner)'"
          @click="importSongs"
        >
          <span class="material-symbols-outlined text-[18px]">add</span>
          Import song
        </button>
      </div>
    </header>

    <!-- Batch: set-up, progress, summary -->
    <div v-if="batchOpen" class="border-b border-outline-variant bg-surface-container px-margin-desktop py-3 flex flex-wrap items-center gap-3 text-[12px]">
      <span class="text-on-surface">
        Chart the <b>{{ batchTracks.length }}</b> selected {{ batchTracks.length === 1 ? "song" : "songs" }}
        with <b>{{ batchEngineLabel }}</b>. Songs are analyzed first if they need it.
        Model: <b>{{ chartModelOf(settings.value.chartModel).label }}</b><template v-if="chartModelOf(settings.value.chartModel).polish">
          (each chart is polished for {{ polishProfileLabel(settings.value.polishProfile) }})</template>, as set on the
        Generate screen.
      </span>
      <DifficultyPicker small :model-value="batchDiffs" :offered="batchOffered" @update:model-value="pickBatchDiffs" />
      <label class="text-on-surface-variant">Pack</label>
      <div class="w-56 flex"><PackCombobox v-model="batchPack" :options="packOptions" placeholder="Leave songs unfiled" /></div>
      <label class="flex items-center gap-2 text-on-surface-variant" :class="{ 'opacity-40': !packInfo?.songsDirExists }">
        <input v-model="batchInstall" type="checkbox" class="accent-[#bc13fe]" :disabled="!packInfo?.songsDirExists" />
        Install to the game
      </label>
      <span v-if="batchBlocker" class="text-tertiary-fixed-dim basis-full">{{ batchBlocker }}</span>
      <span v-else-if="batchDropsFrom" class="text-tertiary-fixed-dim basis-full">
        {{ batchDropsFrom === 1 ? "1 of these songs already has charts" : `${batchDropsFrom} of these songs already have charts` }}.
        Generating replaces them, so difficulties you leave out here will be removed.
      </span>
      <div class="ml-auto flex gap-2">
        <button class="px-3 py-1.5 rounded border border-outline-variant text-on-surface hover:bg-surface-variant" @click="batchOpen = false">Cancel</button>
        <button
          class="px-4 py-1.5 rounded bg-primary-container text-on-primary-container hover:bg-primary disabled:opacity-40"
          :disabled="!!batchBlocker"
          @click="startBatch"
        >
          Start
        </button>
      </div>
    </div>
    <div v-else-if="batch.running" class="border-b border-outline-variant bg-surface-container px-margin-desktop py-3 flex items-center gap-4 text-[12px]">
      <Spinner :size="18" class="text-secondary" label="Generating" />
      <span class="text-on-surface">Generating {{ batch.index }} / {{ batch.total }}</span>
      <span class="text-on-surface-variant truncate">{{ batch.current }}</span>
      <div class="flex-1 h-1 rounded bg-surface-variant overflow-hidden min-w-[80px]">
        <div class="h-full bg-primary-container" :style="{ width: `${(100 * (batch.index - 1)) / Math.max(1, batch.total)}%` }"></div>
      </div>
      <button class="px-3 py-1.5 rounded border border-error text-error hover:bg-error/10" :disabled="batch.cancelled" @click="batch.cancel()">
        {{ batch.cancelled ? "Stopping…" : "Stop" }}
      </button>
    </div>
    <div v-else-if="batch.finished" class="border-b border-outline-variant bg-surface-container px-margin-desktop py-3 flex items-start gap-4 text-[12px]">
      <div class="flex-1">
        <p class="text-on-surface">
          Charted {{ batch.done.length }} of {{ batch.total }} {{ batch.total === 1 ? "track" : "tracks" }}<template v-if="batch.cancelled"> (stopped)</template><template v-if="batch.pack">, filed under “{{ batch.pack }}”</template><template v-if="batch.installed">, {{ batch.installed }} installed to the game</template>.
        </p>
        <ul v-if="batch.failed.length" class="mt-1 text-error space-y-0.5">
          <li v-for="f in batch.failed" :key="f.title">• {{ f.title }}: {{ f.error }}</li>
        </ul>
      </div>
      <button class="px-3 py-1.5 rounded border border-outline-variant text-on-surface hover:bg-surface-variant" @click="batch.dismiss()">Dismiss</button>
    </div>

    <EngineBanner />

    <!-- Above the list, not in it: an answer to something done far down is still seen -->
    <div v-if="notice || lib.error" class="px-margin-desktop pt-3 flex flex-col gap-2 shrink-0 text-body-md">
      <div v-if="notice" role="status" class="px-4 py-2 rounded-lg border border-green-500/40 bg-green-500/10 text-green-300 flex items-start justify-between gap-4">
        <span class="min-w-0 break-words">{{ notice }}</span>
        <button class="shrink-0 text-on-surface-variant hover:text-on-surface" aria-label="Close this message" @click="notice = null">✕</button>
      </div>
      <div v-if="lib.error" role="alert" class="px-4 py-2 rounded-lg border border-error/40 bg-error-container/20 text-error flex items-start justify-between gap-4">
        <span class="min-w-0 max-h-32 overflow-y-auto whitespace-pre-wrap break-words">{{ lib.error }}</span>
        <button class="shrink-0 text-on-surface-variant hover:text-on-surface" aria-label="Close this message" @click="lib.error = null">✕</button>
      </div>
    </div>

    <div class="relative flex-1 flex overflow-hidden">
      <!-- Lets the pointer through: what is under it decides where a file lands -->
      <div
        v-if="songsHeld"
        class="absolute inset-2 z-30 pointer-events-none rounded-xl border-2 border-dashed border-secondary bg-secondary/10 flex items-center justify-center"
      >
        <span class="px-5 py-3 rounded-full bg-surface-container-high text-on-surface font-label-mono shadow-lg">
          {{ songsHeld === 1 ? "Drop to import this song" : `Drop to import ${songsHeld} songs` }}
        </span>
      </div>
      <div class="flex-1 overflow-y-auto p-margin-desktop scrollbar-hide">
        <DropZone class="mb-6" :disabled="!lib.canImport" :busy="importer?.busy" @pick="importSongs" />
        <ImportSongs ref="importer" @imported="(n: number) => (notice = n === 1 ? 'Imported 1 song' : `Imported ${n} songs`)" />

        <div v-if="lib.loading && !lib.tracks.length" class="text-on-surface-variant font-label-mono flex items-center gap-2 py-6">
          <Spinner :size="18" /> Loading library…
        </div>

        <div v-if="lib.tracks.length" class="mb-3 flex flex-wrap items-center gap-3 text-[12px] text-on-surface-variant">
          <label class="flex items-center gap-2">
            Show
            <select v-model="filter" class="bg-surface-container-lowest border border-outline-variant rounded p-1.5 text-on-surface max-w-56">
              <option value="">All songs ({{ lib.tracks.length }})</option>
              <option value="new">Not generated yet ({{ count("new") }})</option>
              <option value="convert">Needs converting ({{ count("convert") }})</option>
              <optgroup v-if="packsHere.length" label="Pack">
                <option v-for="p in packsHere" :key="p" :value="`pack:${p}`">{{ p }} ({{ count(`pack:${p}`) }})</option>
                <option value="pack:">No pack ({{ count("pack:") }})</option>
              </optgroup>
            </select>
          </label>
          <label class="flex items-center gap-2">
            Sort by
            <select v-model="view.sort" class="bg-surface-container-lowest border border-outline-variant rounded p-1.5 text-on-surface">
              <option v-for="s in SORTS" :key="s.key" :value="s.key">{{ s.label }}</option>
            </select>
          </label>
          <div class="ml-auto flex rounded border border-outline-variant overflow-hidden" role="group" aria-label="Layout">
            <button
              v-for="l in ([{ compact: false, icon: 'grid_view', label: 'Cards' }, { compact: true, icon: 'view_list', label: 'Compact list' }] as const)"
              :key="l.icon"
              type="button"
              class="px-2 py-1 flex items-center hover:bg-surface-variant"
              :class="view.compact === l.compact ? 'bg-surface-variant text-on-surface' : ''"
              :aria-pressed="view.compact === l.compact"
              :aria-label="l.label"
              :title="l.label"
              @click="view.compact = l.compact"
            >
              <span class="material-symbols-outlined text-[18px]" aria-hidden="true">{{ l.icon }}</span>
            </button>
          </div>
        </div>

        <div v-if="lib.tracks.length && !filtered.length" class="text-on-surface-variant font-body-md py-16 text-center">
          <p class="mb-2">No songs match.</p>
          <button class="text-secondary-container hover:underline text-[13px]" @click="showAll">Show all songs</button>
        </div>
        <div v-else-if="!lib.loading && !lib.tracks.length" class="text-on-surface-variant font-body-md py-16 text-center">
          <p class="mb-2">Your library is empty.</p>
          <p class="text-[13px]">Drop some music on this window to start. StepForge works on its own copy, so your files stay as they are.</p>
        </div>

        <template v-else-if="lib.tracks.length">
          <!-- Selection toolbar: tick songs (or all of them) to chart in bulk -->
          <div
            class="sticky -top-margin-desktop z-20 -mx-2 mb-4 px-3 py-2 rounded-xl flex items-center gap-3 text-[12px] transition-colors"
            :class="checked.size ? 'bg-surface-container-high border border-secondary-container/40' : 'bg-surface border border-transparent'"
          >
            <label class="shrink-0 flex items-center gap-2 cursor-pointer select-none text-on-surface">
              <input
                type="checkbox"
                class="w-4 h-4 accent-[#00eefc] cursor-pointer"
                :checked="allChecked"
                :indeterminate="someChecked"
                :disabled="!selectable.length"
                @change="toggleAll"
              />
              {{ allChecked ? "Deselect all" : "Select all" }}
            </label>
            <span v-if="checked.size" class="shrink-0 font-label-mono text-on-surface-variant">
              {{ checked.size }} selected
              <button class="ml-2 underline hover:text-on-surface" @click="clearChecked">Clear</button>
            </span>
            <span v-else class="flex-1 min-w-0 truncate text-on-surface-variant" :title="tickHint">{{ tickHint }}</span>
            <button
              v-if="checked.size"
              class="shrink-0 ml-auto px-4 py-1.5 rounded-full font-label-mono border border-outline-variant text-on-surface hover:border-error hover:text-error transition-colors flex items-center gap-2 disabled:opacity-40"
              :disabled="!!heldBy(checkedTracks)"
              :title="heldBy(checkedTracks) || 'Delete the selected songs from your library'"
              @click="askDelete(checkedTracks)"
            >
              <span class="material-symbols-outlined text-[16px]" aria-hidden="true">delete</span>
              Delete
            </button>
            <button
              class="shrink-0 bg-primary-container text-on-primary-container px-4 py-1.5 rounded-full font-label-mono hover:bg-primary hover:text-on-primary transition-colors flex items-center gap-2 disabled:opacity-40"
              :disabled="!checked.size || batch.running"
              :title="batch.running ? 'A bulk run is already going' : 'Generate charts for the selected songs'"
              @click="openBatch"
            >
              <span class="material-symbols-outlined text-[16px]">auto_awesome</span>
              {{ checked.size ? "Generate" : "Generate selected" }}
            </button>
          </div>

          <div class="pb-8" :class="view.compact ? 'flex flex-col gap-1' : 'grid grid-cols-[repeat(auto-fill,minmax(15rem,1fr))] gap-gutter'">
            <TrackCard
              v-for="t in filtered"
              :key="t.base"
              :track="t"
              :selected="t.base === lib.selectedBase"
              :checked="checked.has(t.base)"
              :busy="converting === t.base"
              :compact="view.compact"
              :pack="packOf(t.base)"
              @select="lib.select($event)"
              @check="toggleCheck"
              @convert="convert"
              @menu="trackMenu"
            />
          </div>
        </template>
      </div>

      <aside v-if="lib.selected" class="bg-surface-container border-l border-outline-variant flex flex-col p-gutter w-sidebar-width shrink-0 overflow-y-auto">
        <div class="mb-6 pb-4 border-b border-outline-variant">
          <span class="text-on-surface-variant text-[10px] font-label-mono uppercase tracking-widest mb-1 block">Inspector</span>
          <h2 class="font-headline-md text-headline-md text-on-surface truncate">{{ lib.selected.title }}</h2>
          <p class="text-on-surface-variant text-[11px] mt-1 font-label-mono">id: {{ lib.selected.id }}</p>
        </div>

        <div class="flex-1 flex flex-col gap-6">
          <div>
            <div class="flex items-center justify-between mb-2">
              <span class="text-on-surface-variant text-[10px] font-label-mono uppercase tracking-widest">Audio Profile</span>
              <router-link
                v-if="lib.selected.isOgg"
                :to="{ name: 'analyze', params: { base: lib.selected.base } }"
                class="text-[11px] text-secondary-container hover:underline flex items-center gap-1"
              >
                View analysis <span class="material-symbols-outlined text-[14px]">arrow_forward</span>
              </router-link>
            </div>
            <div class="w-full h-24 bg-surface-container-lowest rounded-lg border border-outline-variant overflow-hidden">
              <AnalysisCanvas :audio-path="selectedAudio" :analysis="selectedAnalysis" />
            </div>
          </div>

          <SongDetails
            :track="lib.selected"
            :pack-info="packInfo"
            :pack-options="packOptions"
            :reload-packs="loadPacks"
            @saved="(m: string) => (notice = m)"
          />

          <!-- Artwork, and installing to the game -->
          <div>
            <span class="text-on-surface-variant text-[10px] font-label-mono uppercase tracking-widest mb-2 block">Artwork &amp; game</span>
            <!-- Artwork: kept as soon as it is picked, also before the song has charts -->
            <div class="grid grid-cols-2 gap-2 mb-1">
              <ArtworkBox
                v-for="k in (['banner', 'background'] as const)"
                :key="k"
                :kind="k"
                :path="assets?.[k] ?? null"
                :version="assetVersion"
                :drag="drag"
                @pick="pickAsset(k)"
              />
            </div>
            <p v-if="webpArt" class="text-[10px] text-tertiary-fixed-dim mb-1">
              ITGmania does not show WebP images. Pick a PNG or JPG to see it in the game.
            </p>
            <p class="text-[10px] text-on-surface-variant mb-3">Pick a file or drop one on a box. It is saved at once. The background can be a video.</p>

            <!-- AI generation (Gemini/Vertex only) -->
            <div v-if="canGenerateArt" class="mb-3">
              <input
                v-model="artPrompt"
                placeholder="Describe the artwork…"
                class="w-full bg-surface-container-lowest border border-outline-variant rounded p-2 text-on-surface text-[12px] focus:border-secondary outline-none mb-1"
              />
              <div class="flex gap-1">
                <select v-model="artKind" class="flex-1 bg-surface-container-lowest border border-outline-variant rounded p-1 text-on-surface text-[11px]">
                  <option value="banner">Banner</option>
                  <option value="background">Background</option>
                </select>
                <select v-model="artMedia" class="flex-1 bg-surface-container-lowest border border-outline-variant rounded p-1 text-on-surface text-[11px]">
                  <option value="image">Image</option>
                  <option value="video">Video</option>
                </select>
                <button
                  class="px-2 rounded bg-primary-container text-on-primary-container hover:bg-primary text-[11px] font-label-mono disabled:opacity-40"
                  :disabled="!artPrompt.trim() || artJobRunning"
                  @click="generateArt"
                >
                  <span class="material-symbols-outlined text-[14px]" :class="{ spinner: artJobRunning }">
                    {{ artJobRunning ? "progress_activity" : "auto_awesome" }}
                  </span>
                </button>
              </div>
              <p class="text-[10px] text-on-surface-variant mt-1">
                Uses assetforge (Imagen / Veo) with your Vertex or Gemini credentials.
              </p>
            </div>

            <div v-if="lib.selected.targets.includes('stepforge')" class="flex gap-2">
              <button
                class="flex-1 py-1.5 rounded border border-outline-variant text-on-surface hover:bg-surface-variant text-[11px] font-label-mono flex items-center justify-center gap-1 whitespace-nowrap disabled:opacity-40"
                :disabled="installing"
                title="Copy this song into the game's Songs folder"
                @click="install()"
              >
                <span class="material-symbols-outlined text-[16px]" :class="{ spinner: installing }">
                  {{ installing ? "progress_activity" : "download" }}
                </span>
                Install song
              </button>
              <button
                v-if="savedPack"
                class="flex-1 py-1.5 rounded border border-outline-variant text-on-surface hover:bg-surface-variant text-[11px] font-label-mono flex items-center justify-center gap-1 whitespace-nowrap disabled:opacity-40"
                :disabled="installing"
                :title="`Install all ${packSongCount} song(s) in “${savedPack}”`"
                @click="install(savedPack)"
              >
                <span class="material-symbols-outlined text-[16px]">library_music</span>
                Install pack
              </button>
            </div>
            <p v-if="packInfo && !packInfo.songsDirExists" class="text-[10px] text-tertiary-fixed-dim mt-1">
              Songs folder not found — set it in Settings.
            </p>
          </div>

          <div>
            <span class="text-on-surface-variant text-[10px] font-label-mono uppercase tracking-widest mb-2 block">Properties</span>
            <ul class="space-y-1">
              <li class="flex justify-between items-center py-1.5 border-b border-outline-variant/50">
                <span class="text-on-surface-variant text-[12px]">BPM</span>
                <span class="text-primary-fixed-dim text-[12px] font-label-mono">{{ fmtBpm(lib.selected.bpm) }}</span>
              </li>
              <li class="flex justify-between items-center py-1.5 border-b border-outline-variant/50">
                <span class="text-on-surface-variant text-[12px]">Duration</span>
                <span class="text-on-surface text-[12px] font-label-mono">{{ fmtDuration(lib.selected.durationSec) }}</span>
              </li>
              <li class="flex justify-between items-center py-1.5 border-b border-outline-variant/50">
                <span class="text-on-surface-variant text-[12px]">Onsets</span>
                <span class="text-on-surface text-[12px] font-label-mono">{{ lib.selected.onsets ?? "—" }}</span>
              </li>
              <li class="flex justify-between items-center py-1.5 border-b border-outline-variant/50">
                <span class="text-on-surface-variant text-[12px]">Sustains</span>
                <span class="text-on-surface text-[12px] font-label-mono">{{ lib.selected.sustainCount ?? "—" }}</span>
              </li>
              <li class="flex justify-between items-center py-1.5 border-b border-outline-variant/50">
                <span class="text-on-surface-variant text-[12px]">File</span>
                <span class="text-on-surface text-[12px] font-label-mono truncate max-w-[140px]" :title="lib.selected.file">
                  {{ lib.selected.file }}
                </span>
              </li>
              <li class="flex justify-between items-center py-1.5 border-b border-outline-variant/50">
                <span class="text-on-surface-variant text-[12px]">Size</span>
                <span class="text-on-surface text-[12px] font-label-mono">{{ fmtSize(lib.selected.sizeBytes) }}</span>
              </li>
            </ul>
          </div>
        </div>

        <div class="pt-4 mt-auto">
          <button
            v-if="lib.selected.status === 'unconverted'"
            class="w-full bg-primary-container text-on-primary-container py-2 rounded-lg font-label-mono hover:bg-primary transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
            :disabled="converting === lib.selected.base"
            @click="convert(lib.selected)"
          >
            <span class="material-symbols-outlined text-[18px]">sync_alt</span> Convert to .ogg
          </button>
          <button
            v-else
            class="w-full bg-primary-container text-on-primary-container py-2 rounded-lg font-label-mono hover:bg-primary transition-colors flex items-center justify-center gap-2"
            @click="
              router.push({
                name: lib.selected!.status === 'charted' ? 'results' : 'generate',
                params: { base: lib.selected!.base },
              })
            "
          >
            <span class="material-symbols-outlined text-[18px]">arrow_forward</span>
            {{ lib.selected.status === "charted" ? "Open Results" : "Generate Charts" }}
          </button>
          <button
            class="w-full mt-2 py-1.5 rounded-lg text-[12px] text-on-surface-variant hover:text-error hover:bg-error/10 transition-colors flex items-center justify-center gap-2 disabled:opacity-40 disabled:pointer-events-none"
            :disabled="!!heldBy([lib.selected])"
            @click="askDelete([lib.selected])"
          >
            <span class="material-symbols-outlined text-[16px]" aria-hidden="true">delete</span> Delete song…
          </button>
          <p v-if="heldBy([lib.selected])" class="text-[11px] text-on-surface-variant text-center">{{ heldBy([lib.selected]) }}</p>
        </div>
      </aside>
    </div>
  </div>
</template>
