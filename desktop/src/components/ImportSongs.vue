<script setup lang="ts">
import { computed, ref } from "vue";
import { open as pickFiles } from "@tauri-apps/plugin-dialog";
import { api } from "../lib/api";
import { useLibrary } from "../stores/library";
import type { SongSuggestion } from "../lib/types";
import ModalDialog from "./ModalDialog.vue";
import Spinner from "./Spinner.vue";

/** Import audio files: pick them, check what each song is called, import.
 *  The names go into the charts, so this is what the game will show. */
const lib = useLibrary();
const emit = defineEmits<{ imported: [count: number] }>();

interface Row extends SongSuggestion {
  error?: string;
}
const rows = ref<Row[]>([]);
const shown = ref(false);
const reading = ref(false);
/** Index of the file being imported, or null. */
const at = ref<number | null>(null);
const busy = computed(() => reading.value || at.value !== null);
const ready = computed(() => rows.value.length > 0 && rows.value.every((r) => r.title.trim()));

const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;
/** Why importing this row would replace a song, if it would. */
function replaces(r: Row, i: number): string | null {
  if (rows.value.some((o, j) => j < i && o.base === r.base))
    return "Another file above has the same name, and this one would replace it. Rename the file to keep both.";
  const t = lib.byBase(r.base);
  return t ? `Replaces the audio of “${t.title}”, which is already in your library.` : null;
}

async function pick() {
  if (busy.value || shown.value) return;
  const selected = await pickFiles({
    multiple: true,
    filters: [{ name: "Audio", extensions: ["ogg", "wav", "mp3", "flac", "m4a", "aac"] }],
  });
  if (!selected) return;
  const paths = Array.isArray(selected) ? selected : [selected];
  if (!paths.length) return;
  lib.error = null;
  reading.value = true;
  try {
    rows.value = await api.suggestSongNames(paths);
    reading.value = false; // the fields are disabled while busy, and cannot take focus
    shown.value = true;
  } catch (e) {
    lib.error = String(e);
  } finally {
    reading.value = false;
  }
}

/** A file that fails stays in the list with the reason; the rest still import. */
async function run() {
  if (!ready.value || busy.value) return;
  const failed: Row[] = [];
  let done = 0;
  for (const [i, r] of rows.value.entries()) {
    at.value = i;
    try {
      await lib.importFrom(r.path, r.title, r.artist);
      done++;
    } catch (e) {
      failed.push({ ...r, error: String(e) });
    }
  }
  at.value = null;
  rows.value = failed;
  if (!failed.length) close();
  if (done) emit("imported", done);
}

function close() {
  if (busy.value) return;
  shown.value = false;
  rows.value = [];
}

defineExpose({ pick, busy });
</script>

<template>
  <ModalDialog
    v-if="shown"
    wide
    :title="rows.length === 1 ? 'Name this song' : `Name these ${rows.length} songs`"
    :busy="busy"
    @close="close"
    @submit="run"
  >
    <template #intro>
      <p class="text-[12px] text-on-surface-variant mt-1">This is what your game will show. You can change it later.</p>
    </template>

    <div class="space-y-4">
      <div v-for="(r, i) in rows" :key="r.path">
        <p class="font-label-mono text-[10px] text-on-surface-variant mb-1 truncate" :title="r.path">{{ fileName(r.path) }}</p>
        <div class="flex items-center gap-2">
          <input
            v-model="r.title"
            :disabled="busy"
            placeholder="Title"
            :aria-label="`Title of ${fileName(r.path)}`"
            class="flex-1 min-w-0 bg-surface-container-lowest border rounded p-2 text-[13px] outline-none focus:border-secondary disabled:opacity-60"
            :class="r.title.trim() ? 'border-outline-variant' : 'border-error'"
          />
          <input
            v-model="r.artist"
            :disabled="busy"
            placeholder="Artist"
            :aria-label="`Artist of ${fileName(r.path)}`"
            class="flex-1 min-w-0 bg-surface-container-lowest border border-outline-variant rounded p-2 text-[13px] outline-none focus:border-secondary disabled:opacity-60"
          />
          <span class="w-5 shrink-0 flex justify-center">
            <Spinner v-if="at === i" :size="16" label="Importing" />
            <span v-else-if="at !== null && i < at" class="material-symbols-outlined text-[16px] text-green-300">check</span>
          </span>
        </div>
        <p v-if="r.error" class="text-[11px] text-error mt-1 whitespace-pre-wrap break-words">{{ r.error }}</p>
        <p v-else-if="at === null && replaces(r, i)" class="text-[11px] text-tertiary-fixed-dim mt-1">{{ replaces(r, i) }}</p>
      </div>
    </div>

    <template #footer>
      <span v-if="at !== null" class="mr-auto text-[12px] text-on-surface-variant">Importing {{ at + 1 }} of {{ rows.length }}…</span>
      <button
        type="button"
        class="px-3 py-1.5 rounded border border-outline-variant hover:bg-surface-variant text-[12px] disabled:opacity-40"
        :disabled="busy"
        @click="close"
      >
        Cancel
      </button>
      <button
        type="submit"
        class="px-4 py-1.5 rounded bg-primary-container text-on-primary-container hover:bg-primary text-[12px] disabled:opacity-40"
        :disabled="!ready || busy"
      >
        {{ rows.some((r) => r.error) ? "Try again" : "Import" }}
      </button>
    </template>
  </ModalDialog>
</template>
