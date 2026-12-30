<script setup lang="ts">
import { computed, onBeforeUnmount, reactive, ref, watch } from "vue";
import { api } from "../lib/api";
import { useLibrary } from "../stores/library";
import { useSettings } from "../stores/settings";
import type { PackInfo, Track } from "../lib/types";
import ModalDialog from "./ModalDialog.vue";
import PackCombobox from "./PackCombobox.vue";

/** What the user sets about a song (title, artist, pack, export folder name),
 *  with one Save. Going to another song or screen with unsaved changes asks
 *  what to do with them, through `lib.unsaved`. */
const props = defineProps<{
  track: Track;
  packInfo: PackInfo | null;
  packOptions: { name: string; note?: string }[];
  /** Read the packs again, after a save. */
  reloadPacks: () => Promise<void>;
}>();
const emit = defineEmits<{ saved: [message: string] }>();
const lib = useLibrary();
const settings = useSettings();

/** Where a song goes that has no pack (`installs::DEFAULT_PACK`). */
const NO_PACK = "StepForge";

type Fields = { title: string; artist: string; folder: string; pack: string };
const KEYS = ["title", "artist", "folder", "pack"] as const;
const saved = computed<Fields>(() => ({
  title: props.track.title,
  artist: props.track.artist,
  folder: props.track.folder,
  pack: props.packInfo?.assignments[props.track.base] ?? "",
}));
const draft = reactive<Fields>({ ...saved.value });
const reset = () => Object.assign(draft, saved.value);

watch(() => props.track.base, reset);
// Saved from somewhere else (imported again, filed by a bulk run): show it,
// unless the user is changing that very field.
for (const k of KEYS)
  watch(
    () => saved.value[k],
    (now, was) => {
      if (draft[k].trim() === was) draft[k] = now;
    },
    { flush: "sync" },
  );

const changed = computed(() => KEYS.some((k) => draft[k].trim() !== saved.value[k]));
const saving = ref(false);
const canSave = computed(() => !saving.value && !!draft.title.trim() && (changed.value || !props.track.registered));

/** The folder name the song would get by itself. */
const suggested = ref("");
let timer: number | undefined;
watch(
  () => [props.track.id, draft.title, draft.artist] as const,
  ([id, title, artist], was) => {
    window.clearTimeout(timer);
    const typing = was?.[0] === id;
    if (!typing) suggested.value = ""; // it is about the song before this one
    timer = window.setTimeout(
      async () => {
        const name = await api.defaultFolder(id, title, artist).catch(() => "");
        if (props.track.id === id && draft.title === title && draft.artist === artist) suggested.value = name;
      },
      typing ? 200 : 0,
    );
  },
  { immediate: true },
);

const folder = computed(() => draft.folder.trim() || suggested.value);
const pack = computed(() => draft.pack.trim() || NO_PACK);
const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();
/** Another song that would go in the same folder of the same pack. */
const clash = computed(() =>
  lib.tracks.find(
    (t) =>
      t.base !== props.track.base &&
      same(t.folder, folder.value) &&
      same(props.packInfo?.assignments[t.base] ?? NO_PACK, pack.value),
  ),
);
/** Filing a run of songs into one pack: a click each, not the name again. */
const lastPack = computed(() => (draft.pack.trim() ? "" : (settings.value.lastPack ?? "")));

async function save(): Promise<boolean> {
  if (!canSave.value) return false;
  saving.value = true;
  lib.error = null;
  const { id, title } = { id: props.track.id, title: draft.title.trim() };
  const filed = draft.pack.trim();
  try {
    const r = await api.saveSong({ trackId: id, title, artist: draft.artist, folder: draft.folder, pack: filed });
    if (filed && settings.value.lastPack !== filed) {
      settings.value.lastPack = filed;
      void settings.save();
    }
    await Promise.all([lib.refresh(), props.reloadPacks()]);
    reset(); // a folder name may have been saved without characters no folder can have
    const name = `Saved “${title}”.`;
    emit(
      "saved",
      r.move
        ? `${name} Your game still has it in the old place. Install the song to move it.`
        : r.inGame
          ? `${name} The copy in your game is updated too. To see it, choose Reload Songs/Courses in the game’s options.`
          : r.charts
            ? `${name} Its charts are updated. Install the song to put them in your game.`
            : `${name} Its charts will carry this name.`,
    );
    return true;
  } catch (e) {
    lib.error = String(e);
    return false;
  } finally {
    saving.value = false;
  }
}

/* ---- leaving with unsaved changes ---- */
const answer = ref<((leave: boolean) => void) | null>(null);
function finish(leave: boolean) {
  answer.value?.(leave);
  answer.value = null;
}
function discard() {
  reset();
  finish(true);
}
/** Stays when saving fails: the reason is on this screen. */
const saveAndLeave = async () => finish(await save());

lib.unsaved = {
  dirty: () => changed.value,
  ask: () => {
    finish(false);
    return new Promise<boolean>((resolve) => (answer.value = resolve));
  },
};
onBeforeUnmount(() => {
  window.clearTimeout(timer);
  finish(false);
  lib.unsaved = null;
});

const field = "w-full bg-surface-container-lowest border border-outline-variant rounded p-2 text-[13px] text-on-surface outline-none focus:border-secondary";
const link = "text-[11px] text-secondary-container hover:underline text-left break-words";
</script>

<template>
  <form @submit.prevent="save">
    <span class="text-on-surface-variant text-[10px] font-label-mono uppercase tracking-widest mb-2 block">Song details</span>

    <label class="block mb-2">
      <span class="block text-[11px] text-on-surface-variant mb-1">Title</span>
      <input v-model="draft.title" :class="[field, draft.title.trim() ? '' : 'border-error']" />
    </label>
    <label class="block mb-2">
      <span class="block text-[11px] text-on-surface-variant mb-1">Artist</span>
      <input v-model="draft.artist" :class="field" />
    </label>

    <div class="mb-2">
      <span class="block text-[11px] text-on-surface-variant mb-1">Pack</span>
      <PackCombobox v-model="draft.pack" :options="packOptions" placeholder="No pack" label="Pack" />
      <button v-if="lastPack" type="button" :class="link" @click="draft.pack = lastPack">Use “{{ lastPack }}”</button>
    </div>

    <label class="block">
      <span class="block text-[11px] text-on-surface-variant mb-1">Export folder name</span>
      <input v-model="draft.folder" :class="field" :placeholder="suggested" spellcheck="false" autocomplete="off" />
    </label>
    <button v-if="suggested && folder !== suggested" type="button" :class="link" @click="draft.folder = suggested">
      Use “{{ suggested }}”
    </button>
    <p v-if="clash" class="text-[11px] text-tertiary-fixed-dim mt-1">
      “{{ clash.title }}” uses this folder name in the same pack, so only one of them can be installed. Change one of the names.
    </p>
    <p class="text-[11px] text-on-surface-variant mt-1 mb-2 break-words">Folder in the game: {{ pack }} / {{ folder }}</p>

    <button
      type="submit"
      class="w-full py-2 border font-label-mono rounded transition-all disabled:opacity-40"
      :class="
        changed
          ? 'bg-primary-container text-on-primary-container border-transparent hover:bg-primary hover:text-on-primary'
          : 'border-outline-variant text-on-surface hover:bg-surface-variant'
      "
      :disabled="!canSave"
    >
      {{ saving ? "Saving…" : "Save changes" }}
    </button>
    <p class="text-[11px] text-on-surface-variant mt-1">
      {{
        track.registered
          ? "Charts you already made are updated too."
          : "StepForge guessed the title and artist. Save them if they are right."
      }}
    </p>

    <ModalDialog
      v-if="answer"
      :title="`Save changes to “${saved.title}”?`"
      :busy="saving"
      @close="finish(false)"
      @submit="saveAndLeave"
    >
      <p class="text-[13px] text-on-surface-variant">You changed this song’s details and have not saved them.</p>
      <template #footer>
        <button
          type="button"
          class="mr-auto px-3 py-1.5 rounded border border-outline-variant hover:bg-surface-variant text-[12px] disabled:opacity-40"
          :disabled="saving"
          @click="finish(false)"
        >
          Keep editing
        </button>
        <button
          type="button"
          class="px-3 py-1.5 rounded border border-outline-variant hover:bg-surface-variant text-[12px] disabled:opacity-40"
          :disabled="saving"
          @click="discard"
        >
          Discard
        </button>
        <button
          type="submit"
          data-autofocus
          class="px-4 py-1.5 rounded bg-primary-container text-on-primary-container hover:bg-primary text-[12px] disabled:opacity-40"
          :disabled="!canSave"
        >
          {{ saving ? "Saving…" : "Save" }}
        </button>
      </template>
    </ModalDialog>
  </form>
</template>
