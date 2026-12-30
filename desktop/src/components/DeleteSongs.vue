<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { api } from "../lib/api";
import { clearPeaks } from "../lib/audio";
import { useBatch } from "../stores/batch";
import { useEngine } from "../stores/engine";
import type { DeletePreview, Track } from "../lib/types";
import ModalDialog from "./ModalDialog.vue";
import Spinner from "./Spinner.vue";

/** Asks before deleting songs, says what goes and what stays, and does it.
 *  Copies in the game stay unless the user ticks the box. */
const props = defineProps<{ tracks: Track[] }>();
const emit = defineEmits<{
  close: [];
  /** After every run, also one in which some songs failed. */
  deleted: [result: { songs: Track[]; fromGame: boolean; inGame: number }];
}>();
const engine = useEngine();
const batch = useBatch();

/** Songs still to delete: all of them, then the ones that failed. */
const todo = ref<Track[]>([...props.tracks]);
const preview = ref<Record<string, DeletePreview> | null>(null);
const problem = ref("");
const fromGame = ref(false);
/** Index of the song being deleted, or null. */
const at = ref<number | null>(null);
const failed = ref<{ title: string; error: string }[]>([]);

const one = computed(() => todo.value.length === 1);
const what = computed(() => (one.value ? `“${todo.value[0].title}”` : `${todo.value.length} songs`));
const inGame = computed(() => todo.value.filter((t) => preview.value?.[t.base]?.inGame.length));
const copies = computed(() => inGame.value.flatMap((t) => preview.value![t.base].inGame));
const handPlaced = computed(() => todo.value.flatMap((t) => preview.value?.[t.base]?.handPlaced ?? []));
/** `…/Songs/My Mix/Artist - Song` -> `My Mix / Artist - Song`. */
const place = (p: string) => p.split(/[\\/]/).filter(Boolean).slice(-2).join(" / ");

onMounted(async () => {
  try {
    const found = await api.deletePreview(todo.value.map((t) => t.base));
    preview.value = Object.fromEntries(found.map((p) => [p.base, p]));
  } catch (e) {
    problem.value = String(e);
  }
});

async function run() {
  if (at.value !== null || !preview.value) return;
  const songs = [...todo.value];
  const gameToo = fromGame.value;
  const done: Track[] = [];
  failed.value = [];
  for (const [i, t] of songs.entries()) {
    at.value = i;
    try {
      // A run can have started since the dialog opened.
      if (batch.running || engine.busyFor(t.id)) throw "StepForge is still working on this song. Wait for it to finish.";
      await api.deleteSong(t.base, gameToo && !!preview.value[t.base]?.inGame.length);
      engine.forget(t.id);
      done.push(t);
    } catch (e) {
      failed.value.push({ title: t.title, error: String(e) });
    }
  }
  clearPeaks();
  const had = done.filter((t) => preview.value?.[t.base]?.inGame.length).length;
  todo.value = songs.filter((t) => !done.includes(t));
  at.value = null;
  if (done.length) emit("deleted", { songs: done, fromGame: gameToo, inGame: had });
  if (!todo.value.length) emit("close");
}

const button = "px-3 py-1.5 rounded border border-outline-variant hover:bg-surface-variant text-[12px] disabled:opacity-40";
</script>

<template>
  <ModalDialog
    :title="failed.length && at === null ? `${what} could not be deleted` : `Delete ${what}?`"
    :busy="at !== null"
    @close="emit('close')"
    @submit="run"
  >
    <div class="flex flex-col gap-3 text-[13px] text-on-surface-variant">
      <template v-if="failed.length && at === null">
        <p>{{ one ? "It is" : "They are" }} still in your library, so you can try again. Something may have been removed already.</p>
        <ul class="max-h-52 overflow-y-auto flex flex-col gap-2">
          <li v-for="f in failed" :key="f.title" class="break-words">
            <span class="text-on-surface">{{ f.title }}</span>
            <span class="block text-error whitespace-pre-wrap text-[12px]">{{ f.error }}</span>
          </li>
        </ul>
      </template>

      <template v-else>
        <ul v-if="!one" class="max-h-36 overflow-y-auto rounded border border-outline-variant bg-surface-container-lowest px-3 py-2 text-on-surface">
          <li v-for="t in todo" :key="t.base" class="truncate" :title="t.title">
            {{ t.title }}<span v-if="t.artist" class="text-on-surface-variant"> · {{ t.artist }}</span>
          </li>
        </ul>
        <p>
          This removes {{ one ? "the song" : "these songs" }} from StepForge, with {{ one ? "its" : "their" }} charts, artwork and
          any edits you made. <b class="text-on-surface">You cannot undo it.</b>
        </p>
        <p v-if="!handPlaced.length">The music {{ one ? "file" : "files" }} you imported {{ one ? "it" : "them" }} from will not be touched.</p>
        <div v-else class="rounded border border-tertiary-fixed-dim/50 px-3 py-2 text-tertiary-fixed-dim">
          <p>
            {{ handPlaced.length === 1 ? "This file was" : "These files were" }} put in StepForge’s own folder by hand and will be deleted.
            If you have no other copy, save {{ handPlaced.length === 1 ? "it" : "them" }} somewhere else first:
          </p>
          <ul class="mt-1 max-h-24 overflow-y-auto text-[12px]">
            <li v-for="p in handPlaced" :key="p" class="break-all">{{ p }}</li>
          </ul>
        </div>

        <p v-if="problem" class="text-error whitespace-pre-wrap">{{ problem }}</p>
        <p v-else-if="!preview" class="flex items-center gap-2"><Spinner :size="14" /> Checking for copies in your game…</p>
        <label
          v-else-if="copies.length"
          class="flex items-start gap-3 rounded border border-outline-variant px-3 py-2 cursor-pointer hover:bg-surface-variant/40"
        >
          <input v-model="fromGame" type="checkbox" class="mt-0.5 w-4 h-4 shrink-0 accent-[#bc13fe]" :disabled="at !== null" />
          <span class="min-w-0">
            <span class="block text-on-surface">Also remove {{ one ? "it " : "" }}from the game</span>
            <span class="block text-[12px]">
              {{
                fromGame
                  ? "This is deleted from your game’s Songs folder too:"
                  : one
                    ? "Leave this off and you can still play it there:"
                    : `${inGame.length} of these songs ${inGame.length === 1 ? "is" : "are"} in your game. Leave this off and you can still play ${inGame.length === 1 ? "it" : "them"} there:`
              }}
            </span>
            <span class="block max-h-24 overflow-y-auto text-[12px]">
              <span v-for="p in copies" :key="p" class="block break-words" :title="p">{{ place(p) }}</span>
            </span>
          </span>
        </label>
      </template>
    </div>

    <template #footer>
      <span v-if="at !== null" class="mr-auto text-[12px] text-on-surface-variant flex items-center gap-2" role="status">
        <Spinner :size="14" /> {{ one ? "Deleting…" : `Deleting ${at + 1} of ${todo.length}…` }}
      </span>
      <button type="button" data-autofocus :class="button" :disabled="at !== null" @click="emit('close')">
        {{ failed.length ? "Close" : "Cancel" }}
      </button>
      <button
        type="submit"
        class="px-4 py-1.5 rounded bg-error text-on-error hover:brightness-110 text-[12px] disabled:opacity-40"
        :disabled="at !== null || !preview"
      >
        {{ failed.length && at === null ? "Try again" : one ? "Delete song" : `Delete ${todo.length} songs` }}
      </button>
    </template>
  </ModalDialog>
</template>
