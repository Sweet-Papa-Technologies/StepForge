<script setup lang="ts">
import { convertFileSrc } from "@tauri-apps/api/core";
import { computed, ref, watch } from "vue";
import { MEDIA_NEEDS_BLOB } from "../lib/mediaSrc";

/** A song's banner or background: what is set, and a button to pick another. */
const props = defineProps<{
  kind: "banner" | "background";
  /** The file, or null when none is set. */
  path: string | null;
  /** Changes when the file was replaced under the same name. */
  version: number;
}>();
defineEmits<{ pick: [] }>();

const name = computed(() => props.path?.split(/[\\/]/).pop() ?? "");
const isVideo = computed(() => /\.(mp4|mov|webm|avi|mpe?g)$/i.test(name.value));
const src = computed(() => (props.path ? `${convertFileSrc(props.path)}?v=${props.version}` : ""));

/** The web view cannot show it: a video format it does not play, or any video on
 *  Linux (see lib/mediaSrc). The icon and the name say what is linked. */
const noPreview = ref(false);
watch(src, () => (noPreview.value = isVideo.value && MEDIA_NEEDS_BLOB), { immediate: true });
</script>

<template>
  <div class="min-w-0">
    <div
      class="relative h-14 rounded border border-outline-variant bg-surface-container-lowest overflow-hidden flex items-center justify-center"
      :title="path ?? undefined"
    >
      <span v-if="!path" class="material-symbols-outlined text-on-surface-variant/50 text-[18px]">image</span>
      <template v-else-if="isVideo">
        <!-- #t: a frame a little way in, as many videos start on black -->
        <video
          v-if="!noPreview"
          :key="src"
          :src="`${src}#t=1`"
          class="w-full h-full object-cover"
          muted
          playsinline
          preload="metadata"
          :aria-label="`${kind} video`"
          @error="noPreview = true"
        ></video>
        <span
          class="material-symbols-outlined text-on-surface"
          :class="noPreview ? 'text-[22px]' : 'absolute left-1 bottom-1 text-[14px] rounded bg-black/60 p-0.5'"
          aria-hidden="true"
        >movie</span>
      </template>
      <img v-else-if="!noPreview" :src="src" class="w-full h-full object-cover" :alt="kind" @error="noPreview = true" />
      <span v-else class="material-symbols-outlined text-on-surface-variant text-[18px]" title="This image cannot be shown">broken_image</span>
    </div>
    <p v-if="path" class="mt-0.5 text-[10px] text-on-surface-variant truncate" :title="name">{{ isVideo ? "Video: " : "" }}{{ name }}</p>
    <button
      type="button"
      class="w-full mt-1 py-1 rounded border border-outline-variant text-on-surface hover:bg-surface-variant text-[10px] font-label-mono capitalize"
      @click="$emit('pick')"
    >
      {{ kind }}…
    </button>
  </div>
</template>
