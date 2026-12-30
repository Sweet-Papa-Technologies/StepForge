<script setup lang="ts">
/** Files can be dropped anywhere on the Library; this is where it says so. */
defineProps<{ disabled?: boolean; busy?: boolean }>();
defineEmits<{ (e: "pick"): void }>();
</script>

<template>
  <button
    type="button"
    class="w-full h-28 rounded-xl border-2 border-dashed border-outline-variant bg-surface-container hover:border-secondary hover:bg-surface-container-high transition-all duration-300 flex flex-col items-center justify-center group disabled:opacity-50 disabled:hover:border-outline-variant"
    :disabled="busy || disabled"
    @click="$emit('pick')"
  >
    <div class="w-9 h-9 rounded-full bg-surface-variant flex items-center justify-center mb-2 group-hover:bg-secondary-container group-hover:text-on-secondary-container transition-colors">
      <span class="material-symbols-outlined" :class="{ spinner: busy }">
        {{ busy ? "progress_activity" : "cloud_upload" }}
      </span>
    </div>
    <p class="font-label-mono text-on-surface">
      {{ busy ? "Transcoding to .ogg…" : disabled ? "ffmpeg required to import" : "Drop songs here, or click to choose" }}
    </p>
    <p class="text-[11px] text-on-surface-variant mt-1">.ogg, .wav, .mp3, .flac (.m4a and others need ffmpeg) — converted to .ogg</p>
  </button>
</template>
