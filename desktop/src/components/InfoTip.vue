<script setup lang="ts">
import { ref } from "vue";

/** An info icon that explains the control beside it: on hover, and when it has
 *  the keyboard focus. Put `id` on that control's `aria-describedby`. */
defineProps<{ id: string; label: string; text: string }>();
const hovered = ref(false);
const focused = ref(false);
</script>

<template>
  <span class="inline-flex shrink-0" @mouseenter="hovered = true" @mouseleave="hovered = false">
    <button
      type="button"
      class="flex items-center rounded text-on-surface-variant hover:text-on-surface focus-visible:text-on-surface focus-visible:outline focus-visible:outline-1 focus-visible:outline-secondary"
      :aria-label="`About ${label}`"
      :aria-describedby="id"
      @focus="focused = true"
      @blur="focused = false"
      @keydown.esc="hovered = focused = false"
    >
      <span class="material-symbols-outlined text-[14px]" aria-hidden="true">info</span>
    </button>
    <span
      v-show="hovered || focused"
      :id="id"
      role="tooltip"
      class="absolute z-20 left-0 top-full mt-0.5 max-w-xs px-2.5 py-1.5 rounded border border-outline-variant bg-surface-container-high text-on-surface text-[11px] leading-snug shadow-lg pointer-events-none"
    >{{ text }}</span>
  </span>
</template>
