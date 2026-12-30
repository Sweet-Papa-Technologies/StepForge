<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, useId } from "vue";

/** A dialog over the whole window: keeps the keyboard focus inside, closes on
 *  Esc (not while `busy`), and gives the focus back when it goes. Show it with
 *  `v-if`. Enter submits it, as a form. */
const props = defineProps<{ title: string; busy?: boolean; wide?: boolean }>();
const emit = defineEmits<{ close: []; submit: [] }>();

const id = useId();
const panel = ref<HTMLElement | null>(null);
const before = document.activeElement as HTMLElement | null;

function onKey(e: KeyboardEvent) {
  if (e.key === "Escape") {
    e.stopPropagation();
    if (!props.busy) emit("close");
  } else if (e.key === "Tab") {
    const all = [...(panel.value?.querySelectorAll<HTMLElement>("input:not(:disabled), button:not(:disabled)") ?? [])];
    const [first, last] = [all[0], all[all.length - 1]];
    if (!first || !last) return;
    const now = document.activeElement;
    const outside = !panel.value?.contains(now);
    if (outside || (e.shiftKey ? now === first : now === last)) {
      e.preventDefault();
      (e.shiftKey ? last : first).focus();
    }
  }
}
onMounted(async () => {
  window.addEventListener("keydown", onKey, true);
  await nextTick();
  const p = panel.value;
  (p?.querySelector<HTMLElement>("[data-autofocus]") ?? p?.querySelector<HTMLElement>("input:not(:disabled)"))?.focus();
});
onBeforeUnmount(() => {
  window.removeEventListener("keydown", onKey, true);
  if (before?.isConnected) before.focus();
});
</script>

<template>
  <Teleport to="body">
    <div class="fixed inset-0 z-[70] bg-black/60 flex items-center justify-center p-6">
      <form
        ref="panel"
        role="dialog"
        aria-modal="true"
        :aria-labelledby="id"
        class="w-full max-h-full flex flex-col rounded-lg bg-surface-container border border-outline-variant shadow-xl text-on-surface"
        :class="wide ? 'max-w-3xl' : 'max-w-md'"
        @submit.prevent="emit('submit')"
      >
        <header class="px-5 py-4 border-b border-outline-variant shrink-0">
          <h3 :id="id" class="font-headline-md text-headline-md break-words">{{ title }}</h3>
          <slot name="intro" />
        </header>
        <div class="px-5 py-4 overflow-y-auto min-h-0"><slot /></div>
        <footer class="px-5 py-3 border-t border-outline-variant flex items-center justify-end gap-2 shrink-0">
          <slot name="footer" />
        </footer>
      </form>
    </div>
  </Teleport>
</template>
