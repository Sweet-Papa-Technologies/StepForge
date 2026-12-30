<script setup lang="ts">
/** The difficulties to chart, as buttons to switch on and off. The selection is
 *  always in the order of `offered`. */
const props = defineProps<{
  modelValue: string[];
  offered: string[];
  /** Exactly one at a time. */
  single?: boolean;
  small?: boolean;
}>();
const emit = defineEmits<{ "update:modelValue": [value: string[]] }>();

function toggle(d: string) {
  const on = props.modelValue.includes(d);
  emit("update:modelValue", props.single ? [d] : props.offered.filter((x) => (x === d ? !on : props.modelValue.includes(x))));
}
</script>

<template>
  <div class="flex flex-wrap gap-2" role="group" aria-label="Difficulties">
    <button
      v-for="d in offered"
      :key="d"
      type="button"
      class="rounded-full border capitalize transition-colors"
      :class="[
        small ? 'px-3 py-1 text-[12px]' : 'px-4 py-2 font-body-md text-body-md',
        modelValue.includes(d)
          ? 'bg-surface-variant border-primary text-primary'
          : 'border-outline-variant text-on-surface hover:bg-surface-variant',
      ]"
      :aria-pressed="modelValue.includes(d)"
      @click="toggle(d)"
    >
      {{ d }}
    </button>
  </div>
</template>
