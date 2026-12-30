import { getCurrentWebview } from "@tauri-apps/api/webview";
import { onBeforeUnmount, onMounted, ref } from "vue";

/** What the engine can import (`AUDIO_EXTS` in commands.rs). */
export const AUDIO_EXTS = ["ogg", "wav", "mp3", "flac", "m4a", "aac"];
/** What the app takes as artwork (`artwork.rs` has the same lists). */
export const IMAGE_EXTS = ["png", "jpg", "jpeg", "webp"];
export const VIDEO_EXTS = ["mp4", "mov", "webm", "avi", "mpg", "mpeg"];

export const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;
const extOf = (path: string) => /\.([^.]+)$/.exec(fileName(path))?.[1].toLowerCase() ?? "";
export const isAudio = (path: string) => AUDIO_EXTS.includes(extOf(path));
export const isImage = (path: string) => IMAGE_EXTS.includes(extOf(path));
export const isVideo = (path: string) => VIDEO_EXTS.includes(extOf(path));

/** Files held over the window, and the `data-drop` they are over ("" for none). */
export interface Drag {
  paths: string[];
  over: string;
}

/** The `data-drop` of what is at this point of a drag event.
 *
 *  Tauri calls every position physical, but only the one on Windows is: macOS
 *  and Linux report the window's own units (wry's drag_drop.rs, 0.55), which are
 *  the page's. Dividing those too would halve them on a Retina screen. */
function targetAt({ x, y }: { x: number; y: number }): string {
  const scale = /windows/i.test(navigator.userAgent) ? window.devicePixelRatio : 1;
  return document.elementFromPoint(x / scale, y / scale)?.closest<HTMLElement>("[data-drop]")?.dataset.drop ?? "";
}

/** Files dropped on the window while this component is shown. A web page gets no
 *  file paths from a drop, so this listens to Tauri's events. */
export function useFileDrop(onDrop: (paths: string[], target: string) => void) {
  const drag = ref<Drag | null>(null);
  let stop: (() => void) | undefined;
  let gone = false;
  onMounted(async () => {
    const off = await getCurrentWebview().onDragDropEvent(({ payload: e }) => {
      if (e.type === "enter") {
        drag.value = e.paths.length ? { paths: e.paths, over: targetAt(e.position) } : null;
      } else if (e.type === "over") {
        const over = targetAt(e.position);
        if (drag.value && drag.value.over !== over) drag.value = { ...drag.value, over };
      } else {
        drag.value = null;
        if (e.type === "drop" && e.paths.length) onDrop(e.paths, targetAt(e.position));
      }
    });
    if (gone) off();
    else stop = off;
  });
  onBeforeUnmount(() => {
    gone = true;
    stop?.();
  });
  return drag;
}
