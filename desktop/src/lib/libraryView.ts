import type { Track } from "./types";

/** How the Library is sorted, filtered and laid out. */
export const SORTS = [
  { key: "title", label: "Title" },
  { key: "artist", label: "Artist" },
  { key: "pack", label: "Pack" },
  { key: "bpm", label: "BPM" },
  { key: "length", label: "Length" },
] as const;
export type SortKey = (typeof SORTS)[number]["key"];

/** "" shows everything; `pack:` alone is the songs without one. */
export type Filter = "" | "new" | "convert" | `pack:${string}`;

export function matches(t: Track, filter: Filter, pack: string): boolean {
  if (filter === "new") return t.isOgg && t.status !== "charted";
  if (filter === "convert") return !t.isOgg;
  if (filter.startsWith("pack:")) return pack === filter.slice(5);
  return true;
}

const text = (a: string, b: string) => a.localeCompare(b, undefined, { sensitivity: "base", numeric: true });
/** What a song has no value for goes last. */
const blankLast = <T>(a: T, b: T, by: (a: NonNullable<T>, b: NonNullable<T>) => number) =>
  a && b ? by(a, b) : Number(!a) - Number(!b);

export function sorted(tracks: Track[], key: SortKey, packOf: (base: string) => string): Track[] {
  const by: Record<SortKey, (a: Track, b: Track) => number> = {
    title: () => 0,
    artist: (a, b) => blankLast(a.artist, b.artist, text),
    pack: (a, b) => blankLast(packOf(a.base), packOf(b.base), text),
    bpm: (a, b) => blankLast(a.bpm, b.bpm, (x, y) => x - y),
    length: (a, b) => blankLast(a.durationSec, b.durationSec, (x, y) => x - y),
  };
  return [...tracks].sort((a, b) => by[key](a, b) || text(a.title, b.title));
}

/** Kept between visits, on this computer. The filter is not: songs that seem to
 *  be missing the next day are worse than picking it again. */
const KEY = "stepforge.library";
export function loadView(): { sort: SortKey; compact: boolean } {
  let saved: { sort?: unknown; compact?: unknown } = {};
  try {
    saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") ?? {};
  } catch {
    /* unreadable: the defaults */
  }
  return { sort: SORTS.find((s) => s.key === saved.sort)?.key ?? "title", compact: saved.compact === true };
}
export function saveView(view: { sort: SortKey; compact: boolean }) {
  try {
    localStorage.setItem(KEY, JSON.stringify(view));
  } catch {
    /* no storage: it lasts until the app closes */
  }
}
