import { convertFileSrc } from "@tauri-apps/api/core";

export interface Peaks {
  /** Per-bucket max absolute amplitude, 0..1. */
  data: Float32Array;
  duration: number;
}

const cache = new Map<string, Peaks>();

/** Forget every waveform: a file that was deleted can come back as another song. */
export const clearPeaks = () => cache.clear();

async function decode(filePath: string): Promise<AudioBuffer> {
  const res = await fetch(convertFileSrc(filePath));
  const bytes = await res.arrayBuffer();
  const Ctx: typeof AudioContext =
    (window as any).AudioContext || (window as any).webkitAudioContext;
  const ctx = new Ctx();
  try {
    return await ctx.decodeAudioData(bytes);
  } finally {
    ctx.close();
  }
}

/**
 * Decode an audio file and reduce it to `buckets` peak amplitudes so the
 * waveform reflects the real track rather than a placeholder.
 */
export async function loadPeaks(filePath: string, buckets = 1200): Promise<Peaks> {
  const key = `${filePath}#${buckets}`;
  const hit = cache.get(key);
  if (hit) return hit;

  // Seen once on macOS: the first decode after the app's first start failed, and
  // the same file decoded fine from then on. So a failure gets a second try.
  const buf = await decode(filePath).catch(async () => {
    await new Promise((r) => setTimeout(r, 500));
    return decode(filePath);
  });
  const ch = buf.getChannelData(0);
  const per = Math.max(1, Math.floor(ch.length / buckets));
  const data = new Float32Array(buckets);
  let max = 0;
  for (let i = 0; i < buckets; i++) {
    const start = i * per;
    const end = Math.min(ch.length, start + per);
    let peak = 0;
    for (let j = start; j < end; j++) {
      const v = ch[j] < 0 ? -ch[j] : ch[j];
      if (v > peak) peak = v;
    }
    data[i] = peak;
    if (peak > max) max = peak;
  }
  if (max > 0) for (let i = 0; i < buckets; i++) data[i] /= max;
  const peaks: Peaks = { data, duration: buf.duration };
  cache.set(key, peaks);
  return peaks;
}
