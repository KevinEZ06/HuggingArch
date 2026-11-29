/** In-tab cache for Scaling-panel sweep POSTs, and the sweep's two answers.

A sweep body has two answers (docs/auto_sweep.md §7.5): its SOL answer
(`sol_only`, or a `theoretical_only` body) reads no measurement — a function
of the body alone, cached here and on the server, so switching a dropdown back
to a combination already drawn does not wait on HTTP; and, when its mode reads
measurements, its measured answer — what Kernel Bench holds now, which the tab
cannot know, so it is asked of the server live every time and never held.
The page draws the SOL answer, then the measured one over it.

Keyed by path + the theory body: the measurement-only fields the server's
theory identity drops are dropped here too, so switching a selection mode or
calibration flag cannot miss the SOL answer it already holds. Memory only — a
reload or a new `code_version` from a redeploy starts empty. LRU-capped so a
long click-around cannot grow without bound.
*/
import { fetchJson, type StillComputing } from "./api";

const MAX_ENTRIES = 64;
const store = new Map<string, unknown>();

/** The fields `InferenceEstimateRequest` marks measurement-only. The server's
 * theory identity drops them; the tab's SOL key does the same. */
const THEORY_DROP = new Set([
  "prefer_measured", "selection_mode", "kernel_mix",
  "calibrate_with_mine", "calibration_rows", "sol_only",
]);

function theoryBody(body: unknown): unknown {
  if (!body || typeof body !== "object" || Array.isArray(body)) return body;
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(body)) {
    if (!THEORY_DROP.has(key)) out[key] = value;
  }
  return out;
}

/** Whether a sweep body reads no measurements: its SOL answer alone. */
export function isTheory(body: unknown): boolean {
  const b = body as { selection_mode?: string; sol_only?: boolean } | null;
  return b?.sol_only === true || b?.selection_mode === "theoretical_only";
}

/** The body's SOL answer: the same body, asked for its SOL alone. */
export function solOnly<B extends object>(body: B): B & { sol_only: true } {
  return { ...body, sol_only: true };
}

export function sweepCacheKey(path: string, body: unknown): string {
  return `${path}:${JSON.stringify(theoryBody(body))}`;
}

export function sweepCacheGet<T>(key: string): T | undefined {
  if (!store.has(key)) return undefined;
  const value = store.get(key);
  store.delete(key);
  store.set(key, value);
  return value as T;
}

export function sweepCacheSet(key: string, value: unknown): void {
  if (store.has(key)) store.delete(key);
  store.set(key, value);
  while (store.size > MAX_ENTRIES) {
    const oldest = store.keys().next().value;
    if (oldest === undefined) break;
    store.delete(oldest);
  }
}

/** The tab's answer for a SOL body; never one for a measured body. */
export function readSweepCache<T>(path: string, body: unknown): T | undefined {
  return isTheory(body) ? sweepCacheGet<T>(sweepCacheKey(path, body)) : undefined;
}

export async function fetchSweepCached<T>(
  path: string,
  body: unknown,
  init: RequestInit,
  onStillComputing?: (info: StillComputing) => void,
): Promise<T> {
  const hit = readSweepCache<T>(path, body);
  if (hit !== undefined) return hit;
  const data = await fetchJson<T>(path, {
    ...init,
    method: "POST",
    headers: { "Content-Type": "application/json", ...(init.headers || {}) },
    body: JSON.stringify(body),
  }, onStillComputing);
  if (isTheory(body)) sweepCacheSet(sweepCacheKey(path, body), data);
  return data;
}
