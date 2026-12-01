import { describe, expect, test } from "vitest";

import {
  readSweepCache,
  sweepCacheKey,
  sweepCacheSet,
} from "./sweepCache";

describe("sweepCache theory keys", () => {
  test("measurement-only fields do not miss the SOL answer", () => {
    const path = "/inference/estimate-parallel-sweep/test";
    const measured = {
      model_id: "a/b", contexts: [4096], selection_mode: "envelope",
      calibrate_with_mine: true, sol_only: true,
    };
    const theoretical = {
      model_id: "a/b", contexts: [4096], selection_mode: "theoretical_only",
      calibrate_with_mine: false, sol_only: true,
    };
    expect(sweepCacheKey(path, measured)).toBe(
      sweepCacheKey(path, theoretical));

    const answer = { by_mode: {} };
    sweepCacheSet(sweepCacheKey(path, measured), answer);
    expect(readSweepCache(path, theoretical)).toBe(answer);
  });

  test("a real theory field still changes the key", () => {
    const path = "/inference/estimate-sweep/test";
    expect(sweepCacheKey(path, { model_id: "a/b", avg_output_tokens: 1 }))
      .not.toBe(sweepCacheKey(path, { model_id: "a/b", avg_output_tokens: 2 }));
  });
});
