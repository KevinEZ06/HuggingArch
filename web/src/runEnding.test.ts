import { describe, expect, it } from "vitest";
import { RUN_ENDING_TONE, runEnding } from "./runEnding";

describe("runEnding", () => {
  // The case that regressed: a campaign that ran to its end and left
  // something outstanding was drawn as "failed" by the Admin run table.
  it("reads a done run with no verdict as outstanding, neither green nor red", () => {
    const ending = runEnding({ state: "done", success: null });
    expect(ending).toBe("outstanding");
    expect(RUN_ENDING_TONE[ending]).toBe("open");
  });

  it("keeps the other endings apart", () => {
    expect(runEnding({ state: "done", success: true })).toBe("succeeded");
    expect(runEnding({ state: "done", success: false })).toBe("failed");
    expect(runEnding({ state: "running", success: null })).toBe("running");
    expect(runEnding({ state: "interrupted", success: null })).toBe("interrupted");
    // a row that does not say whether the run ended says nothing by null
    expect(runEnding({ success: null })).toBe("unknown");
  });
});
