import { describe, expect, it } from "vitest";
import { RUN_ENDING_TONE, runEnding, runSaid } from "./runEnding";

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

describe("runSaid", () => {
  const titleOf = (k: string) => k === "agent_unavailable"
    ? "No configured agent backend could serve the run." : undefined;

  // The case that regressed: the cause was at the END of a thousand
  // characters of the CLI's standard error, so nobody read it.
  it("leads with the cause when the run's agent, not its task, ended it", () => {
    expect(runSaid({ error_kind: "agent_unavailable", message: "Exit code 1: …429…" },
                   "The repair finished.", titleOf))
      .toBe("No configured agent backend could serve the run. Exit code 1: …429…");
  });

  it("is the run's own words when it ended on its task", () => {
    expect(runSaid({ message: "The review did not pass." }, "fallback", titleOf))
      .toBe("The review did not pass.");
    expect(runSaid({}, "fallback", titleOf)).toBe("fallback");
    // a cause with no wording yet must not swallow the run's words
    expect(runSaid({ error_kind: "brand_new", message: "said" }, "f", titleOf))
      .toBe("said");
  });
});
