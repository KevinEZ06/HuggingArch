// How a run ended, as one function over what its log row / job status says —
// read by every page that shows a run's verdict.
//
// A run's `success` has three values (docs/design.md §6.8): true when it did
// what it was asked, false when it broke, and null when it ran to its end and
// left something outstanding — today only a repair campaign produces that
// (it answered a reviewer and ran out of rounds, nothing confirmed the spec).
// Null is that third ending only once the run is `done`; before that, or on
// a row that carries no `state`, null says nothing at all.
//
// It lives here and not in each page because each page used to answer it
// itself: the Account page grew the third ending, and the Admin run table
// kept two and drew every outstanding campaign as "failed".

export type RunEnding =
  "running" | "interrupted" | "succeeded" | "failed" | "outstanding" | "unknown";

export type RunRow = { state?: string | null; success?: boolean | null };

export function runEnding(run: RunRow): RunEnding {
  if (run.state === "running") return "running";
  if (run.state === "interrupted") return "interrupted";
  if (run.success === true) return "succeeded";
  if (run.success === false) return "failed";
  return run.state === "done" ? "outstanding" : "unknown";
}

/** Green / red / amber / grey: outstanding is neither a success nor a failure. */
export type RunTone = "ok" | "err" | "open" | "none";

export const RUN_ENDING_TONE: Record<RunEnding, RunTone> = {
  running: "none",
  interrupted: "err",
  succeeded: "ok",
  failed: "err",
  outstanding: "open",
  unknown: "none",
};
