import { useState } from "react";
import { fetchJson } from "../api";
import { precisionBody } from "../precision";
import { writeDeployment, type DeploymentSink, type GraphStep, type GraphTarget } from "./ComputeGraph";

/** The answer of `/inference/bench/plan-jobs`: the jobs.jsonl text the
 *  harness's own writer produced, and the ops of this step that carry no
 *  kernel signature. */
type PlanJobs = {
  jsonl: string;
  job_count: number;
  dropped: string[];
  filename: string;
};

/** The deployment as `/inference/bench/plan-jobs` body fields. The same
 *  inventory the graph query writes (`GraphDeployment`), in this endpoint's
 *  shape: the mesh is one nested `parallel` object, not flattened axes — the
 *  per-rank shape of every job comes from all of it, including the CP scheme
 *  and the routing skew the estimate priced the expert cells at. */
const BENCH_DEPLOYMENT: DeploymentSink<Record<string, unknown>> = {
  modelId: (v, body) => { body.model_id = v.trim(); },
  // The estimate's card. Framework dispatch can make a mixed-precision key
  // card-dependent, so a queue plan is never card-free.
  gpuSku: (v, body) => { body.gpu_sku = v; },
  framework: (v, body) => { if (v) body.framework = v; },
  precision: (v, body) => Object.assign(body, precisionBody(v)),
  par: (v, body) => { body.parallel = { ...(body.parallel as object), ...v }; },
  cpScheme: (v, body) => {
    if (v) body.parallel = { ...(body.parallel as object), cp_scheme: v };
  },
  epLoadFactor: (v, body) => {
    if (Number.isFinite(v)) {
      body.parallel = { ...(body.parallel as object), ep_load_factor: v };
    }
  },
};

/** The request body for `/inference/bench/plan-jobs` — the step on screen, as
 *  the estimate reported it.
 *
 *  Every field is an input of `kernel_bench.plan.build_jobs_over_points` under
 *  the name that builder reads it by; the numbers are the estimate's own
 *  (`graphWorkload`), which is why a job exported here is keyed at the shapes
 *  the per-op table showed. The same deployment inventory
 *  (`GraphDeployment`) and the same four workload fields
 *  `computeGraphQuery` sends, so the graph drawn and the jobs exported
 *  describe one step on one card.
 */
export function benchJobsBody(target: GraphTarget, step: GraphStep): Record<string, unknown> {
  const { workload: w } = target;
  const { phase } = step;
  // The planner builds jobs for the step's OWN forward: it takes a framework
  // name, not a deployment, and nothing in its request names a forward. A
  // draft forward exported as the verify one would be jobs keyed at the
  // wrong width, so it is refused here rather than silently widened. (The
  // planner carrying the forward is the fix; see `GraphDeployment`.)
  if (step.forward && step.forward !== "step") {
    throw new Error(
      `the bench planner cannot plan the ${step.forward} forward: its jobs `
      + `are the step's own`);
  }
  const body = writeDeployment(
    target, { phase } as Record<string, unknown>, BENCH_DEPLOYMENT);
  if (phase === "encode") {
    // The encode step is the media's, with no language-model workload.
    if (!target.encode) throw new Error("an encode export needs the encoder's step");
    body.media = target.encode.media;
    body.batch_size = target.encode.batch;
    return body;
  }
  for (const [k, v] of Object.entries({
    avg_input_tokens: w.avgInputTokens,
    avg_output_tokens: w.avgOutputTokens,
    prefix_cached_tokens: w.prefixCachedTokens,
    speculative_draft_tokens: w.speculativeDraftTokens,
    batch_size: w.batch[phase],
  })) if (typeof v === "number" && Number.isFinite(v)) body[k] = Math.round(v);
  return body;
}

/** One op this export does not carry, named as the planner named it. The
 *  planner's note is `<op> [<node>]: <why>` for a drop it can explain, and a
 *  bare op name for one that simply has no signature; the op is what a reader
 *  needs first. */
function droppedOp(note: string): string {
  const head = note.split(":")[0] ?? note;
  return (head.split("[")[0] ?? head).trim() || note;
}

/** Download the step on screen as Kernel Bench jobs — the same `jobs.jsonl`
 *  `hbench plan` writes, so the shapes just planned can be measured on a GPU
 *  box without re-typing them as CLI flags.
 *
 *  The bytes come from the server (the harness's own writer): re-serializing
 *  the job dicts here would be a second statement of the file format, and the
 *  harness reads this file back line by line.
 */
export function BenchJobsExport({ target, step }: { target: GraphTarget; step: GraphStep }) {
  const { phase } = step;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [plan, setPlan] = useState<PlanJobs | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    setPlan(null);
    try {
      const data = await fetchJson<PlanJobs>("/inference/bench/plan-jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(benchJobsBody(target, step)),
      });
      setPlan(data);
      const blob = new Blob([data.jsonl], { type: "application/x-ndjson" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = data.filename;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  // Each op once, in the order the planner reported it; the full note is the
  // tooltip, because a drop with a reason says which projection is missing.
  const ops: string[] = [];
  for (const note of plan?.dropped ?? []) {
    const op = droppedOp(note);
    if (!ops.includes(op)) ops.push(op);
  }

  return (
    <span className="inline-flex flex-wrap items-center gap-2 text-xs" data-bench-export="">
      <button
        type="button"
        id={`infer-bench-export-${phase}`}
        className="px-2 py-1 border border-gray-300 rounded text-gray-600 hover:bg-amber-50 hover:border-amber-300 disabled:opacity-50"
        title="Download this step as Kernel Bench jobs (jobs.jsonl) — the same file `hbench plan` writes, for the deployment and workload on screen."
        disabled={busy}
        onClick={() => void run()}
      >
        {busy ? "Planning…" : "Export bench jobs"}
      </button>
      {error ? (
        <span id={`infer-bench-export-error-${phase}`} role="alert" className="text-red-700">
          Export failed: {error}
        </span>
      ) : plan ? (
        <span id={`infer-bench-export-note-${phase}`} className="text-gray-500">
          {plan.job_count} job{plan.job_count === 1 ? "" : "s"} → {plan.filename}
          {ops.length > 0 ? (
            <>
              {" · "}
              <span
                className="text-amber-700"
                data-bench-export-dropped=""
                title={plan.dropped.join("\n")}
              >
                no kernel signature, not exported: {ops.join(", ")}
              </span>
            </>
          ) : null}
        </span>
      ) : null}
    </span>
  );
}
