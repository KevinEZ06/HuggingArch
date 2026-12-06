import { describe, expect, test } from "vitest";
import { computeGraphQuery, type GraphDeployment, type GraphTarget } from "./ComputeGraph";
import { benchJobsBody } from "./BenchExport";

const TARGET: GraphTarget = {
  modelId: "deepseek-ai/DeepSeek-V3",
  gpuSku: "H100-SXM",
  framework: "vllm",
  precision: "kv_fp8",
  cpScheme: "pcp",
  epLoadFactor: 1.4,
  par: {
    pp: 1, tp_attention: 8, tp_dense_ffn: 8, tp_moe_expert: 1,
    ep_moe: 8, cp: 1, dp_attention: 1, dp_replicas: 1,
  },
  workload: {
    avgInputTokens: 4096, avgOutputTokens: 256, prefixCachedTokens: 0,
    speculativeDraftTokens: 1, batch: { prefill: 2, decode: 64 },
  },
};

/** Every deployment fact, each changed on its own. The oracle below is that a
 *  change here must reach the wire: a fact a route drops leaves its request
 *  byte-identical, which is how the card went missing from the graph query
 *  (the page drew a DeepSeek-V3 decode with no `mla_q_concat_kv_insert`,
 *  because a card nobody named claims no device-gated kernel).
 *
 *  Keyed by fact, `Record<keyof Required<GraphDeployment>, …>`, so a fact
 *  added to the inventory has to be moved here too — the types alone would
 *  accept a route whose handler for it does nothing, and this is what catches
 *  that. */
const MOVES: Record<keyof Required<GraphDeployment>, GraphTarget> = {
  modelId: { ...TARGET, modelId: "Qwen/Qwen3-8B" },
  gpuSku: { ...TARGET, gpuSku: "B200" },
  framework: { ...TARGET, framework: "sglang" },
  precision: { ...TARGET, precision: "" },   // as shipped
  cpScheme: { ...TARGET, cpScheme: "ulysses" },
  par: { ...TARGET, par: { ...TARGET.par, ep_moe: 16 } },
  epLoadFactor: { ...TARGET, epLoadFactor: 2.2 },
};

const EACH_FACT = Object.entries(MOVES) as Array<[string, GraphTarget]>;

describe("the deployment a route describes", () => {
  test.each(EACH_FACT)("the graph query carries the %s", (_what, moved) => {
    expect(computeGraphQuery(moved, { phase: "decode" }).toString())
      .not.toBe(computeGraphQuery(TARGET, { phase: "decode" }).toString());
  });

  test.each(EACH_FACT)("the bench export carries the %s", (_what, moved) => {
    expect(JSON.stringify(benchJobsBody(moved, { phase: "decode" })))
      .not.toBe(JSON.stringify(benchJobsBody(TARGET, { phase: "decode" })));
  });

  test("both routes name the same card, mesh and ρ", () => {
    const qs = computeGraphQuery(TARGET, { phase: "decode" });
    const body = benchJobsBody(TARGET, { phase: "decode" });
    const parallel = body.parallel as Record<string, number | string>;
    expect(qs.get("gpu_sku")).toBe(body.gpu_sku);
    expect(qs.get("model_id")).toBe(body.model_id);
    // The wire names, pinned: a fact can reach both routes under the wrong
    // name and the mutation tests above would still pass.
    expect(qs.get("framework")).toBe(body.framework);
    expect(qs.get("precision")).toBe(JSON.stringify(
      (body as { precision: unknown }).precision));
    expect(Number(qs.get("ep_load_factor"))).toBe(parallel.ep_load_factor);
    expect(qs.get("cp_scheme")).toBe(parallel.cp_scheme);
    for (const [axis, degree] of Object.entries(TARGET.par)) {
      expect(Number(qs.get(axis))).toBe(degree);
      expect(parallel[axis]).toBe(degree);
    }
  });
});
