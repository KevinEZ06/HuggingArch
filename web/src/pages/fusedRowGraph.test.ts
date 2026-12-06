import { describe, expect, test } from "vitest";
import { computeGraphQuery, findFusedNode, type GraphTarget } from "./ComputeGraph";
import type { BlockNode } from "./BlockDag";
import { benchJobsBody } from "./BenchExport";
import { fusedSubgraphRefusal } from "./PhaseTable";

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
    speculativeDraftTokens: 3, batch: { prefill: 2, decode: 64 },
  },
};

/** A decode step as the page draws it: the same fused op in three blocks, each
 *  its own launch with its own `uid` and its own width — the shape of
 *  DeepSeek-V3's decode (3 dense layers, 58 MoE layers, the MTP block the
 *  draft forward runs at one token per sequence). */
const GRAPH: BlockNode[] = [
  {
    id: "__block__dense", op: "block_stack", children: [
      { id: "dense/norm", uid: 11, op: "allreduce_fused_rmsnorm", style: "fused",
        tensor_out: "[64,4,7168]", children: [{ id: "dense/norm/rmsnorm", uid: 1, op: "rmsnorm" }] },
    ],
  },
  {
    id: "__block__moe", op: "block_stack", children: [
      { id: "moe/norm", uid: 12, op: "allreduce_fused_rmsnorm", style: "fused",
        tensor_out: "[64,4,7168]", children: [{ id: "moe/norm/rmsnorm", uid: 2, op: "rmsnorm" }] },
    ],
  },
  {
    id: "__block__mtp", op: "block_stack", children: [
      { id: "mtp/norm", uid: 13, op: "allreduce_fused_rmsnorm", style: "fused",
        tensor_out: "[64,1,7168]", children: [{ id: "mtp/norm/rmsnorm", uid: 3, op: "rmsnorm" }] },
    ],
  },
];

describe("the subgraph a fused row opens", () => {
  // The defect this pins: resolving by the fused op's NAME returns whichever
  // block the walk drew first, so every one of these rows opened the dense
  // block's launch — the MTP row included, which is not even the same width.
  // The MTP row comes first: it is the one whose launch is drawn last AND at
  // its own width, so it fails under either half of the defect.
  test.each([[13, "[64,1,7168]"], [11, "[64,4,7168]"], [12, "[64,4,7168]"]])(
    "row uid %i opens its own launch", (uid, shape) => {
      const node = findFusedNode(GRAPH, uid as number);
      expect(node?.tensor_out).toBe(shape);
    });

  test("a uid no launch carries resolves to nothing", () => {
    expect(findFusedNode(GRAPH, 99)).toBeNull();
    // A pre-fusion child is not a launch of its own, whatever its uid.
    expect(findFusedNode(GRAPH, 1)).toBeNull();
  });
});

describe("the step a per-op table was timed on", () => {
  test("the draft table asks for the draft forward", () => {
    const qs = computeGraphQuery(TARGET, { phase: "decode", forward: "draft" });
    expect(qs.get("forward")).toBe("draft");
    // The step's own facts still travel: the draft forward runs over the same
    // cache, batch and mesh — only its query width is its own, and that one
    // the endpoint owns (`SpeculativeDraft.tokens_per_forward`).
    expect(qs.get("batch_size")).toBe("64");
    expect(qs.get("avg_input_tokens")).toBe("4096");
  });

  test("the phase's own table asks for nothing else", () => {
    for (const step of [{ phase: "decode" } as const,
                        { phase: "decode", forward: "step" } as const]) {
      expect(computeGraphQuery(TARGET, step).get("forward")).toBeNull();
    }
  });

  test("naming the forward changes the request", () => {
    expect(computeGraphQuery(TARGET, { phase: "decode", forward: "draft" }).toString())
      .not.toBe(computeGraphQuery(TARGET, { phase: "decode" }).toString());
  });
});

describe("the step a bench export plans", () => {
  test("the planner refuses a forward it cannot key jobs at", () => {
    // Not widened to the verify forward: a draft forward's jobs would be
    // measured at K + 1 tokens where the step runs one.
    expect(() => benchJobsBody(TARGET, { phase: "decode", forward: "draft" }))
      .toThrow(/draft forward/);
  });

  test("the step's own forward plans as before", () => {
    for (const step of [{ phase: "decode" } as const,
                        { phase: "decode", forward: "step" } as const]) {
      expect(benchJobsBody(TARGET, step).phase).toBe("decode");
    }
  });
});

describe("when a fused row's subgraph cannot be looked up", () => {
  // Each of these would otherwise open SOME launch's subgraph under this
  // row's name, which is the defect the uid lookup exists to kill.
  test.each([
    ["a pipelined deployment", { ...TARGET, par: { ...TARGET.par, pp: 2 } }, 13,
     /pipeline stages/],
    ["no node id", TARGET, undefined, /no node id/],
    ["no model", { ...TARGET, modelId: " " }, 13, /Missing model/],
  ])("%s is refused", (_what, target, uid, expected) => {
    expect(fusedSubgraphRefusal(target as GraphTarget, uid as number | undefined,
                                "allreduce_fused_rmsnorm"))
      .toMatch(expected as RegExp);
  });

  test("a single-stage deployment with a node id is looked up", () => {
    expect(fusedSubgraphRefusal(TARGET, 13, "allreduce_fused_rmsnorm"))
      .toBeNull();
  });
});
