// The Gallery's default selection: one checkpoint per architecture, out of
// the vendors the filter holds. What is pinned here is the part a reader
// would notice if it broke — that three names over one curve are checked
// once, that the one checked is the newest and is the SAME one on the next
// load, and that a model whose spec did not resolve is never folded into
// somebody else's group.
import { describe, expect, test } from "vitest";

import { defaultPicked, oneEach, vendorsOf, type PickModel } from "./galleryPick";

const m = (
  model_id: string, arch_identity: string | null,
  release_date: string | null = null, total_params = 1e11,
): PickModel => ({
  model_id, arch_identity, release_date, total_params,
  family: model_id.split("/", 1)[0],
});

describe("oneEach", () => {
  test("three names over one architecture are checked once, the newest of them", () => {
    const got = oneEach([
      m("deepseek-ai/DeepSeek-V3", "a", "2024-12-26"),
      m("deepseek-ai/DeepSeek-R1", "a", "2025-01-20"),
      m("deepseek-ai/DeepSeek-V3.1", "a", "2025-08-21"),
      m("deepseek-ai/DeepSeek-V3.2", "b", "2025-09-29"),
    ]);
    expect(got.map((x) => x.model_id)).toEqual([
      "deepseek-ai/DeepSeek-V3.1", "deepseek-ai/DeepSeek-V3.2"]);
  });

  test("a group stands where its first member stood, so the page's order holds", () => {
    const got = oneEach([
      m("big/one", "a", "2025-01-01", 1e12),
      m("small/two", "b", "2025-01-01", 1e10),
      m("big/three", "a", "2025-06-01", 1e12),
    ]);
    expect(got.map((x) => x.model_id)).toEqual(["big/three", "small/two"]);
  });

  test("undated checkpoints of one architecture resolve by size, then by id", () => {
    expect(oneEach([m("v/a", "a", null, 1e11), m("v/b", "a", null, 2e11)])
      .map((x) => x.model_id)).toEqual(["v/b"]);
    expect(oneEach([m("v/b", "a", null, 1e11), m("v/a", "a", null, 1e11)])
      .map((x) => x.model_id)).toEqual(["v/a"]);
    // The order of the input does not decide it: the same set checks the
    // same model whichever way it arrives.
    expect(oneEach([m("v/a", "a", null, 1e11), m("v/b", "a", null, 1e11)])
      .map((x) => x.model_id)).toEqual(["v/a"]);
  });

  test("a model with no digest stands alone", () => {
    // An unresolved spec has no architecture digest. Folding those together
    // would check one model and silently drop the rest.
    const got = oneEach([m("v/a", null), m("v/b", null), m("v/c", undefined as never)]);
    expect(got.map((x) => x.model_id)).toEqual(["v/a", "v/b", "v/c"]);
  });
});

describe("defaultPicked", () => {
  test("the cap counts models after the fold, not checkpoints before it", () => {
    const got = defaultPicked([
      m("v/a", "a"), m("v/a2", "a"), m("v/b", "b"), m("v/c", "c")], 2);
    expect(got.map((x) => x.arch_identity)).toEqual(["a", "b"]);
  });
});

describe("vendorsOf", () => {
  test("every owner the corpus offers, sorted, each once", () => {
    expect(vendorsOf([m("zai-org/GLM-5", "a"), m("deepseek-ai/DeepSeek-V3", "b"),
      m("deepseek-ai/DeepSeek-R1", "b")]))
      .toEqual(["deepseek-ai", "zai-org"]);
  });
});
