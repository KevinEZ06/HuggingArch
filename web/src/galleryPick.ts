/** Which models the Gallery checks when the reader has checked nothing.
 *
 *  Two rules, and the page states neither of them itself:
 *
 *  - the vendors it opens on are the backend's declaration
 *    (`sweep_grid.GALLERY_LANDING_VENDORS`, carried by the generated axes),
 *    read as the vendor filter's default value — so widening the filter is
 *    all it takes to compare anybody else;
 *  - one checkpoint per ARCHITECTURE, which is the backend's digest too
 *    (`arch_dims_fingerprint`, served as a model's `arch_identity`): one
 *    architecture at one set of sizes walks alike, so `DeepSeek-R1`, `V3`
 *    and `V3.1` would be three names over one curve. The newest of them is
 *    the one checked; the others stay one click away in the list.
 */

/** What the rules read off a model (`/gallery/models`). */
export type PickModel = {
  model_id: string;
  /** Owner slug, which is what a vendor is (`gallery_overview._family_of`). */
  family?: string;
  /** One architecture at one set of sizes, as one digest; absent for a
   *  model whose spec did not resolve — it stands alone then. */
  arch_identity?: string | null;
  total_params?: number | null;
  release_date?: string | null;
};

/** Every vendor the corpus offers, in the order a picker should list them. */
export function vendorsOf(models: readonly PickModel[]): string[] {
  return [...new Set(models.map((m) => m.family || "other"))].sort();
}

/** The newest of several checkpoints of one architecture: by release date,
 *  then by size, then by id — a total order, so the page does not check a
 *  different one of them on the next load. */
function newest<M extends PickModel>(a: M, b: M): M {
  const date = (m: M) => m.release_date || "";
  const size = (m: M) => m.total_params || 0;
  if (date(a) !== date(b)) return date(a) > date(b) ? a : b;
  if (size(a) !== size(b)) return size(a) > size(b) ? a : b;
  return a.model_id <= b.model_id ? a : b;
}

/** Group by a digest, keeping the order the models came in: a group
 *  stands where its first member stood. The page has two folds of this
 *  shape — the KV leaderboard folds the caches that store alike, the
 *  default selection folds the architectures that walk alike — and they
 *  differ only in the digest they ask for, so neither writes the walk.
 *  A model the digest has nothing for is its own group: an unresolved
 *  spec is not evidence that two models are the same. */
export function foldBy<M extends PickModel>(
  models: readonly M[], digest: (m: M) => string | null | undefined,
): M[][] {
  const groups = new Map<string, M[]>();
  const order: string[] = [];
  for (const m of models) {
    const key = digest(m) || `\u0000${m.model_id}`;
    if (!groups.has(key)) {
      groups.set(key, []);
      order.push(key);
    }
    (groups.get(key) as M[]).push(m);
  }
  return order.map((k) => groups.get(k) as M[]);
}

/** One model per architecture, the newest of each group. */
export function oneEach<M extends PickModel>(models: readonly M[]): M[] {
  return foldBy(models, (m) => m.arch_identity).map((group) => group.reduce(newest));
}

/** The default selection: one model per architecture out of what the
 *  filters left, capped at `max` MODELS — the chart's colours are dealt
 *  per model, and a held card multiplies the lines without taking
 *  another colour (`seriesForm` tells the cards apart). */
export function defaultPicked<M extends PickModel>(models: readonly M[], max: number): M[] {
  return oneEach(models).slice(0, max);
}
