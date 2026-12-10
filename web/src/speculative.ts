/** Speculative decoding as every page states it. Its own module, so the
 *  Gallery (the landing page) reads it without the Compare code. */

import axes from "./gallery/axes.json";

/** Speculative decoding has one form: an EAGLE-style draft proposes K tokens
 *  and the target verifies them in one forward over K + 1 positions, keeping
 *  1 + α·K tokens per step. A step is counted one of two ways: the target's
 *  verify alone (every model), or with the draft's K one-token forwards
 *  through the model's own MTP stack (a model that has one). The K and α the
 *  Gallery and the Scaling panel offer are `backend.inference.sweep_grid`'s,
 *  carried here by the generated axes; the Inference page takes any K and α. */
export const SPEC_DRAFT_TOKENS: readonly number[] = axes.draft_tokens;
export const SPEC_ACCEPTANCE_RATES: readonly number[] = axes.acceptance_rates;
export const SPEC_ACCEPTANCE_DEFAULT: number = axes.acceptance_default;

/** The two ways a speculative step is counted, as the pages label them. */
export const SPEC_COUNT_LABELS = {
  target: "Target only",
  draft: "Draft + target",
} as const;

/** The speculative fields of a request: K drafts at acceptance α, the draft's
 *  forwards counted when `countDraft`, or nothing — plain decode — at K = 0. */
export function specRequestFields(k: number, alpha: number, countDraft: boolean): SpecRequestFields {
  if (k <= 0) return {};
  return {
    speculative_draft_tokens: k,
    acceptance_rate: alpha,
    ...(countDraft ? { speculative_draft: "recursive" as const } : {}),
  };
}

/** A request's speculative fields (`/inference/estimate`). */
export type SpecRequestFields = {
  speculative_draft_tokens?: number;
  acceptance_rate?: number;
  /** Counts the draft's forwards (draft + target); absent, the step is the
   *  target's verify alone. */
  speculative_draft?: "recursive";
};
