-- The two reasons prep refuses to start an agent are run error kinds too.
--
-- `spec_generation_logs.error_kind` is the run vocabulary
-- (`backend/spec_worker/outcome.py::RunErrorKind`) and its CHECK lists
-- exactly that enum. Prep raises `ForwardSourceUnavailable` when it cannot
-- obtain a model's real modeling source — no agent may write or judge a spec
-- from forward excerpts alone — and that terminal `done` has always carried
-- `forward_source_unreachable` / `forward_source_missing`, words the enum did
-- not name. So every run that ended this way had its finishing write rejected
-- by this CHECK and stayed `running` for ever in the account page and the
-- admin run table, for as long as the two words lived only at the raise site.
--
-- The fix is the enum owning both words; this restates the CHECK over it.
-- Nothing is backfilled: the rejected writes stored no row to correct, and
-- the runs they belonged to are long over.

ALTER TABLE public.spec_generation_logs
  DROP CONSTRAINT IF EXISTS spec_generation_logs_error_kind_check;

ALTER TABLE public.spec_generation_logs
  ADD CONSTRAINT spec_generation_logs_error_kind_check CHECK (
    ((error_kind IS NULL) OR (error_kind = ANY (ARRAY[
      'spec_invalid'::text,
      'spec_bundle_incomplete'::text,
      'spec_needs_declaration'::text,
      'bundle_invalid'::text,
      'blocked_by_engine'::text,
      'analysis_refusal_unattributed'::text,
      'agent_unavailable'::text,
      'timed_out'::text,
      'killed'::text,
      'context_exhausted'::text,
      'forward_source_unreachable'::text,
      'forward_source_missing'::text
    ])))
  );
