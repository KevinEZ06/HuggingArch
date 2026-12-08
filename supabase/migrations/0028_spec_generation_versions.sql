-- Every content a user's spec record has held, so a model can be compared
-- with and restored to an earlier version.
--
-- A record (`spec_generations`) is overwritten in place by every agent turn,
-- hand edit and fix; without this table the content it replaced is gone.
-- The version is kept by a trigger on the record itself, so every writer
-- (`record_generation`, the fix PATCH, a promotion, a hand save) keeps one
-- without having to remember to: a writer cannot change a record's content
-- without the version being written.
--
-- What wrote a version (an agent turn's request, a hand edit, a restore) is
-- a fact about that one write. Writers hand it in as the snapshot's `change`
-- key — `record_generation` keeps its signature — and a BEFORE trigger moves
-- it out of the snapshot into `spec_generations.change`: a write that names
-- none has none instead of inheriting the last one's, and it never reaches
-- what the snapshot is published as (a PR's snapshot file).
--
-- A version is the content of a SERVABLE row: a pending row
-- (`blocked_by_engine` / `needs_repair`) is not the model yet, and becomes a
-- version when it is promoted. Updates that leave the content alone (status,
-- PR url, revision) add none. The newest 30 per (user, model) are kept.

ALTER TABLE public.spec_generations ADD COLUMN change jsonb;

CREATE FUNCTION public.spec_generations_take_change() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  NEW.change := NEW.snapshot_json -> 'change';
  NEW.snapshot_json := NEW.snapshot_json - 'change';
  RETURN NEW;
END;
$$;

CREATE TRIGGER spec_generations_take_change
    BEFORE INSERT OR UPDATE ON public.spec_generations
    FOR EACH ROW EXECUTE FUNCTION public.spec_generations_take_change();

CREATE TABLE public.spec_generation_versions (
    id bigserial PRIMARY KEY,
    generation_id uuid NOT NULL
        REFERENCES public.spec_generations(id) ON DELETE CASCADE,
    user_id uuid NOT NULL,
    model_id text NOT NULL,
    spec_yaml text NOT NULL,
    snapshot_json jsonb DEFAULT '{}'::jsonb NOT NULL,
    new_component_yamls jsonb DEFAULT '[]'::jsonb NOT NULL,
    change jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);

CREATE INDEX spec_generation_versions_owner_model
    ON public.spec_generation_versions (user_id, model_id, id DESC);

ALTER TABLE public.spec_generation_versions ENABLE ROW LEVEL SECURITY;

CREATE POLICY "spec_generation_versions owner read"
    ON public.spec_generation_versions FOR SELECT USING ((auth.uid() = user_id));

GRANT ALL ON TABLE public.spec_generation_versions TO service_role;
GRANT ALL ON SEQUENCE public.spec_generation_versions_id_seq TO service_role;

CREATE FUNCTION public.spec_generations_keep_version() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  IF NEW.user_id IS NULL
     OR NEW.status = ANY (ARRAY['blocked_by_engine', 'needs_repair']) THEN
    RETURN NEW;
  END IF;
  IF TG_OP = 'UPDATE'
     AND NOT (OLD.status = ANY (ARRAY['blocked_by_engine', 'needs_repair']))
     AND NEW.spec_yaml IS NOT DISTINCT FROM OLD.spec_yaml
     AND NEW.snapshot_json IS NOT DISTINCT FROM OLD.snapshot_json
     AND NEW.new_component_yamls IS NOT DISTINCT FROM OLD.new_component_yamls THEN
    RETURN NEW;
  END IF;
  INSERT INTO public.spec_generation_versions (
    generation_id, user_id, model_id, spec_yaml, snapshot_json,
    new_component_yamls, change)
  VALUES (NEW.id, NEW.user_id, NEW.model_id, NEW.spec_yaml, NEW.snapshot_json,
          NEW.new_component_yamls, NEW.change);
  DELETE FROM public.spec_generation_versions v
   WHERE v.user_id = NEW.user_id AND v.model_id = NEW.model_id
     AND v.id NOT IN (
       SELECT k.id FROM public.spec_generation_versions k
        WHERE k.user_id = NEW.user_id AND k.model_id = NEW.model_id
        ORDER BY k.id DESC LIMIT 30);
  RETURN NEW;
END;
$$;

CREATE TRIGGER spec_generations_keep_version
    AFTER INSERT OR UPDATE ON public.spec_generations
    FOR EACH ROW EXECUTE FUNCTION public.spec_generations_keep_version();

-- The records that exist today start their history at their current content.
INSERT INTO public.spec_generation_versions (
    generation_id, user_id, model_id, spec_yaml, snapshot_json,
    new_component_yamls, created_at)
SELECT id, user_id, model_id, spec_yaml, snapshot_json, new_component_yamls,
       created_at
  FROM public.spec_generations
 WHERE user_id IS NOT NULL
   AND NOT (status = ANY (ARRAY['blocked_by_engine', 'needs_repair']))
 ORDER BY created_at;
