-- What a record offers: a model, or a module of its own.
--
-- A user's record (`spec_generations`) holds a spec and the component yamls
-- written with it. When the agent is asked for a *module*, what it writes is
-- still a record: a component yaml plus a small host model that calls it at
-- one slot. Which of the two a record is cannot be read off the spec — a host
-- looks like any other model — so the record says it, in one nullable column
-- declared by the write that creates it. Nothing infers it from a name, a
-- slot, or a second table.
--
-- The column describes the record's BUNDLE (`spec_yaml` +
-- `new_component_yamls`), so every write of the bundle carries it and every
-- write that leaves the bundle alone leaves it standing:
--
--   * `record_generation` takes it as a parameter; its UPDATE keeps the
--     standing value when the write names none.
--   * `record_pending_generation` takes it too — a module is a likely spec to
--     meet an engine gap, and a record born `blocked_by_engine` is where
--     `/recheck` and a repair start. Without it, a module blocked on its
--     first turn would be born NULL and the next turn would write it as a
--     plain model.
--   * `transition_pending_generation` MOVES a bundle onto a standing mutable
--     row; it moves this with it, or the content and the fact describing it
--     part company. It moves it by the same rule, not a second one: a
--     pending bundle that declares a component installs it, and one that
--     declares none leaves the target's standing — "names none" means the
--     same thing on every path, or the two paths answer the same question
--     ("a bundle offering nothing, written over a record offering a
--     module") in opposite directions.
--   * A write that does not touch the bundle (a status, a revision, a pr_url)
--     names it nowhere, and it stands.
--
-- `update_spec`'s PATCH (Agent Fix) is the one bundle writer that does not
-- carry it: it writes the bundle alone, so the column stands by the rule
-- above. What makes that sound is that the bundle it writes has already been
-- asked whether it still serves the standing component — the fix harvests,
-- and `DescribeTarget.offered_by` refuses a bundle that dropped it before
-- either write (`spec_worker/fixer._harvest_fixed_bundle`, the same question
-- the hand-save door asks). Until that gate existed, fix and refine were
-- refused outright for a record that offers a component, and that refusal
-- was what held this rule up.
--
-- `spec_generation_versions` deliberately does NOT get the column: a restore
-- hands back content only and the field stands by the rule above, so nothing
-- would read it.
--
-- Adding a parameter is not a replacement: `CREATE OR REPLACE` with a longer
-- argument list makes a second overload, and PostgREST chooses an RPC by the
-- named arguments in the body — with both present it refuses to choose. So
-- the two RPCs are dropped and recreated, then re-granted to `service_role`.

ALTER TABLE public.spec_generations ADD COLUMN offers_component text;

DROP FUNCTION public.record_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_run_started_at timestamp with time zone);
DROP FUNCTION public.record_pending_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_engine_gaps jsonb, p_engine_version text, p_run_started_at timestamp with time zone);

CREATE FUNCTION public.record_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_run_started_at timestamp with time zone, p_offers_component text DEFAULT NULL) RETURNS jsonb
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
DECLARE
  v_id uuid;
BEGIN
  IF p_user_id IS NULL OR p_model_id IS NULL OR p_run_started_at IS NULL THEN
    RAISE EXCEPTION 'record_generation needs a user, a model and a run start'
      USING ERRCODE = '22023';
  END IF;
  PERFORM pg_advisory_xact_lock(
    hashtextextended(p_user_id::text || '|' || p_model_id, 0));

  SELECT sg.id INTO v_id FROM public.spec_generations sg
   WHERE sg.user_id = p_user_id AND sg.model_id = p_model_id
     AND sg.status = ANY (ARRAY['generated', 'rejected', 'closed'])
   ORDER BY sg.created_at DESC
   LIMIT 1
   FOR UPDATE;

  IF v_id IS NOT NULL THEN
    UPDATE public.spec_generations SET
      spec_yaml = p_spec_yaml,
      snapshot_json = COALESCE(p_snapshot_json, '{}'::jsonb),
      new_component_yamls = COALESCE(p_new_component_yamls, '[]'::jsonb),
      agent_cli = p_agent_cli,
      agent_model = p_agent_model,
      status = 'generated',
      pr_url = NULL,
      created_at = now(),
      run_started_at = p_run_started_at,
      offers_component = COALESCE(p_offers_component,
                                  spec_generations.offers_component),
      pending_detail = NULL,
      blocked_engine_version = NULL
    WHERE spec_generations.id = v_id;
  ELSE
    INSERT INTO public.spec_generations (
      user_id, model_id, spec_yaml, snapshot_json, new_component_yamls,
      agent_cli, agent_model, status, run_started_at, offers_component)
    VALUES (
      p_user_id, p_model_id, p_spec_yaml,
      COALESCE(p_snapshot_json, '{}'::jsonb),
      COALESCE(p_new_component_yamls, '[]'::jsonb),
      p_agent_cli, p_agent_model, 'generated', p_run_started_at,
      p_offers_component)
    RETURNING spec_generations.id INTO v_id;
  END IF;

  DELETE FROM public.spec_generations sg
   WHERE sg.user_id = p_user_id AND sg.model_id = p_model_id
     AND sg.status = ANY (ARRAY['blocked_by_engine', 'needs_repair'])
     AND COALESCE(sg.run_started_at, sg.created_at) < p_run_started_at;

  RETURN jsonb_build_object('outcome', 'recorded', 'id', v_id);
END;
$$;

CREATE FUNCTION public.record_pending_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_engine_gaps jsonb, p_engine_version text, p_run_started_at timestamp with time zone, p_offers_component text DEFAULT NULL) RETURNS jsonb
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
DECLARE
  v_id uuid;
BEGIN
  IF p_user_id IS NULL OR p_model_id IS NULL OR p_run_started_at IS NULL THEN
    RAISE EXCEPTION 'record_pending_generation needs a user, a model and a run start'
      USING ERRCODE = '22023';
  END IF;
  PERFORM pg_advisory_xact_lock(
    hashtextextended(p_user_id::text || '|' || p_model_id, 0));

  IF EXISTS (
    SELECT 1 FROM public.spec_generations sg
     WHERE sg.user_id = p_user_id AND sg.model_id = p_model_id
       AND COALESCE(sg.run_started_at, sg.created_at) >= p_run_started_at
  ) THEN
    RETURN jsonb_build_object('outcome', 'stale');
  END IF;

  INSERT INTO public.spec_generations AS sg (
    user_id, model_id, spec_yaml, snapshot_json, new_component_yamls,
    agent_cli, agent_model, status, pending_detail, blocked_engine_version,
    run_started_at, offers_component)
  VALUES (
    p_user_id, p_model_id, p_spec_yaml,
    COALESCE(p_snapshot_json, '{}'::jsonb),
    COALESCE(p_new_component_yamls, '[]'::jsonb),
    p_agent_cli, p_agent_model, 'blocked_by_engine', p_engine_gaps,
    p_engine_version, p_run_started_at, p_offers_component)
  ON CONFLICT (user_id, model_id)
    WHERE (status = ANY (ARRAY['blocked_by_engine', 'needs_repair']))
  DO UPDATE SET
    spec_yaml = EXCLUDED.spec_yaml,
    snapshot_json = EXCLUDED.snapshot_json,
    new_component_yamls = EXCLUDED.new_component_yamls,
    agent_cli = EXCLUDED.agent_cli,
    agent_model = EXCLUDED.agent_model,
    status = 'blocked_by_engine',
    pending_detail = EXCLUDED.pending_detail,
    blocked_engine_version = EXCLUDED.blocked_engine_version,
    run_started_at = EXCLUDED.run_started_at,
    offers_component = COALESCE(EXCLUDED.offers_component, sg.offers_component),
    created_at = now()
  WHERE sg.status = ANY (ARRAY['blocked_by_engine', 'needs_repair'])
    AND COALESCE(sg.run_started_at, sg.created_at) < EXCLUDED.run_started_at
  RETURNING sg.id INTO v_id;

  IF v_id IS NULL THEN
    RETURN jsonb_build_object('outcome', 'stale');
  END IF;
  RETURN jsonb_build_object('outcome', 'recorded', 'id', v_id);
END;
$$;

CREATE OR REPLACE FUNCTION public.transition_pending_generation(p_id uuid, p_expected_revision bigint, p_to text, p_engine_gaps jsonb DEFAULT NULL::jsonb, p_repairable_errors jsonb DEFAULT NULL::jsonb, p_engine_version text DEFAULT NULL::text, p_spec_yaml text DEFAULT NULL::text, p_new_component_yamls jsonb DEFAULT NULL::jsonb, p_agent_cli text DEFAULT NULL::text, p_agent_model text DEFAULT NULL::text, p_run_started_at timestamp with time zone DEFAULT NULL::timestamp with time zone) RETURNS jsonb
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
DECLARE
  v_user uuid;
  v_model text;
  v_row public.spec_generations%ROWTYPE;
  v_at timestamp with time zone;
  v_mutable uuid;
BEGIN
  IF p_to IS NULL OR NOT (p_to = ANY (ARRAY[
      'promote', 'blocked_by_engine', 'needs_repair'])) THEN
    RAISE EXCEPTION 'unknown pending transition %', p_to USING ERRCODE = '22023';
  END IF;

  SELECT sg.user_id, sg.model_id INTO v_user, v_model
    FROM public.spec_generations sg WHERE sg.id = p_id;
  IF NOT FOUND THEN
    RETURN jsonb_build_object('outcome', 'conflict');
  END IF;
  PERFORM pg_advisory_xact_lock(
    hashtextextended(v_user::text || '|' || v_model, 0));

  SELECT * INTO v_row FROM public.spec_generations sg
   WHERE sg.id = p_id FOR UPDATE;
  IF NOT FOUND
     OR v_row.revision <> p_expected_revision
     OR NOT (v_row.status = ANY (ARRAY['blocked_by_engine', 'needs_repair'])) THEN
    RETURN jsonb_build_object('outcome', 'conflict');
  END IF;

  IF p_to <> 'promote' THEN
    UPDATE public.spec_generations SET
      status = p_to,
      pending_detail = CASE
        WHEN p_to = 'blocked_by_engine' THEN p_engine_gaps
        WHEN p_to = 'needs_repair' THEN p_repairable_errors
      END,
      blocked_engine_version = CASE WHEN p_to = 'blocked_by_engine' THEN p_engine_version END
    WHERE spec_generations.id = p_id;
    RETURN jsonb_build_object('outcome', 'recorded', 'id', p_id, 'status', p_to);
  END IF;

  v_at := COALESCE(p_run_started_at, v_row.run_started_at, v_row.created_at);
  IF EXISTS (
    SELECT 1 FROM public.spec_generations sg
     WHERE sg.user_id = v_user AND sg.model_id = v_model
       AND sg.status = ANY (ARRAY['generated', 'contributed', 'merged', 'closed'])
       AND COALESCE(sg.run_started_at, sg.created_at) > v_at
  ) THEN
    DELETE FROM public.spec_generations WHERE spec_generations.id = p_id;
    RETURN jsonb_build_object('outcome', 'superseded');
  END IF;

  SELECT sg.id INTO v_mutable FROM public.spec_generations sg
   WHERE sg.user_id = v_user AND sg.model_id = v_model
     AND sg.status = ANY (ARRAY['generated', 'rejected', 'closed'])
   ORDER BY sg.created_at DESC
   LIMIT 1
   FOR UPDATE;

  IF v_mutable IS NULL THEN
    PERFORM set_config('huggingarch.promoting_pending', p_id::text, true);
    UPDATE public.spec_generations SET
      spec_yaml = COALESCE(p_spec_yaml, v_row.spec_yaml),
      new_component_yamls = COALESCE(p_new_component_yamls, v_row.new_component_yamls),
      agent_cli = COALESCE(p_agent_cli, v_row.agent_cli),
      agent_model = COALESCE(p_agent_model, v_row.agent_model),
      status = 'generated',
      pr_url = NULL,
      created_at = now(),
      run_started_at = v_at,
      pending_detail = NULL,
      blocked_engine_version = NULL
    WHERE spec_generations.id = p_id;
    PERFORM set_config('huggingarch.promoting_pending', '', true);
    RETURN jsonb_build_object('outcome', 'recorded', 'id', p_id);
  END IF;

  UPDATE public.spec_generations SET
    spec_yaml = COALESCE(p_spec_yaml, v_row.spec_yaml),
    snapshot_json = v_row.snapshot_json,
    new_component_yamls = COALESCE(p_new_component_yamls, v_row.new_component_yamls),
    offers_component = COALESCE(v_row.offers_component,
                                spec_generations.offers_component),
    agent_cli = COALESCE(p_agent_cli, v_row.agent_cli),
    agent_model = COALESCE(p_agent_model, v_row.agent_model),
    status = 'generated',
    pr_url = NULL,
    created_at = now(),
    run_started_at = v_at,
    pending_detail = NULL,
    blocked_engine_version = NULL
  WHERE spec_generations.id = v_mutable;
  DELETE FROM public.spec_generations WHERE spec_generations.id = p_id;
  RETURN jsonb_build_object('outcome', 'recorded', 'id', v_mutable);
END;
$$;

REVOKE ALL ON FUNCTION public.record_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_run_started_at timestamp with time zone, p_offers_component text) FROM PUBLIC;
GRANT ALL ON FUNCTION public.record_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_run_started_at timestamp with time zone, p_offers_component text) TO service_role;
REVOKE ALL ON FUNCTION public.record_pending_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_engine_gaps jsonb, p_engine_version text, p_run_started_at timestamp with time zone, p_offers_component text) FROM PUBLIC;
GRANT ALL ON FUNCTION public.record_pending_generation(p_user_id uuid, p_model_id text, p_spec_yaml text, p_snapshot_json jsonb, p_new_component_yamls jsonb, p_agent_cli text, p_agent_model text, p_engine_gaps jsonb, p_engine_version text, p_run_started_at timestamp with time zone, p_offers_component text) TO service_role;
