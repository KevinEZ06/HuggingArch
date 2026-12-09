# A module of your own, written by the agent

## What this is for

Today, in the Playground's module comparison, "my modules" can only be a
library component with numbers you chose: a saved row is a component name
plus a set of dims (`backend/service/module_variants.py`,
`backend/service/routes/modules.py`). There is no way to get a module whose
*graph* is yours — a different attention, a gate the library does not have.
The describe agent can already write such a graph, but only buried inside a
whole model, where nothing can compare it or swap it.

The goal: you describe a module in words, the agent writes it, and from then
on it behaves like any other module — a comparison column, and (last step) a
component you can swap into a slot of another model.

## The shape

One sentence: **a module of your own IS one of your records, and the record
says so.**

- The graph is a component yaml in that record's `new_component_yamls`
  (`backend/spec_worker/records.py`). That field already exists, is already
  versioned with the record, already locked per (owner, model), and already
  materialized into an overlay's `components/drafts/`
  (`backend/spec_worker/overlay.py:635`). No new store.
- What the agent writes is still **a model**: a spec that names a `base:`
  model and points one slot at the new component. That model is the
  component's **host** — the word `module_bench` already uses for the model a
  component is evaluated inside (`module_bench._call_site`,
  `component_calls`). The host is what gives the component bound dims, a
  role, a call site, and a verdict from the same validate a described model
  gets (`checkpoint: absent`). "Host" here is always **a model** — the
  service layer uses the word for two other things
  (`spec_generation_locks.host_id` is a machine, `records._hosted()` is the
  Supabase backend) and this is neither. Record keying and the run lock do not change:
  still `(owner, custom:<name>)`.
- **The record declares what it offers.** One nullable field,
  `offers_component`: the name of the component this record declares as a
  module of its own; null means a whole model, exactly as today. It is
  declared once, by the turn that writes it, and every consumer reads it —
  nobody infers it from a name, a slot, or another table.

### Why there is no new row and no pointer

The first version of this plan gave `user_module_variants` a
`source_model_id` pointing at the record. That was wrong twice over: the
component name then lived both in the row and in the record, and the pointer
needed a revision plus rules for edit / restore / delete of its target. A
record is already named, already versioned, already owned. So:

- `user_module_variants` is **unchanged**. It keeps meaning exactly what it
  means today: dims over a *library* component.
- "My modules" becomes: my variants (dims over a library component) **and**
  my records that offer a component. Two kinds of row in one list, each read
  from its own owner, neither derived from the other.
- **Out of scope:** saving dims over your *own* module. Your module's dims
  are its host's; to change them you ask the agent or edit the files. A
  variant row over an own component would reintroduce the pointer.

### Who owns `offers_component`

- It is **declared by the writer, as a parameter**, not carried in the
  snapshot's bag: `record_generation` gains `p_offers_component text DEFAULT
  NULL`, and `records.record(..., offers_component=None)` locally. A record's
  other record-level facts (`status`, `revision`) are not smuggled through
  `snapshot_json` either; only `change`, which is per-write, is.
- **It is sticky, and that is a NEW rule, not 0028's.** 0028's trigger is an
  unconditional projection — a write naming no `change` has none, by design
  (`supabase/migrations/0028_spec_generation_versions.sql:27`). This field is
  the opposite: a write that names none LEAVES it standing, so a status
  change, a promotion, a hand save or a restore cannot quietly turn a module
  back into a plain model. Reusing 0028's shape here would do exactly that.
- **The rule hangs on the bundle, not on whether a writer remembered.** The
  field says what a record's bundle (`spec_yaml` + `new_component_yamls` —
  the same content a version keeps) offers, so:
  - **every write that writes the bundle declares or carries it**:
    `record_generation`'s INSERT and UPDATE (the parameter),
    `record_pending_generation`'s INSERT and its `ON CONFLICT DO UPDATE`
    (`supabase/init.sql:1017` — a module is the likeliest spec to hit an
    engine gap, and a `blocked_by_engine` record is where `/recheck` and
    `needs_repair` start), and `promote_pending`, which **moves** a bundle
    onto another row (`init.sql:1347`) and must move this with it, or the
    content and the fact it describes part company.
  - **every write that does not touch the bundle leaves it standing**:
    `set_status`, a revision, a `pr_url`.
  - `records._write_leaf` keeps the standing value when a write names none.
  - `update_spec` (Agent Fix's bundle PATCH,
    `backend/service/spec_generations.py:442`) is the one bundle writer that
    does **not** name it. When this was written, the only thing making that
    sound was that fix and refine were refused for a module record; that 409
    was load-bearing for the rule, not a product preference. It has since
    been lifted (see "After B4", item 4): what holds the rule up now is that
    the bundle this PATCH writes has been asked whether it still serves the
    standing component (`DescribeTarget.offered_by`, in
    `fixer._harvest_fixed_bundle`), so a fix that drops the module is
    refused before the write rather than after it.
  - The rule is written once as a table of (sequence of writes → expected
    value) in a shared test helper, and **both** backends are driven through
    it — the one obligation a rule implemented twice owes (§1.2). The table
    includes `record_pending` → `/recheck` → promote, in **both** of
    promote's branches (a standing mutable row and none). Those rows state
    the local backend's own answer rather than being skipped there: it has
    no pending slot and returns `none` (`records.py:351`, `:361`), and a row
    that is quietly skipped is the local half of the rule going unguarded. A stateless
    projection like `change` did not need this; a sticky rule does, because
    that is the kind that drifts.

### What its consumers owe

Every consumer of a record, and what it does once the field is declared:

| Consumer | A record that offers a component |
|---|---|
| `GET /api/spec/describe/mine` (`routes/describe.py:451`) | not listed — it is not one of your models |
| `GET /api/account/modules` | listed. The route answers `{"variants": [...]}` filtered by `?component=` today (`routes/modules.py:55`); `variants` keeps meaning exactly that — dims over a library component — and own-graph modules come back under a second key, each row carrying an explicit `kind` (`library_dims` / `own_graph`) so no consumer guesses by which fields are present. `?component=` names a library component, so it never selects an own-graph row |
| `GET /api/account/generations` (`routes/account.py:770`) | listed, as every record of yours is, carrying the field |
| contribute → PR + corpus admission | **refused at `launch_spec_pr` and `launch_admission`** (`routes/spec.py:695`, `:711`) — the one door every path passes. The host is a probe, not a library model, and an admission would run a synthetic host against main's tree (`spec_pr.py:133`) and leave a maintainer-facing report on a review row. Refusing at the create-PR route alone is not enough: a PASS starts the admission itself (`spec.py:594` `on_record_pass` → `launch_admission`), from a user review (`account.py:831`) **and** an admin review (`admin.py:417`), and `/admission` re-runs without a `pr_url` (`account.py:1408`). §1.5: the rule gets one door, it is not carried by each launcher. The precedent is written in that same function's docstring — when a PASS's meaning was carried by hand, the second carrier forgot it |
| `/recheck`, review | run as they do for any record: they judge the bundle the record holds, which includes the component. Only what a PASS *starts* is refused |
| a describe follow-up turn (`routes/describe.py:139`) | reads the field from the record (not the snapshot) and rebuilds the module target from it, so the next turn writes a module again |
| Agent Fix, refine | **run as they do for any record**, since "After B4" item 4. What the record offers is an argument to building their prompt (`prepare_fix(target=…)`, `prepare_refine_prompt(target=…)`, required by `assemble_task_prompt`), so the agent is told the component is the subject and its host a probe, and a harvest that stops serving the component is refused before any write. They were refused for the first three batches, while the prompt could not say so |
| analyze, the Inference pricing (99e162bd1) | unchanged. The host is a real model: analysing and pricing it is meaningful and stays available |

## Batches

Each batch is one commit, implementation + design review, squash-merged into
local `main` only when both reviewers sign. **Nothing is pushed to origin in
this campaign**: a push deploys production, and migrations 0028 and 0029 are
not applied there yet.

### B1 — the record says what it offers
- `supabase/migrations/0029_record_offers_component.sql`: `spec_generations`
  gets `offers_component text`; `record_generation` gains
  `p_offers_component text DEFAULT NULL` with the sticky rule above (its
  signature moves, so `test_writes_are_service_role_only`'s signature string
  moves with it). `spec_generation_versions` does **not** get the column:
  restore hands back content only (`describe.py:444`) and the field stays
  standing by the rule above, so nothing would read it (§1.4, first
  question). A reader is what would earn it.
  Adding a parameter does not replace the function: `CREATE OR REPLACE` with
  a longer argument list makes a second overload, and PostgREST chooses an
  RPC by the named arguments in the body — with both present it refuses
  ("could not choose the best candidate function"). So 0029 **drops** the
  eight-argument `record_generation` (`supabase/init.sql:956`) and creates
  the nine-argument one, re-granting it to `service_role`
  (`init.sql:2807`). `init.sql` itself is not touched: it is the dump as of
  before 0028 and the migrations layer onto it, which is how the supabase
  suite builds a database (`tests/supabase/test_generation_rpcs.py:119`).
- `backend/spec_worker/records.py`: `record()` takes `offers_component` and
  `_write_leaf` implements the same sticky rule. `versions()` does not carry
  it, for the reason the version table does not get the column.
- `backend/service/spec_generations.py`: `_RECORD_COLUMNS` reads it, `record`
  passes it, and `list_for_user`'s own inline select
  (`spec_generations.py:285`) stops being a second hand-written column list.
  Not by reading `_RECORD_COLUMNS`: that select omits `spec_yaml`,
  `snapshot_json` and `new_component_yamls` deliberately
  (`spec_generations.py:276`). The summary column set is **declared**, and
  the full read is that set plus those three bundle columns — so a column
  added for either is added once. It is what `/describe/mine`
  (`describe.py:455`) and the modules list are served from, so a column
  missing there is not an error — it is falsy, and every module quietly
  lists as a plain model.
- The sticky rule's shared expectations table + both backends driven through
  it (the obligation above).
- `backend/service/routes/describe.py`: `/describe/mine` lists only records
  offering no component; the follow-up turn reads the field from the record.
- `backend/service/routes/modules.py`: the "mine" list gains own-graph
  modules read from records, each row carrying `kind`.
- `backend/service/routes/spec.py`: `launch_spec_pr` and `launch_admission`
  refuse a record that offers a component (the one door, as the table
  above says — not the create-PR route).
  `backend/service/routes/account.py` only refuses refine/fix, with the 409
  above.

### B2 — the agent writes one
- `backend/spec_worker/_prompts/tasks.py`: a describe turn carries a **target
  descriptor** — what to write, where, and under what name — instead of one
  task body with an `if` in it. Two targets: a model (today's), and a module
  (a draft component plus a host spec that calls it at the named slot). The
  descriptor is the same fact as the record's `offers_component`; it is
  declared in one place and both the prompt and the record read it. It
  reaches `records.record` as its **own** `prep_result` key (`target`), not
  through `prep_result["snapshot_fields"]` (`describe.py:255`) — that is the
  snapshot bag this plan keeps it out of.
- **B2 owes restore the same thing.** `/describe/restore` puts an older
  bundle back through `update_spec`, and the version it restores does not
  carry this field (by the decision above), so restoring to a version from
  before the module existed would leave a record claiming to offer a
  component its bundle no longer holds — the same failure as a follow-up
  turn that forgot the target, through a different door.
- **B2 owes the follow-up turn.** The sticky rule means a turn that writes
  the bundle and declares nothing leaves the field standing, so a follow-up
  that forgot the module target would leave the record claiming to offer a
  component its host no longer calls — which is exactly why refine is
  refused. So the turn that rebuilds the target from the record and the turn
  that writes a module are the same batch, not two.
- `backend/service/routes/describe.py`: the turn takes the module's name and
  the slot it fills. Everything else — claim, overlay, failover, versions,
  attachments, stop — is the path that already exists.

### B3 — keep it only if it benches
- **Whose gate this is.** No route writes an agent turn's record: the
  worker's post-success hook does (`worker.py:1006`), on validate's verdict.
  So "may this bundle become a record" is judged in exactly two places
  today — that hook, and `_store_validated`'s validate for a hand save or a
  restore (`describe.py:312`) — and the bench gate goes in **both**. It must
  sit *before* the write, not after it: the records API has no delete
  (`records.py` offers record / update_spec / promote), so a gate that reads
  the record back afterwards has nothing to undo it with.
- **The plumbing lands here, not in B4, because this gate is its first
  consumer.** `module_bench` asks the library loader for its host today
  (`get_default_loader()` then `_match_model`), and a `custom:<name>` host
  exists only inside a user's overlay, where the default loader cannot see
  it. So B3 takes `overlay_dir` and routes through
  `arch.loader.serving_loader`. Keeping that in B4 would leave B3's
  implementer with a gate that cannot see its host, and the cheapest way out
  is a second path that loads a draft component by hand — the shape this
  whole plan exists to avoid.
- **Correction to this plan, made while implementing it** (and stated for
  the design reviewer): the six `get_default_loader()` sites this section
  originally listed are not one class, and only **one** of them takes the
  overlay. `module_bench`'s own loader is the entry every benched row flows
  through (`_match_model`, `component_calls`, `_call_site`,
  `inject_component` all receive it), and `loader.overlay_for(model_id)`
  then answers with the overlay for the caller's own model, so that one
  construction is the whole change. The other four — `snapshot_specs`,
  `_encoder_only_components`, `list_library_components`, `component_bindings` —
  answer about the **shared library** ("which components exist", "which
  shipped models bind this one") and each fills a **process-global cache**
  with no owner in the key (`_snapshot_specs_cache`, `_encoder_only_cache`,
  `_bindings_cache`): handing them one caller's overlay would answer every
  later caller with it. None of them is on the bench path, so the gate does
  not need them. `component_dims_from_model` (the fifth) seeds the editable
  dims table for the UI and has no consumer until B4, which is where it
  gets the parameter. Standing rule this leaves: **an overlay-derived
  answer may not enter a cache that is not keyed by its owner** — the same
  rule B4's "key the column by the record's revision" states one layer up.
- The gate runs `module_bench` on the record's component at its host and
  keeps the bundle only when that evaluates, under the same run lock, at a
  named revision. Each door hands it the overlay it already has: the worker
  hook its run's `target_root` (`worker.py:1112`, the blocked path's at `:608`), `_store_validated` the
  scratch it validates in (`_overlay.scratch_user_spec`,
  `describe.py:347`) — the implementer does not choose.
- This gate is also what closes the hand-edit hole: `_store_validated`
  carries `new_component_yamls` through unchanged and only `spec_yaml` is
  editable (`describe.py:309`), so a hand save could otherwise point the
  host's slot back at a library component and leave `offers_component`
  naming a draft **with no call site**. A bench needs a call site, so it
  refuses exactly that — which is what makes B4's "the component is in its
  host's `all_block_names()`" constructive rather than hopeful.

### B4 — it shows up as a comparison column
- With B3's plumbing in place this batch is the column itself: the account
  route passes the caller's overlay, and the answer is keyed as below.
- Two things to settle here, not in B1, because B1 has no reader for them:
  "my modules" answers a backend outage two ways today (502 for the
  variants, `[]` for the records, `spec_generations.py:306`), and an empty
  `own` means both "no modules of mine" and "this filter does not select
  them". A column drawn from `[]` would read as "you have none".
- `_own_graph_modules` (`routes/modules.py`) is this answer's producer. The
  comparison column needs the same answer, so it reads that rather than
  deriving "which modules are mine, and at which host" a second time.
- The host of an own module's column is **its own record's model, always** —
  there is no row pointing somewhere else, so the component is in the host's
  `all_block_names()` when the spec is lowered and the existing path serves
  it (`module_bench.py:636`). Comparing an own component *inside another
  model* waits for B5.
- The answer is keyed by the record's **`revision`**, not by the overlay
  path: `offload.call_key` pickles the arguments, and an edit rewrites the
  overlay in place without changing its path, so the path alone would serve
  one user their own stale answer.
- **Corrections to this plan, made while implementing it** (for the design
  reviewer to rule on):
  - `component_dims_from_model` does **not** get the overlay parameter, and
    there is no authenticated counterpart of `/component-dims`. It has no
    consumer that needs one: the page asks that route *without* a
    `model_id` (the bindings table of shipped models, which an own module
    has none of and which the compare page does not even ask for — it
    restricts that fetch to library names), and an own entry's dims are
    seeded **inside** the bench, from the bench's own loader. Adding the
    parameter and the route would have been two entities with no reader
    (§1.4). The same shape as B3's correction about the six loaders.
  - The outage half of "two ways to answer an outage" was already settled
    in B1: `_own_graph_modules` reads the records `strict=True` and the
    route answers 502. What was left was the empty-`own` ambiguity, settled
    by making the key **absent** under `?component=` rather than `[]` — the
    filter names a library component, which an own module's name never is,
    so the filter has no question to ask about those rows, and `[]` keeps
    its one meaning ("you have none"). A filtered variant lookup now also
    reads no records at all.
  - **The `revision` the answer is keyed by comes from the step that built
    the overlay**, not from the list read. The first version of this batch
    put `revision` into `_SUMMARY_COLUMNS` and took it off the list row —
    but a (user, model) can hold several rows, and the two reads rank them
    differently, so a revision taken from the list could describe a row the
    overlay was *not* built from, which is worse than no key at all. It is
    now published by `routes/spec._served_record` (`record_revision`), i.e.
    by the read that chooses and materializes the overlay, and
    `_SUMMARY_COLUMNS` is back to what it was. Raised by B4's
    implementation review.
  - **The answer's identity is WHICH record plus its revision**, not the
    revision alone. `revision` starts at 0 and the trigger raises it on
    UPDATE, while `record_generation` *inserts a new row beside* a frozen
    one — so a host's newest record can stand at revision 0 again, with the
    same overlay path, and the in-flight/held answer of the row before it
    would be served for it. `record_id` travels beside the revision (both
    from `_served_record`, the same publisher) and both are arguments of
    the offloaded call. Raised by B4's implementation review, second round.
  - **The resolution runs off the event loop.** `_own_module_of` is two
    record reads and a rebuild of the overlay directory; every other reader
    of `user_model_overlay` (`_owned_compose`, `_owned_skeleton`, analyze)
    is already off the loop, and this door was the one that was not.
    Raised by B4's implementation review, second round.
  - **The page's door is a function of "which modules are mine", with an
    unknown state.** A records read that failed is not "none are mine": it
    would send a module of mine to the public route, which answers "no such
    component" — not the real reason, and the opposite of what the service
    layer answers for the same fact (`records_unavailable`). So the page
    carries three states (unanswered / answered / failed) and refuses to
    place a set it cannot place. A **library-only** set is placeable during
    the same outage without the records at all, because a module of mine is
    never named after a library component (the describe door refuses a name
    the library resolves — the same disjointness `?component=` relies on).
    Raised by both of B4's reviews, second round.
  - An own row no longer publishes the record's raw `status`: `servable`
    answers the question, and the status beside it would be a second route
    to the same answer for the next consumer to recompute differently.
  - **The door READS which record serves; the job BUILDS its overlay.**
    `materialize_user_spec` cleared and rewrote the directory when this was
    written, and this door can be asked again while the bench it started is
    still running (a bench past its deadline answers 503 and the client
    re-posts, which joins the running job on one key) — so a door that
    built the overlay would delete, on that retry, the directory its own job
    is walking. (That mechanism is gone: a generation is published beside
    the last one by rename and never rewritten. The decision stands on the
    other half of its reason — the job re-reads the record by id and judges
    it again, `status` not being monotone, so a directory built at the door
    is built from a row that job may not use.) The
    read half and the work half of `user_model_overlay` are now published
    separately (`user_model_record` / `overlay_of`, with
    `user_model_overlay` as the two in one call for the surfaces that do
    both in one breath), the resolved module names the RECORD rather than
    carrying a directory, and the job reads that record by id — no ranking
    happens twice, and a record only moves forward, so the row the job
    reads can be newer than the key's revision but never older. Raised by
    B4's implementation review, third round.
  - **A name the shared library now resolves is no longer one of my
    modules**, asked at read time of the rule's owner
    (`component_reuse.reusable_components`). The describe door refuses such
    a name when the module is written, but a record outlives that moment —
    and the happy path of this very feature is describe → contribute → PR
    merged → deployed, after which the component IS in the library, where
    library-wins means the walk resolves the shared one anyway. Without
    asking, the owner would see one name as two chips and the account door
    would quietly turn the library's column into a column of their own
    host. Visible consequence to state plainly: once your module is merged
    into the library, it leaves "my modules" and appears in the library,
    for everyone, which is what being merged means. Raised by B4's
    implementation review, third round.
  - **One row per host in "my modules", and ambiguity is about hosts.** A
    host holds several records at once (a newly generated one beside the
    merged one, a blocked one beside its repair), but only the row
    `spec_generations.served_row` ranks first is served from, and that is
    the only record whose overlay is ever built — so `_own_graph_modules`
    lists one row per host, from that row. Two records of ONE host are
    therefore not an ambiguity (the earlier draft of this batch refused
    them); two different hosts offering one module name are, and that is
    what `resolve_own_module` refuses. `served_row` is the ranking rule
    lifted out of `serving_generation` so the fold and the serving read
    cannot land on different rows. Raised by B4's implementation review.
  - **The flat `components:` form cannot name a module of mine.** It
    carries no host per name, and a module of mine is a component plus the
    host its record declares. The door asks the request which components it
    names in *either* form (`ModuleBenchRequest.named_components`) and
    refuses the flat one with `entries_required` — a door that looked only
    at `entries` would have left the older form as a way around the
    resolution.
  - **"What one bench call is made of" has one home**:
    `ModuleBenchRequest.bench_arguments` (and `entry_dicts` under it). The
    two doors ask the same question — the public one over the library, the
    account one with a column of my own — and the translation was restated
    at each, so a field added to the request would have been benched by one
    door and dropped by the other. The doors now add only what the request
    does not say: the compose cache, and the overlay a column is served
    from. Raised by B4's implementation review.
  - **The compose cache was keyed by the model's NAME** and is now keyed by
    the base resolution's engine identity (`result_version`, the same
    identity `Composition.cost_identity` uses). `custom:<name>` is one
    caller's own, two callers can keep one of that name, and an edit
    rewrites it in place — so the name as a key would have answered one
    owner with another's walk. Found by B4's implementation review; it is
    the same rule as the `revision` one above (an overlay-derived answer
    may not enter a cache that is not keyed by its owner), one layer down.
    The name stays in the key *beside* the identity: the walk below is
    given it (`Composition(base, model_id=…)` hands it to the loader and
    the roofline), so dropping it would join two identical specs under two
    names — a second claim this fix does not need to make.
  - `/api/spec/describe/restore` was **missing from the rate-limit table**
    on this batch's parent (it hands work to a thread, so the gate
    `test_every_threaded_route_is_limited` was red before this batch). Not
    this batch's doing; fixed here because this batch adds a route to the
    same table and leaving the gate red would hide the next one.
  - **One own module per comparison**, refused loudly otherwise. An overlay
    holds one of a caller's models (`overlay.materialize_user_spec` writes
    per (user, model)), so two own modules would be two overlays in one
    walk — which needs the rule B5 owns (a draft name in both is refused).
    An entry naming a host that is not its record's is refused for the same
    reason: that is B5's question, not a silent override.
  - The **latency sweep** is a public route and cannot see a caller's
    overlay, so with an own module in the compare set the section says so
    instead of drawing a blank (which would read as "still settling"). An
    authenticated sweep is a follow-up, not part of the column.
  - **The door READS the record; the job BUILDS the overlay.** This plan had
    the door resolve the overlay. Building it CLEARED the directory
    (`materialize_user_spec` rewrote the same path — since replaced by a
    generation published beside the last one, which is why the decision now
    rests on the job re-reading and re-judging the record), and the door can be
    asked again while the bench it started still runs (a bench past its
    deadline answers 503, the client re-posts, and the two join on one
    key) — so a door that built the overlay would delete, on that retry,
    the directory its own in-flight job is walking. `user_model_overlay` is
    therefore published as its two halves (`user_model_record` /
    `overlay_of`), with the combined name kept for the surfaces that
    honestly do both in one breath. Raised by B4's implementation review.
  - **An overlay is built only from a record that was JUDGED**, and the
    judgment is a type: `routes/spec.ServedRecord`. The first split handed
    the work half a `(user_id, model_id, row)` triple, which no layer could
    vouch for — the job read a row by id and materialized it without asking
    `SERVED` again, so a record rejected between the door's read and the
    job's would have been benched after analyze started refusing it
    (`status` is not monotone, unlike `revision`). The value can be minted
    only by the two reads that ask that rule, the model comes from the ROW
    (never from a caller), and the by-id read is owner-scoped
    (`records.get_for_owner`, the missing declaration this found: the
    chooser had `get` by id alone). Raised by B4's design review.
  - **A name the shared library NOW resolves is not one of mine**, asked at
    read time rather than assumed. The describe door refuses such a name
    when the module is written, but a record outlives that moment: this
    feature's own happy path is describe → contribute → merged → deployed,
    after which the component IS in the library (where library-wins means a
    walk resolves the shared one anyway). `_own_graph_modules` therefore
    asks `component_reuse.reusable_components`, which turns the
    disjointness two consumers rely on (`?component=`, and the page's
    library-only door during a records outage) into a property the producer
    enforces. The user-visible consequence is on the ask-the-user list: a
    module of yours that gets merged LEAVES "my modules". Raised by B4's
    design review.
  - **The door a compare went through is an argument, not state.**
    `postedKey(body, door)` is a pure function of the two things posted and
    `run` is handed the door; the first version derived the door inside the
    key from the page's current state, which is a second answer to "which
    door did this go through" — and the two drift as soon as `run` outlives
    a change of door, leaving the page unable to recognise its own posted
    request (blank sweep, save button never arms, the same set benched
    twice). Caught by both B4 reviewers; now pinned by
    `test_the_page_knows_its_own_posted_request_by_the_door_it_went_through`,
    which fails on the reverted shape.
  - **"Was the library list answered" is published, not inferred from its
    size.** `libraryError` comes from the fetch that asked — the one place
    that can tell a failed read from an empty one — because the door is
    chosen from that difference and "empty" would otherwise stand in for
    "unknown". Raised by B4's design review.

### B5 — swap it into another model's slot (LAST, left unpushed)
- Reuses the overlay directory that exists (`overlay.overlay_drafts_dir`) and the
  composed spec's own `drafts:` list — no third kind of overlay directory.
  "Components this spec opted into" is answered by what already answers it
  (`loader.draft_components()`, `document.drafts`), not by widening
  `component_names()`, whose exclusion of drafts is deliberate
  (`loader.py:1784`).
- Mounting two records in one analysis (the base model's and the component's)
  needs one rule: a draft name present in both is **refused, loudly** — never
  silently resolved in favour of either.
- **This edits `backend/arch/*.py`, which voids every warm cache**
  (`backend/fingerprint.py`). Committed last, left on local `main` unpushed
  until the user batches it with a release.
- Owner yaml is never written into `backend/arch/components/`: that directory
  is hashed, and it would leak between users.

## Follow-ups this plan creates (not in it)

- `/api/spec/describe/mine` reads the records non-strict, so an outage
  there draws "you have no models" — the same disagreement this batch
  removed between the two halves of "my modules". The browser's own
  `useMyModels` swallows it to `[]` too, so it is a fix on both sides.
- "My modules" and "my models" are complements over the records a describe
  turn writes, but not over ALL records: `my_described_models` also asks for
  the `custom:` prefix, so a plain HF generate record is in neither list (it
  is under `/api/account/generations`). The rule the two lists share is
  narrower than "every record belongs to exactly one of them" — which is how
  `_own_graph_modules` words it — and the three lists together are what a
  person's records actually divide into. Noted by the third implementation
  review of the "After B4" follow-ups; the reading itself is one authority
  (`DescribeTarget.of_record`), so this is about what is claimed for it.
- A module named after a primitive op (`rmsnorm`, `silu`) is not refused:
  the door refuses a name `loader.component_names()` already has, because
  "library wins" is written down for components. What a slot pointed at a
  draft whose name is an op's does is not established, and the service
  layer is the wrong place to ask (§2.7 keeps `OP_REGISTRY` out of it) — if
  it resolves to the op, the question belongs to the loader or the schema.
- Refine's refusal sits after the credential preflight, so a caller with no
  BYOK key hears about the key first; the superseded refusal next to it is
  deliberately before that, "so the answer names the real reason".
- A PASS review of a module record leaves no admission record, so the
  account page lights Open PR and the refusal only arrives on the click.
  The page should read `offers_component` and not offer it.

- Agent Fix and refine on a module of your own: their prompt builders would
  have to carry the same target descriptor. Until then they are refused.
- **The host could be derived instead of hand-copied.** A host spec is a
  mechanical function of three facts the route already holds and checks
  (`base`, `slot`, `component`), and B2 asks the agent to write it — which
  made it the first spec in the repo to use `base:` *and* override
  `components:`, and the first draft of that instruction produced a spec
  that did not evaluate (see B2's disposition). If the host were generated
  from those three facts, or seeded as a minimal template the agent only
  adds to, it would have one producer and the base-merge rule would not
  have to be restated in a prompt at all. Raised by B2's implementation
  review; it is a design change to what a module turn writes, so it needs
  the design reviewer before anyone builds it.
- Comparing an own component inside another model is B5; before B5 it is
  refused rather than silently bound to the wrong host.
- **The door is chosen by the session — DECIDED 2026-12-09 (the user).**
  Signed out, nothing changes: a public, library-only comparison through
  the public door. Signed in, the comparison is *the library plus your
  own*, through the account door. Signing in only ADDS your own models and
  modules on top of the library; it does not change how the public part of
  a comparison behaves.

  What that removes: the page's three-state door, its use of the
  library/own disjointness, and the door prefix in the posted identity.
  "Which name is mine" then has exactly one derivation, on the server. It
  is the shape B5 inherits, so it lands before B5 widens the overlay.

  **What a signed-in caller gets while the records are down**
  (asked for with the decision; this plan's recommendation):

  *Read the records only when the set needs them.* The account door
  already resolves every entry name against the library
  (`component_reuse.reusable_components`, the same read
  `_own_graph_modules` makes). So:

  - every name in the set resolves in the library → no records read at
    all, `own=None`, and the comparison runs exactly as the public door
    runs it (the same call key, so nothing is computed twice). A records
    outage does not touch it, which is what makes "signed in = public plus
    your own" literally true rather than "signed in = a comparison that
    also fails when my records do".
  - a name does not resolve in the library → it can only be one of mine,
    so the records must be read, and an outage there is refused loudly
    (`spec_generations.SpecGenerationsUnavailable`, now raised rather than
    held — see the landed follow-up below). Drawing it as a library
    component is the silent mis-resolution this plan refuses, and
    "degrade to library-only" would be exactly that.

    Not "degrade the whole comparison to library-only" and not "refuse every
    signed-in comparison": each is right for one half of the sets and wrong
    for the other, and the set itself says which half it is in.

    This paragraph is about COMPONENT names. The host/base model name has the
    opposite precedence, and B5 must keep it: a signed-in caller's own record
    of a model wins over a library model with the same id, exactly as every
    other account door resolves it (`user_model_record`). So a set that names
    a host the caller keeps does read the records, and an outage there is
    refused loudly rather than silently comparing the library model.

    Two things to write down with it. First, **library wins on a name**: a
    module of mine that has since been merged is resolved by the library,
    so under this rule the records are not read and the comparison draws the
    LIBRARY component — consistent with the describe door, which refuses a
    module name the library already resolves, and with the "a merged module
    disappears from the picker" follow-up. Second, the library scan is a
    first-use cost already paid off the loop; the door must ask the same
    producer the bench asks, not a copy of the name list.
- ~~**A serving overlay is rebuilt in place, not swapped.**~~ **LANDED
  2026-12-09** (`fix: a serving overlay a reader holds is never rewritten
  under it`). `materialize_user_spec` publishes a generation named for its
  CONTENT (`<model>.g-<sha256[:16]>` of model + spec + serving files +
  snapshot + the on-disk writer layout),
  staged in a hidden sibling and published by one `os.rename`; an earlier
  generation is retired by AGE (`OVERLAY_READ_HOLD_S`, 900 s since it was
  last handed to a reader), because the only reason it outlives publication
  is a reader still walking it. The
  same bundle is the same directory, so a re-save is a no-op rather than a
  rewrite, and `shared_spec_miss`'s cached specs get it for free. Two
  tests re-derived `<root>/<user>/<model>` by hand and now read the path
  the producer returned. Every materialize stamps the hand-out, and both
  collectors (`_retire_generations` and the root cap) read that one clock;
  the stored-spec gate asks `iter_published_overlays` for the newest
  generation of each model instead of re-deriving the leaf name. WHICH
  model a generation serves is read from the spec the writer stamped inside
  it (`published_model_id`): the escape `_safe` applies to a name is not
  injective, so no reader can invert it, and the same read is what makes a
  directory a published generation at all — the scratch area and a
  half-finished delete are not reported as one.
  *Not* absorbed, and still open: the identity half B4's design review
  asked for — `(record_id, revision)` is still carried on the resolved
  module by hand rather than being the writing step's own declared
  identity (`offload._call_part`'s `InferenceEstimateRequest` branch is the
  shape). The content digest is now a second, independent name for the
  same thing, which is the argument for doing it: two names for one
  identity is where drift starts.
- **`served_row` and `SERVED` live in the hosted transport module.** They
  are a rule over the status vocabulary, whose home is
  `spec_worker/outcome.py` (where `SERVABLE` / `PENDING` / `MUTABLE` are),
  and a local-tier row now reaches through `spec_generations` to be ranked.
  Harmless today because the local store holds one row per (user, model),
  so the fold is a no-op there — which is exactly the constructive safety
  §1.5 says to write down rather than rely on. Move it when the local tier
  grows a second row. Raised by both of B4's reviews.
- **The picker and the bench read different tiers.** "Which modules are
  mine" comes from `records.list_for_owner` (local *or* hosted), while
  which record serves a model comes from
  `spec_generations.serving_generation` (hosted only, and `None` when
  Supabase is unconfigured). A deployment with auth but no Supabase
  therefore lists chips whose bench answers `no_model` — with a message
  ("Open it once to rebuild it") that names the wrong reason. The same
  asymmetry already exists on the analyze side, so it is B1's producer
  choice to revisit, not B4's. B4 narrowed it: the job's half now goes
  through the chooser (`records.get_for_owner`), so the only remaining
  reader of the hosted tier on this path is `user_model_record`. And the
  fix is not a shape to design — the chooser already HAS the by-model half
  (`records.serving_generation`: hosted ranked read, or the local pair's one
  row), so it is one call swapped plus the decision that swap carries: a
  local deployment's analyze would start serving local records. That
  decision is the thing to ask, not the mechanism. Raised by B4's design
  review (both rounds).
- **The door flipping under an unchanged body is still untested.** B4's
  round-5 test pins the half that broke (the page recognising its own
  posted request: the staged set is created before the door is known, and
  the sweep only runs if the two agree), so the identity is no longer
  unguarded. What remains untested is the other half — the body does not
  change and the door FLIPS, because a module described elsewhere lands in
  a re-read and the same set must be posted again, to the other door. No
  mechanism does that re-read today (that is the `own` comment's
  constructive premise), so this test arrives with the page-local describe
  flow that creates one. Raised by B4's implementation review.
- **Two more doors memoise a caller's answer with no record identity.**
  `_owned_compose` and `_owned_skeleton` (`routes/describe.py`) are
  offloaded on `(user_id, request)` alone, while this batch threaded
  `(record_id, revision)` into the module-bench key for exactly this
  reason: inside `offload`'s 600s hold a caller who edited their record can
  be served the previous record's compose or skeleton. Same family as B4's
  key, named here rather than fixed in it — the fix is the same shape (the
  door reads which record answers; the identity travels into the key), over
  two more routes, and it should be weighed against the atomic-swap
  follow-up below, which touches the same reads. Raised by B4's
  implementation review.
- **A module that gets merged disappears from the picker with no
  explanation.** Once the library resolves the name, the row is dropped
  from "my modules" (it has become a library component for everyone), so
  the page has no fact left to explain the disappearance with — and an old
  shared link `?pick=<name>@custom:<host>` now routes to the PUBLIC door,
  which cannot resolve `custom:<host>` and answers a per-entry error rather
  than "this is a library component now". Both reviewers asked for the
  sentence; publishing the dropped row with its reason would be an entity
  with one reader, so it is decided together with "the door could be chosen
  by the session alone" below — the two are the same question about how
  much the page should know about ownership. Raised by both B4 reviewers.
- ~~**An outage refusal must be raised, not returned as a keyed
  result.**~~ **LANDED 2026-12-09** (`fix: an outage is not a result, so a
  job raises it instead of returning it`). The outage stays an exception
  for as long as it crosses a job boundary: the rule is written on
  `SpecGenerationsUnavailable`, the sentence has one author
  (`routes/spec.records_unavailable`),
  one app handler in `service/ha_api` answers it with one 503,
  and the two mints stopped catching it. Five doors that caught it only to
  return that same sentence are gone with it; the two doors that own a
  status code (the module list's 502, a core estimate's 503) still say it
  in their own language, and the estimate one now reads the exception
  instead of sniffing a refusal's `status` string. The find as written:

  `_owned_module_bench` answers a records outage as its RESULT, and
  `offload` holds a result for 600s under that call's key
  (`_HOLD_S`/`_settle`) — so a caller whose read failed keeps being handed
  "could not read your saved specs" for ten minutes after the database
  came back, and refreshing cannot escape it (same key); only changing the
  compare set can. The other refusals are fine held: any status change
  bumps `revision` (`init.sql`'s unconditional BEFORE-UPDATE trigger), so
  they are the true answer for that `(record_id, revision)`. Two things to
  carry into the fix: `_settle` already drops a task that RAISED, so
  raising it out of the job and letting the route translate it is the
  existing lever — and `offload.report_degraded` is NOT, because it reads a
  ContextVar set only in the server process while this job runs in the
  compute pool, which would make it a no-op in production and a pass in
  tests. Both reviewers checked this independently; the design review also
  verified the trigger. Lands with the atomic swap below (same reads).
- **One more door picks its route by hand.** `SlotDiff` (`Playground.tsx`)
  posts to the PUBLIC `/api/playground/module-bench` with the editor's
  `base_model_id`, which can be a caller's own `custom:` model (the model
  editor serves those — `/api/account/playground/model-skeleton`,
  `_owned_compose`). Older than this plan (before B4 there was no
  authenticated bench to choose), but B4 is what makes it a second place
  that decides a door — so it belongs with "the door could be chosen by the
  session alone", whose answer decides how this one is written. Raised by
  B4's design review.
- **The chooser's by-id read without an owner is gone.** `records.get`
  (by id alone, no owner) had no production reader on this plan's parent
  and was the weapon of B4's round-5 bug; B4 deleted it along with its
  read-back use in `tests/backend/spec_worker/test_records.py`, leaving
  `get_for_owner` as the only by-id read. Noted here because both reviewers
  found it: a public symbol with no reader survives by being adjacent to
  the one everybody uses.
- **An authenticated latency sweep.** `/api/playground/module-latency-sweep`
  is public and cannot see a caller's overlay, so a compare that draws a
  module of my own gives no timings for it (the section says why — B4). The
  sweep would need the same two things the bench got: the caller's own
  module resolved, and the overlay threaded into the walk. It is the same
  shape as B4, one route over, which is why it is a follow-up and not a
  correction: nothing in it is undecided.
- **B5 must widen the overlay `module_bench` already takes, not add a
  second way to load a draft.** B4 gave the bench ONE `overlay_dir`, which
  is exactly a caller's own serving overlay for one of their models. B5
  mounts two records in one walk (the base model's and the component's), so
  it must compose or widen that argument — `overlay_component_dirs` plus
  `Slot.candidates(loader)` reading the same list — and must not grow a
  parallel "load a draft component by hand" path beside it. Two ways to
  mount a draft is the second derivation path §1.2 refuses, and the
  duplicate-name rule B5 owns could then only be enforced on one of them.
  One more constraint from B4's design review: `serving_loader`'s second
  return value ("which overlay this model's config and checkpoint record
  came from") is a SINGLE value, and widening the component search path
  must not pluralize it — that is where a second path would start.
- **A write still takes `offers_component` as an optional argument.** B3
  put the keep-gate inside one verdict and gave `invoke_verdict` and
  `_publish_to_cache` a required `offers_component`, so no keeper can be
  written without saying what it keeps. The *writes* underneath
  (`spec_generations.record` / `record_pending`, `records.record`) still
  default it to `None`, and the column is sticky — so a future keep point
  that wrote a record WITHOUT asking for a verdict would inherit the
  module declaration and never meet the gate. Today every write site sits
  right after a verdict, which is exactly the "constructively safe" that
  §1.5's own precedent says is a to-fix rather than an observation. The
  shape §1.5 asks for is a write that takes a value only a verdict can
  mint (a `Verdict` object carrying both the result and what was judged),
  instead of a bare optional string. Raised by B3's design review.
- **"My modules" still answers two statuses for one outage.** The records
  half of `/api/account/modules` is answered by the app's one 503, which is
  what the route leaves it unhandled for; the variants half raises a 502 of
  its own, because `module_variants.list_for_user` reports a read it could
  not make as `None` — the shape the records read just stopped using, one
  module over. The two halves of one answer should not describe a database
  outage differently, and the fix is the same one: the read raises, and the
  app says it once. Until it is made, the asymmetry has a user-visible cost
  the other way round: the records half raising turns the WHOLE answer into
  the app's 503, so a records outage takes away the "saved dims variants"
  panel too (`AccountWorkspace`'s catch sets `variants` to null), even
  though that read succeeded. Answering half a 200 instead is not the fix —
  `DescribeModel`'s `d.own ?? []` would read an absent key as "you have no
  modules", the silence this whole entry exists to stop — so the step that
  closes this one is the raise, after which both halves of the answer fail
  together and say why. The 502 is pinned by
  `test_list_failure_is_502_not_a_fake_empty`, which that step must change.
- **The stored-spec gate goes quiet about a spec it cannot name.**
  `overlay.published_model_id` answers None for a leaf that is a directory
  with a `models/` inside but no spec stamping the model its name promises,
  and `iter_published_overlays` then skips it — so `tools/check_stored_specs`
  reports nothing at all about that leaf and exits 0, which is a gate falling
  silent about exactly the directory most likely to be broken. Both reviewers
  of this wave have now raised it twice. The shape it asks for is two facts
  instead of one — "is this a published generation" (a `models/<name>.yaml`
  exists) and "which model does it declare" (the stamp) — with a disagreement
  between them as a finding rather than as "not a generation";
  `check_overlay(root, *, model_id="")` never uses `model_id`, so the gate can
  already load a leaf whose model is unknown. Recorded here, not built.

## Not in scope

A `user_modules` table or a module `records` kind; a `module:` id namespace;
a pointer row from `user_module_variants` to a record; dims-variants over
your own module; a module-only agent task or pipeline; module version history
separate from the record's; promoting an owner component into `library/`; a
new component validator or CLI. The word "carrier" (no provenance in this
repo) — the model a component is evaluated inside is its **host**.

## Open question — what stops a rebase from putting reviewed work back (NOT answered)
Raised by the third design review of this wave, and recorded here because the
answer is a change to how work lands, which is bigger than any batch of this
plan and the user has not decided its scope. **Nothing in this wave fixes it.**

What happened: one of this wave's own commits had to restore a whole reviewed
change (`spec_generations`'s "a read that could not be made raises") that a
rebase had quietly dropped. A rebase picks a side per FILE, and that change
spans two kinds of file — the rule lives in `spec_generations.py`, while the
sentences that only hold BECAUSE of it live in each caller's comments, and
`returns None` and `raises` have the same signature. Picking one side left
every file self-consistent and the whole false. Three tests that would have
gone red existed already; they were red on main and nobody ran them.

So "add a check" is not the answer — the check was there. The two candidate
answers the reviewer gave, neither of them built:

1. **Derive which tests a diff owes, instead of remembering it.** CLAUDE.md
   §5.5 already declares the mapping (change `<pkg>/`, run `tests/<pkg>/`),
   and nothing executes that declaration. A small step that maps
   `git diff --name-only` onto the mirrored test files and runs them — at the
   point a branch is squashed into local main — would have turned this
   regression red on the spot.
2. **Check a re-landing against the work it re-lands.** The only thing that
   can see "a rebase dropped a hunk" is
   `git range-diff <old base>..<old tip> <base>..<rebased tip>`, run after the
   rebase and before the merge. Comparing files-exist or tests-green cannot:
   the tests that disagreed were not being run.

Both are process, not product. Whoever takes this should pick one and say so
here; until then this is a known hole, not a solved problem.

## Disposition log

Appended as each batch lands: who signed, what the must-fixes were, and where
the batch differed from this plan.

### After B4 — the panel that changes it, and three follow-ups (landed)
Asked for by the user after trying the editor on their own models: picking
one of their models did not open the agent panel, a module of theirs was
not in the list at all, and Stop was not to be found. Three commits, in
this order (the first two are the follow-ups B4's reviews ranked first):

1. `fix: a serving overlay a reader holds is never rewritten under it` —
   content-named generations, published by one rename, retired by age.
2. `fix: an outage is not a result, so a job raises it instead of
   returning it` — the records outage stays an exception across a job
   boundary, one author for the sentence, one handler for the answer.
3. `feat: a model or module of your own opens the panel that changes it` —
   the page asks which of the caller's RECORDS the box names rather than
   which model the editor loaded; a module's record IS its host, so it is
   listed from `/api/account/modules` and opens the same panel. History is
   offered on the model line, and the panel stays mounted (as a bar with
   its Stop) while a turn runs, because unmounting it stopped the watching
   and not the run.
4. `fix: what a run on a record is working on is an input to its prompt` —
   Agent Fix and Refine run on a module record. What the record offers is
   handed to the prep (`prepare_fix` / `prepare_refine_prompt` /
   `prepare_review`, and required by `assemble_task_prompt`), so no path
   can build one of these prompts without answering "is this a module host,
   and which component does it offer"; the prompt carries the rule (the
   component is the subject, the host is a probe that stays small); and the
   harvest is refused if the fixed spec no longer serves the component, by
   the same question the hand-save door asks
   (`DescribeTarget.offered_by`). `module_refusal_why` keeps refusing the
   two doors that PUBLISH — Open PR and the corpus admission.

Where this differed from what was asked: the user's note on (3) named
`spec_generations.update_spec` carrying `offers_component`. It does not
need to — `update_spec` PATCHes the bundle fields only, so the record's
sticky column stands through a fix, and the keep-gate reads one producer
on every path (`worker._offers_component`, which `record_jobs` already
builds from the record's own column). What is still refused on a module
record is **Agent Fix and Refine**, and the reason is the prompt, not the
write: `prepare_fix` builds its task body before the target is attached,
so the agent would be asked to repair the host without being told it is a
module's. Lifting it is a prompt change plus narrowing
`module_refusal_why` to PR/admission, and it is NOT what the drawer
needed — a module of your own is changed in the drawer by asking the
agent again, which carries the target already. Left as the follow-up it
was, and done as "After B4" item 4.

### B4 — it shows up as a comparison column (landed)
Both reviewers signed on the sixth read; four of the first five rounds
returned NO_PASS from at least one of them. The pattern is worth keeping:
every blocking item was the same bug family one layer in — a fact with two
answers, or a carrier allowed to skip the question — and none of them
crashed anything. They were a stale column, a deleted directory, a blank
panel, and a wrong reason.

Round 1 (both). The compare resolved the caller's module from the request's
`model_id`, which let a caller point their module at a host their record
does not name; and the translation from request to bench arguments was
restated at each of the two doors. Fixed by making the account route read
the one producer of "which modules are mine, and at which host"
(`_own_graph_modules`), and by giving the request one home for what a bench
call is made of (`bench_arguments`).

Round 2 (both). "Which record of this host" was not answered by one rule:
the fold that lists my modules and the serving read could land on different
rows. `spec_generations.served_row` was lifted out of `serving_generation`
so they cannot, and the two are pinned against each other in a test.

Round 3 (implementation). The memo key of the column was the overlay PATH,
which does not change: `materialize_user_spec` clears and rewrites the same
directory, so an edited module was served the previous record's numbers
inside `offload`'s hold window. The reviewer traced `init.sql` to show that
`revision` alone is not an identity either (`record_generation` inserts a
row beside a frozen one, and the new row starts at 0 again), so the key
became WHICH record plus its revision, both published by the step that
chose the record.

Round 3 (both, independently). The page folded a FAILED records read into
"none of them are mine", which would send a module of mine to the public
route — answered there as "no such component", the opposite of what the
service layer says for the same fact. The door became a tri-state, and an
unknown door posts nothing.

Round 4 (implementation). The door built the overlay before minting the key,
and a bench past its deadline answers 503: the client re-posts, joins the
running job on one key, and the door's second pass `rm -rf`s the directory
its own in-flight job is walking. `user_model_overlay` was split into the
read half and the work half; the job builds.

Round 4 (design). That split handed the work half `(user_id, model_id, row)`
— three values no layer vouches for together — and the job never asked
`SERVED` again. `status` is not monotone, so a record rejected between the
two reads would have been benched while analyze already refused it. The
judgment became a type (`routes/spec.ServedRecord`), mintable only by the
two reads that ask the rule.

Round 4 (design). "A module of mine is never named after a library
component" is true when the module is written and false for the life of the
record — this feature's own happy path puts the name in the library. The
producer now asks the library at read time, which turns a premise two
consumers relied on into a property. Its user-visible consequence (a merged
module leaves "my modules") is on the ask-the-user list.

Round 5 (both, independently). `postedKey` derived the door from page state
while `run` was handed it — a second answer to "which door did this go
through", which drifts the moment `run` outlives a change of door (the
common case: a comparison restored from a link is staged before either read
lands). Then the page cannot recognise its own posted request: blank sweep,
dead save button, the same set benched twice. Now a pure function of the two
things posted, pinned by a test that was checked against the reverted shape.

Round 5 (implementation). `records.get_for_owner` claimed a strictness it
did not have: the hosted read returns None on 4xx, while the by-id read it
replaced raised. A rotated key or a 429 on the job's read would have told
the owner their record is GONE — the one thing not to say when the truth is
"could not ask". `get_for_user` gained the `strict` its two siblings
already declared, and the unscoped `records.get` (no production reader, and
the way around the scoped one) was deleted.

Where this batch differs from the plan: sixteen corrections, listed in B4's
own section above. The ones that changed the plan's shape rather than its
details are the door/job split, the judged-record type, asking the library
at read time, and the identity of a cached answer being WHICH record plus
its revision.

Observation items settled rather than carried: `served` derived instead of
stored, the record judged before the type is built, one author for the
outage sentence (with no transport text in it), the by-id read scoped, and
`records` imported where it belongs. Six went to Follow-ups, each with the
reasoning that makes it actionable — most notably that an outage refusal
must be RAISED rather than returned as a keyed result (`offload` holds a
result for 600s, and `report_degraded` cannot be the fix because it reads a
ContextVar that does not cross the process boundary — it would pass in
tests and no-op in production).

### B3 — keep it only if it benches (landed)
Both reviewers signed on the third read; both returned NO_PASS on the first
two. Every blocking item was about the shape of the answer or about who owns
a fact, not about the gate itself — which is the right outcome for a batch
whose whole content is "one door instead of three remembered checks".

Round 1 (design). The gate answered with a `str` (`why_unbenchable`, `""` for
pass), which meant it had thrown away the one fact a keeper needs: whose fix
it is. Worse, an engine gap raised as `NotImplementedError` escaped it
entirely, reached `_on_success` as `Downgrade("crash")`, and discarded the
pending record this gate's own argument says to keep. It now hands back the
exception the walk raised (`module_bench.bench_in_host`) and `invoke_verdict`
folds it through `Refusal.of` / `refusal_finding` into `analysis_refusals`
and `blocked_by_engine` — the classification validate already publishes — so
a spec refusal travels with its declaration and fix into the repair loop
while an engine gap blocks and keeps the record. Infrastructure failures are
re-raised (`validate.INFRASTRUCTURE`, exported for the same reason: every
reader that turns a raise into a finding owes that distinction).

Round 1 (implementation), four items. (1) A fourth keep point existed —
a pending record's re-check (`service/record_recheck`) — and it bypassed the
gate; it asks the door now. (2) The door's `offers_component` had a default,
so a keeper could be silent; it has none, on both keepers (`invoke_verdict`
and `_publish_to_cache`). (3) Plain validate was reachable, which is *how*
the fourth keep point was written without the gate: it is now one of two
named doors, `validate_report` for a reader that keeps nothing and
`invoke_verdict` for one that keeps something. (4) The gate was stricter than
the Playground, demanding a single call; "which call" is the comparison
column's question, so any call of the component will do and only a host that
calls it nowhere is refused. Also: the shared fixture leaked `os.environ`,
and it restated the host's `components:` map by hand — it takes `monkeypatch`
and derives the map from `llama.yaml` now, so renaming a slot in the library
cannot leave it benching a different graph and still green.

Round 2 (both). The required keyword broke 20 existing calls of
`_verify_spec_output`, which the subset I had run deselected — a reminder
that a `-k` filter chosen to show the new tests is not a gate. Three
`monkeypatch` targets pointed at the renamed symbol and would have errored,
not skipped, in the default set; one of them had to go on plain validate
rather than on the door, because stubbing the door short-circuits the gate
at the very keep point it was once missed at. Taken from the same read:
`validate_report` was a zero-behaviour forwarder, so the private name was
deleted rather than kept beside it (§1.4 — what stops a fifth keeper is the
required argument, not an underscore).

Round 2 also produced the one correction worth recording. The implementation
review read Agent Fix as an ungated fifth keep point whose answer was
structurally `None`. The path does not exist: `routes/spec.module_refusal_why`
refuses a fix (and refine, and a PR, and admission) on a module record, and
every door into Agent Fix reads it through `repair_offer_for`. But the shape
of the objection held — the fix path was *correct by coincidence*, which
§1.5's own precedent calls a to-fix rather than an observation — so
`record_jobs` now builds the run's target from the record's own
`offers_component`, using the existing descriptor rather than a second key.
`worker._offers_component` still reads one producer, and the gate was
already right when that refusal was lifted ("After B4" item 4) — where the
target became an argument to the prep rather than a stamp applied after
it, because the prompt has to carry it too.

Round 3 observations, both taken: the record read sat outside the `try` that
releases the run key, so a row too old to answer its own column would have
held the fix lock until epoch recovery; and `records._read_leaf` now
normalises that column, so a row answers every column its store declares
(the hosted tier already did, by naming it in the select) instead of each
consumer choosing `.get` or `[...]` for itself. `routes/describe` was the
last keep point still reading it with `.get`.

Differences from the plan. This section listed six `get_default_loader()`
sites; only one may take an overlay, and the reason is now a standing rule in
that section — an overlay-derived answer may not enter a cache that is not
keyed by its owner. The other four answer about the shared library and each
fills a process-global cache with no owner in its key; both reviewers
confirmed the judgement and that the bench path uses none of them.
`component_dims_from_model` is the fifth and gets the parameter in B4.

Left as noted, not done. The writes underneath the gate
(`spec_generations.record` / `record_pending`, `records.record`) still take
`offers_component` as an optional argument, and the column is sticky, so a
future keep point that wrote a record without asking for a verdict would
inherit the declaration and never meet the gate. Today every write sits right
after a verdict; the §1.5 shape — a write that takes a value only a verdict
can mint — is in Follow-ups. Also noted: the re-check keep point has no
module test case of its own (it is covered only by sharing the door's
implementation), and `/api/spec/describe/mine` still reads that column with
`.get`, which is a read rather than a keep.

### B2 — a describe turn writes a module of its own (landed)
Both reviewers signed. Design review signed on the first read. Implementation
review returned NO_PASS twice, and both rounds found the same shape of
defect — a fact with more than one producer — rather than anything about the
module feature itself. What changed after the design sign-off was all
implementation, and the implementation reviewer read every round of it; the
one structural addition a later design read should know about is
`NormalizedBundle.served_drafts`, which publishes an answer normalization
already computed rather than adding a concept.

Round 1's three blocking items. (1) The task text restated the reuse question
the system prompt already asks, spelled the interpreter bare (`python`) and
told the agent to ask before writing the file it reads: deleted, so the rule
lives in `system.md` alone. (2) The name door refused only what
`component_names()` has, which left the 11 shared drafts: it now asks
`component_reuse.reusable_components`, the same `draft_components()` ∪
`component_names()` the reuse check asks, so "a name that already resolves"
has one answer. (3) The restore test was not discriminating — the standing
row it built held no draft either — so the module row is now really a module
(file, `drafts:` entry, slot), with the reverse case beside it.

Round 2's two. (1) `system.md` still spelled one command bare, and five more
places did: the real fault was that "the interpreter an agent may run" had two
producers, the sandbox allowlist from `sys.executable` and the prompt text by
hand, so every prompt had to *remember* to agree with the sandbox. One
declaration now, `agents.base.AGENT_PYTHON`, read by the allowlist and by
every prompt builder. The test that catches it already existed and watched
only the review and fix bodies; it now reads the generate, describe and system
prompts, which is where the bare `python` was. (2) The name door's only test
passed a library name, which the *old* narrower question also refuses — the
test could not fail on the thing round 1 fixed. It passes a shared draft now.

Two defects the work turned up on its own, both taken:

* A host spec that named only its own slot dropped the base's other
  components (`base:` is a shallow merge; a mapping is replaced wholesale,
  `loader.merge_base_documents`) and the spec stopped evaluating — so B2's
  first prompt would have pushed *every* module turn into a bad spec. Caught
  by the restore test's positive case, which really runs validate. The prompt
  now states the rule; a refusal inside normalization was considered and
  rejected, because replacing a mapping wholesale is used on purpose
  (MiMo-V2.6 rewrites `view:` to drop an inherited entry) and a spec that gets
  it wrong is already refused loudly. The better form — derive the host from
  the three facts the route already holds instead of asking the agent to copy
  a map — is in Follow-ups, for the design reviewer.
* "Does this bundle still hold the module" was being re-derived from the files
  that travel, and normalization's own answer (`kept_drafts`) was never
  published; the two disagree where a draft resolves to a same-signature
  component of the shared tree. Normalization now publishes
  `NormalizedBundle.served_drafts` and the consumer reads it.

Differences from the plan: the refusal B3 was to own — a bundle that no longer
serves its module — is here, because the sticky field made it reachable at
both doors that judge a bundle (restore and hand save) as soon as the field
existed. `_target` takes no `model_id`. Nothing else differs.

Taken from the signing read, too: `served_drafts` has no default, so the one
bundle built without normalizing (`tools/check_stored_specs --no-migrate`)
answers with the spec's own `drafts:` instead of silently answering "none";
and the name-door test takes its input from the loader
(`draft_components() - component_names()`) rather than naming a draft file,
so promoting that draft into `library/` cannot leave the test green and
blind. Left as noted, not done: the reverse half of the sandbox-command test
is now satisfied by the system prompt alone (a task body may omit a command
it can run), and `_prompts/tasks.py`'s tool-allowance line still names the
two modules without the interpreter.

### B1 — the record says what it offers (landed)
Both reviewers signed. Design review signed on the first read with no
blocking items. Implementation review returned NO_PASS on the first read
with two blocking items, both real and both reproducible on their own — I
had first filed them under "suite pollution" without running the affected
file alone, which is the cheap check that tells the two apart:

1. The pinned `record_generation` RPC body in
   `tests/backend/service/test_service_role_requests.py` asserts the whole
   dict, so a writer that declares a new parameter must move it too.
2. `/api/account/modules` without `?component=` now reads the records, and
   the existing test had no mock for that read.

The second one was not fixed by adding a mock. That same test file already
asserts `test_list_failure_is_502_not_a_fake_empty` for the variants half,
while the own-graph half was drawing `[]` from a database it could not
read — the two halves of one answer disagreeing about what an outage looks
like. `spec_generations.list_for_user` gained `strict` (the idiom `get` and
`get_for_user` already use), `records.list_for_owner` passes it through, the
route answers 502, and a symmetric test pins it.

The review's sharpest non-blocking find was a real fork: the two SQL bundle
writers answered one question in opposite directions. `record_generation`'s
UPDATE keeps the standing value when a write names none, while promote
assigned `v_row.offers_component` outright, so a pending bundle declaring
none would have CLEARED the target's module mark. Nothing pinned it,
because the shared table only had the other direction. Promote now uses the
same rule, and the table pins both directions plus the `ON CONFLICT`
carrier (10 cases, green on real Postgres).

Also applied from that review: the PATCH-keys test moved to the service
tests and uses that file's `httpx_mock` idiom; the refusal tests are one per
door, because only a parametrize's first case is in the default set, so a
second case would be a door the push and deploy gates never check; and a
self-contradicting comment on `_SUMMARY_COLUMNS` went away.

Where the batch differs from the plan:

* Agent Fix is refused in `repair_offer_for`, not in `account.py` as the
  plan said. That function's own docstring is "every reader goes through
  here", which makes it the single door; a route-level copy would have been
  the fifth hand-carried copy of a status rule.
* "The follow-up turn reads the field" moved to B2. B1 has no turn that
  writes a module and no target descriptor, so reading it here would be
  dead code.

Tests at the merge: `tests/backend/spec_worker/test_records.py` green with
`-m regression` (25); the supabase suite 46/46 on real Postgres;
`tests/backend/service/` 11 failed / 19 errors — **identical to the same run
on the batch's own baseline** (the `test_shared_spec_cache.py` /
`test_sweep_cache.py` / `TestRpc[sweep_cache]` files, which pass when run
alone): pre-existing cross-test pollution in that directory, on the list to
raise with the user, not this batch's.

### Plan — SIGNED (round 5)
Design review signed the plan after five rounds. What the rounds bought, in
one line each: the fact got an owner (the record declares `offers_component`;
nothing infers it from a name, a slot or a second table); the rule got hung
on the bundle instead of on whether a writer remembered to name it; the
refusal got one door instead of three entrances; the keep-gate got an owner,
before the write, because there is nothing to undo a write with; and the
batch order stopped putting a gate before the plumbing it needs.

### Plan, round 4 → 5
Design review confirmed all four of round 3's items fixed and returned one
remaining blocking item, on batch order: B3's gate needs `module_bench` to
see a `custom:<name>` host, which lives only in a user's overlay, and the
`overlay_dir` / `serving_loader` rework that makes that possible was parked
in B4. Left there, B3's implementer meets a gate that cannot see its host
and the cheapest way out is a second hand-rolled path to a draft component.
The rework moved into B3, which is its first consumer; B4 is now the column
and the revision key. Also taken, as that review asked, without another
round: B1's batch list no longer contradicts the consumer table about where
contribute is refused (`routes/spec.py`, not the create-PR route); the two
record reads each declare their own column set, because the summary select
deliberately omits the bundle; and the expectations table states what the
local backend answers for the pending rows (`none`) instead of skipping
them.

### Plan, round 3 → 4
Design review returned NO_PASS on round 3 with four blocking items, all
four confirmed in the code and all four accepted. (1) The sticky rule was
still phrased per-writer and so missed a third bundle writer —
`record_pending_generation` — by which a module blocked by an engine gap on
its first turn would be born NULL and the next turn would write it as a
plain model: round 2's failure mode through a door that was not listed. It
also had promote wrong: promote *moves* a bundle to another row. The rule
now hangs on the bundle itself, and the one bundle writer that does not
carry the field (`update_spec`) is sound only because fix/refine are
refused — that 409 is named load-bearing. (2) Corpus admission has three
entrances, not one: a PASS starts it, from a user review and an admin
review, and `/admission` re-runs with no PR. The refusal moved to
`launch_spec_pr` / `launch_admission`, the door all of them pass — the
precedent being the docstring of the very function that starts it. (3) Both
lists are served by `list_for_user`'s own inline select, which the plan had
not widened; it now reads one declared column set instead of being a second
hand-written list. (4) B3's gate had no owner: an agent turn's record is
written by the worker's post-success hook, not by a route, and there is no
delete to undo a bad write with — so the bench goes at both places that
judge a bundle, before the write. It is also what refuses a hand save that
leaves the component without a call site. Non-blocking taken: the real name
is `overlay_drafts_dir`; the version table does **not** get the column
(nothing would read it); B2's target travels as its own `prep_result` key;
`/api/account/modules` keeps `variants` meaning library dims and answers
own-graph rows under a second key; and "host" is pinned to mean a model.

### Plan, round 2 → 3
Design review returned NO_PASS on round 2 with two blocking items, both
accepted. (1) `offers_component` is not 0028's mechanism — 0028 projects a
per-write fact unconditionally, and copying that shape would NULL this
column on every write that does not re-state it. It is now an explicit
parameter on `record_generation` (not passed = keep), the sticky rule is
named as its own rule, and the two implementations owe a shared
expectations table driven through both. (2) The consumer list was missing
contribute → PR and corpus admission, where nothing would have stopped a
probe host from being PR'd into `backend/arch/models/`; there is now a full
consumer table, contribute refuses a module record, and Agent Fix / refine
are refused until their prompts carry the target. Observations taken: the
slot lives in the host spec (the prompt side stores no copy), the version
trigger's INSERT list carries the column, and the two kinds of "my module"
row are distinguished by an explicit `kind`.

### Plan, round 1 → 2
Design review returned NO_PASS on round 1 with five blocking items; all five
are answered above: (1) "this record offers a module" is now declared on the
record, by the turn that writes it, and read by every consumer; (2) the
pointer with its missing revision and lifecycle rules is gone — the record is
the module; (3) B4's answer is keyed by the record's revision, because the
overlay path is stable across edits; (4) the host of an own module is its own
record's model by construction, and "components a spec opted into" stays with
`draft_components()` / `document.drafts`; (5) B5 adds no third overlay
directory kind and owes a loud refusal on a draft-name collision.
