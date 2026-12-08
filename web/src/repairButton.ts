// What the Agent Fix button does, as one function over what the backend
// answered — not as conditions spread through the drawer's JSX.
//
// Every fact here comes from `/api/account/generations/{id}/work-order`:
// which repair the record takes (`repair`), what the fix would work from
// (`items`), and — when nothing names a defect — the answer `/fix` itself
// would give (`nothing_to_repair`). The page used to decide the last one
// for itself ("no items and nothing unread"), so what counts as an empty
// work order was written twice, in two wordings, and the two could drift
// without anything failing.
//
// It is a function, and exported, so the rule has somewhere to be tested:
// the bug this replaced was a disabled button that never came back, and a
// rule living in a ternary inside a 2000-line component had no gate.

export type RepairKind = "campaign" | "fix" | "";

/** What repairing this record means, as the backend composed it. */
export type RepairOffer = { kind: RepairKind; why: string };

/** Whether `/work-order` has answered for this record yet. */
export type WorkOrderState = "loading" | "ready" | "error";

/**
 * The refusal `/fix` would answer when the order names nothing: `status`
 * `"no_work_order"` (the spec is clean, and the owner's own note is the one
 * thing that would change that) or `"work_order_unread"` (something could
 * not be read, so nothing can be said about the spec). `null` when the
 * order names something.
 */
export type NothingToRepair = { status: string; message: string } | null;

/** The producers the backend resolves an order from (`work_order.Origin`). */
export type WorkOrderOrigin =
  "load_refusal" | "recheck" | "review" | "pr_feedback" | "owner_note";

/** One producer's entry in a record's order, as `/work-order` sends it. */
export type WorkOrderRow = {
  origin: WorkOrderOrigin;
  framing: "refusal" | "audited" | "claim";
  count: number;
  items: { text: string; where?: string; who?: string }[];
};

/** What `/work-order` answered, verbatim. */
export type WorkOrderPayload = {
  items?: WorkOrderRow[];
  repair?: RepairOffer;
  unread?: string[];
  nothing_to_repair?: NothingToRepair;
};

/** Everything one read of `/work-order` said about one record. */
export type WorkOrderRead = {
  state: WorkOrderState;
  items: WorkOrderRow[];
  offer?: RepairOffer;
  /** Producers the backend could not read, in its words. */
  unread: string[];
  nothing: NothingToRepair;
};

/**
 * What the page knows about a record after a read starts, answers or fails
 * — all of it from that read, so there is no way to hold half of one read's
 * answers beside half of another's.
 *
 * A read that FAILED says nothing about the record: its facts go back to
 * unknown, and the button falls back to "ask the server". Keeping the last
 * read's answers next to a failed state is how a stale "nothing names a
 * defect in this spec" kept the button disabled after a re-read failed —
 * the same dead button this module was written for, one state later.
 */
export function workOrderRead(
  prev: WorkOrderRead | undefined,
  got: WorkOrderPayload | "loading" | "failed",
): WorkOrderRead {
  const unknown: WorkOrderRead = { state: "error", items: [], unread: [], nothing: null };
  if (got === "failed") return unknown;
  if (got === "loading") {
    // An answered record keeps what it says while it is re-read (no flicker
    // on a reload, and the same object so nothing re-renders for it); one
    // that has never answered has nothing to show.
    return prev?.state === "ready" ? prev : { ...unknown, state: "loading" };
  }
  return {
    state: "ready",
    items: got.items || [],
    offer: got.repair,
    unread: got.unread || [],
    nothing: got.nothing_to_repair ?? null,
  };
}

export type FixButton = {
  /** Whether to offer the button at all. */
  show: boolean;
  disabled: boolean;
  label: string;
  title: string;
};

export function fixButton(read: {
  state: WorkOrderState;
  offer?: RepairOffer;
  nothing: NothingToRepair;
  /** The work order in words, for the title ("review: 1, pr feedback: 2"). */
  summary: string;
  /** What the owner has typed into the note box, as typed. */
  note: string;
  /** A fix or repair is already running on this record. */
  busy: boolean;
}): FixButton {
  const { state, offer, nothing, summary, note, busy } = read;
  // A record the backend offers no repair on gets no button; an offer that
  // has not arrived still does, because the server then refuses in its own
  // words — better than the page hiding the one repair path on a guess.
  const show = !offer || offer.kind !== "";
  // "Not arrived yet" is only true while the read is in flight. A read that
  // FAILED is not a read still running: disabling on it left the button
  // behind a spinner that never stopped.
  const coming = !offer && state === "loading";
  // Nothing names a defect, so the only item there could be is the owner's
  // own note — and that is the backend's answer, not a count the page adds
  // up. (An order that is empty because something could not be READ is a
  // different answer: the button stays live and the server says so.)
  const needsNote = nothing?.status === "no_work_order";
  const label = offer && offer.kind !== "fix" ? "Agent Fix & verify" : "Agent Fix";
  const title = coming
    ? "Reading this spec's work order…"
    : !offer
    ? "Run Agent Fix — this page could not read what it would repair, so the server will answer."
    : nothing
    ? nothing.message
    : `Repair what this spec's work order names${summary ? ` (${summary})` : ""}${
        offer.kind === "campaign"
          ? ": an agent fixes it, a review verifies it, and it goes again while that keeps making progress."
          : `. ${offer.why}`
      }`;
  return {
    show,
    disabled: busy || coming || (needsNote && !note.trim()),
    label,
    title,
  };
}

/** One run's events, as much of them as this rule reads. */
export type RunEvent = {
  type?: string;
  /** What the run answered: one shape, whether it is a single fix run's
   * `answers` event or a round of a campaign (`campaign.Round.event`). */
  answers?: { origin?: string }[];
};

/**
 * Whether a finished run answered the owner's own note — the one thing that
 * decides when the note box may be emptied.
 *
 * The note is not stored anywhere: it lives in this box and in the work
 * order of the run it was sent with (`work_order.Origin.OWNER_NOTE`). So
 * clearing it when a run STARTS loses it whenever that run ends without
 * getting to it — a campaign out of rounds, out of allowance, stopped, or
 * refused a key — and every one of those endings tells the person to start
 * the repair again, which would then run without the thing they asked for.
 * A run that did answer it reports that answer (`answers` events, and a
 * campaign's rounds carry theirs), so the box is emptied on the answer and
 * not on the attempt.
 */
function anyNoteWasAnswered(events: RunEvent[] | undefined): boolean {
  return (events || []).some((e) =>
    (e.answers || []).some((a) => a?.origin === "owner_note"));
}

/**
 * Whether the note THIS run was given has been answered, so the box may be
 * emptied.
 *
 * An answer says a note was answered; it does not say WHICH note, because
 * nothing stores notes and so nothing gives one an identity. What this page
 * does know is the text it sent, and the text still in the box. So the two
 * are the identity: the box is emptied only when the run that was given
 * that text answers it and the person has not typed something else since.
 * `sent` is empty for a run this click did not send a note to — a repair
 * that was already running was never given what is in the box now, and
 * reading "a note was answered" off it threw away an unsent note.
 */
/**
 * The note a repair run was given, which is what the box may later be
 * emptied on (`noteWasSpent`).
 *
 * Only a run THIS click started was given it: `already_running` is an
 * answer about a run that was going before the box held this text, and
 * following that run with the note in hand emptied the box on somebody
 * else's answer. Nothing was sent, so nothing is spent. The same is true of
 * a page that reloads mid-run and picks the run back up — it has no note to
 * spend, so the box keeps what is in it.
 */
export function noteSentWith(status: string | undefined,
                             note: string): string {
  return status === "started" ? note.trim() : "";
}

export function noteWasSpent(events: RunEvent[] | undefined, sent: string,
                             inBox: string | undefined): boolean {
  return !!sent && (inBox || "").trim() === sent
    && anyNoteWasAnswered(events);
}
