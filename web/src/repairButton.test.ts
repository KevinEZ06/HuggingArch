import { describe, expect, it } from "vitest";
import { fixButton, noteSentWith, noteWasSpent, workOrderRead,
  type NothingToRepair,
         type RepairOffer, type WorkOrderRead } from "./repairButton";

const CAMPAIGN: RepairOffer = { kind: "campaign", why: "" };
const ONE_FIX: RepairOffer = { kind: "fix", why: "A re-check found errors in this spec." };
const NONE: RepairOffer = { kind: "", why: "The library spec qwen3-30b-a3b has replaced this record." };
const CLEAN: NothingToRepair = {
  status: "no_work_order",
  message: "Nothing names a defect in this spec yet. Run a review, or say what you want changed.",
};
const UNREAD: NothingToRepair = {
  status: "work_order_unread",
  message: "This site cannot read GitHub just now. Nothing else names a defect, so there is nothing to repair yet.",
};

const base = {
  state: "ready" as const,
  offer: CAMPAIGN,
  nothing: null as NothingToRepair,
  summary: "review: 1",
  note: "",
  busy: false,
};

describe("fixButton", () => {
  it("offers the campaign under its own name", () => {
    const b = fixButton(base);
    expect(b.show).toBe(true);
    expect(b.disabled).toBe(false);
    expect(b.label).toBe("Agent Fix & verify");
    expect(b.title).toContain("review: 1");
  });

  it("offers one fix run on a record that takes one, with the reason", () => {
    const b = fixButton({ ...base, offer: ONE_FIX });
    expect(b.label).toBe("Agent Fix");
    expect(b.title).toContain("A re-check found errors in this spec.");
  });

  it("offers nothing on a record the backend repairs no way", () => {
    expect(fixButton({ ...base, offer: NONE }).show).toBe(false);
  });

  it("waits, disabled, only while the read is in flight", () => {
    const b = fixButton({ ...base, offer: undefined, state: "loading" });
    expect(b.disabled).toBe(true);
    expect(b.title).toContain("Reading");
  });

  it("stays live when the read FAILED, and says the server will answer", () => {
    // The bug this is the gate for: the button was disabled on any unknown
    // offer, so a failed read left it spinning forever and the one repair
    // path was unreachable.
    const b = fixButton({ ...base, offer: undefined, state: "error" });
    expect(b.show).toBe(true);
    expect(b.disabled).toBe(false);
    expect(b.title).toContain("the server will answer");
  });

  it("needs a note when nothing names a defect, and says so in the backend's words", () => {
    const b = fixButton({ ...base, nothing: CLEAN, summary: "" });
    expect(b.disabled).toBe(true);
    expect(b.title).toBe(CLEAN!.message);
    expect(fixButton({ ...base, nothing: CLEAN, note: "  d_head is 128 " }).disabled).toBe(false);
    // and whitespace is not an instruction
    expect(fixButton({ ...base, nothing: CLEAN, note: "   " }).disabled).toBe(true);
  });

  it("does not ask for a note when the order is empty because something could not be read", () => {
    // "Could not be read" is not "nothing is wrong": the button stays live
    // without the owner having to invent an instruction, and the server
    // refuses with the sentence that says what was unreadable.
    const b = fixButton({ ...base, nothing: UNREAD, summary: "" });
    expect(b.disabled).toBe(false);
    expect(b.title).toBe(UNREAD!.message);
  });

  it("is disabled while a run of its own is going", () => {
    expect(fixButton({ ...base, busy: true }).disabled).toBe(true);
  });
});

describe("workOrderRead", () => {
  const ANSWERED = { items: [], repair: CAMPAIGN, unread: [], nothing_to_repair: CLEAN };

  it("keeps an answered record's facts while it is re-read", () => {
    const first = workOrderRead(undefined, ANSWERED);
    const again = workOrderRead(first, "loading");
    expect(again.state).toBe("ready");
    expect(again.nothing).toEqual(CLEAN);
  });

  it("a record that has never answered shows nothing while it loads", () => {
    const read = workOrderRead(undefined, "loading");
    expect(read.state).toBe("loading");
    expect(read.offer).toBeUndefined();
    expect(read.nothing).toBeNull();
  });

  it("a failed read drops the last read's answers, so the button comes back", () => {
    // The gate for the bug one state later than the one this module was
    // written for: the first read said "nothing names a defect", so the
    // button asked for a note; the re-read then failed. Keeping that stale
    // answer beside an error state left the button disabled for ever —
    // exactly the dead button the rule was supposed to end.
    const stale: WorkOrderRead = workOrderRead(undefined, ANSWERED);
    expect(fixButton({ ...base, state: stale.state, offer: stale.offer,
                       nothing: stale.nothing, summary: "" }).disabled).toBe(true);
    const failed = workOrderRead(stale, "failed");
    expect(failed.state).toBe("error");
    expect(failed.nothing).toBeNull();
    expect(failed.offer).toBeUndefined();
    expect(failed.items).toEqual([]);
    const b = fixButton({ ...base, state: failed.state, offer: failed.offer,
                          nothing: failed.nothing, summary: "" });
    expect(b.show).toBe(true);
    expect(b.disabled).toBe(false);
    expect(b.title).toContain("the server will answer");
  });
});

describe("when the note box may be emptied", () => {
  // The note is not stored anywhere: it lives in the box and in the work
  // order of the run it was sent with. Emptied when the run STARTS, it is
  // gone whenever that run ends before getting to it — and every one of
  // those endings tells the person to start the repair again.
  const ANSWERED = [{ type: "round", answers: [{ origin: "owner_note" }] }];

  it("a repair that never got to the note leaves it in the box", () => {
    expect(noteWasSpent([
      { type: "round", answers: [{ origin: "review" }] },
      { type: "step" },
      { type: "done" },
    ], "check rope_theta", "check rope_theta")).toBe(false);
    expect(noteWasSpent([], "check rope_theta", "check rope_theta")).toBe(false);
    expect(noteWasSpent(undefined, "check rope_theta", "check rope_theta"))
      .toBe(false);
  });

  it("an answer to the note spends it, whichever run reported it", () => {
    // a campaign reports its rounds' answers; one fix run reports its own
    expect(noteWasSpent(ANSWERED, "check rope_theta", "check rope_theta"))
      .toBe(true);
    expect(noteWasSpent([{ type: "answers", answers: [{ origin: "owner_note" }] }],
      "check rope_theta", " check rope_theta ")).toBe(true);
  });

  it("only a run this click started is given the note", () => {
    // `already_running` is an answer about a run that was going before the
    // box held this text: following it with the note in hand emptied the
    // box on somebody else's answer.
    expect(noteSentWith("started", "  check rope_theta  "))
      .toBe("check rope_theta");
    expect(noteSentWith("already_running", "check rope_theta")).toBe("");
    expect(noteSentWith(undefined, "check rope_theta")).toBe("");
  });

  it("only the note the run was given is spent by its answer", () => {
    // Nothing stores notes, so an answer says A note was answered and not
    // WHICH one. Two call sites turned that into a lost note: a repair that
    // was ALREADY RUNNING was never given what is in the box (nothing was
    // sent with this click), and a person who types a second note while the
    // first one's run is still going has not sent that one either.
    expect(noteWasSpent(ANSWERED, "", "check rope_theta")).toBe(false);
    expect(noteWasSpent(ANSWERED, "check rope_theta", "and check n_heads"))
      .toBe(false);
    expect(noteWasSpent(ANSWERED, "check rope_theta", undefined)).toBe(false);
  });
});
