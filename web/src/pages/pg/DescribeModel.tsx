// A model described in words: the agent writes it as the caller's own
// custom model (`/api/spec/describe`), the model editor loads it like any
// other, and the user refines it by further turns or by editing its files.
// The conversation is kept per model in this browser; the model itself is
// the caller's stored record.

import { useCallback, useEffect, useRef, useState, type ClipboardEvent } from "react";
import { ApiError } from "../../api";
import { Spinner, fmtElapsed } from "../../AgentJob";
import { alertError, confirmDialog } from "../../Dialog";
import { Markdown } from "../../Markdown";
import { fetchSpecJson, pollSpecJob, stopSpecJob, type VerdictChecks } from "../../specGen";

/** What a turn carries beside its words: a file read into base64, or a
 *  link the server fetches (the agent has no network). The server judges
 *  both by their bytes: images and text (a PDF is refused for now — only
 *  one of the agent CLIs can read one). */
export type Attachment =
  | { kind: "file"; name: string; size: number; data: string }
  | { kind: "url"; url: string };

const MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024;
const MAX_ATTACHMENTS = 6;

const attachmentLabel = (a: Attachment) => a.kind === "file" ? a.name : a.url;

/** The request fields a turn's attachments travel in. */
const attachmentFields = (items: Attachment[]) => ({
  files: items.flatMap((a) => a.kind === "file" ? [{ name: a.name, data: a.data }] : []),
  urls: items.flatMap((a) => a.kind === "url" ? [a.url] : []),
});

const readBase64 = (f: File) => new Promise<string>((resolve, reject) => {
  const r = new FileReader();
  r.onload = () => resolve(String(r.result).replace(/^data:[^,]*,/, ""));
  r.onerror = () => reject(r.error);
  r.readAsDataURL(f);
});

/** The attachments a turn's box holds: add files (picker or paste) and
 *  links, drop any. */
function AttachmentBar({ items, onChange, disabled }: {
  items: Attachment[]; onChange: (items: Attachment[]) => void; disabled?: boolean;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const [link, setLink] = useState<string | null>(null);
  const [err, setErr] = useState("");
  const full = items.length >= MAX_ATTACHMENTS;
  const addLink = () => {
    const url = (link || "").trim();
    if (!/^https?:\/\/\S+$/.test(url)) { setErr("A link starts with http:// or https://."); return; }
    onChange([...items, { kind: "url", url }]); setLink(null); setErr("");
  };
  return (
    <div className="space-y-1">
      {items.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {items.map((a, i) => (
            <span key={i} className="inline-flex items-center gap-1 max-w-full px-2 py-0.5 rounded-full bg-gray-100 text-xs text-gray-700">
              <span>{a.kind === "file" ? "📎" : "🔗"}</span>
              <span className="truncate max-w-[14rem]" title={attachmentLabel(a)}>{attachmentLabel(a)}</span>
              <button type="button" disabled={disabled} onClick={() => onChange(items.filter((_, j) => j !== i))}
                className="text-gray-400 hover:text-gray-700" title="Remove">×</button>
            </span>
          ))}
        </div>
      )}
      <div className="flex items-center gap-3 text-xs">
        <input ref={picker} type="file" multiple accept="image/png,image/jpeg,image/webp,image/gif,.txt,.md"
          className="hidden" onChange={async (e) => {
            const picked = Array.from(e.target.files || []);
            e.target.value = "";
            const added = await filesToAttachments(picked, items.length, setErr);
            if (added.length) onChange([...items, ...added]);
          }} />
        <button type="button" disabled={disabled || full} onClick={() => picker.current?.click()}
          className="text-gray-500 hover:text-gray-800 disabled:opacity-40">📎 Image / text</button>
        {link === null
          ? <button type="button" disabled={disabled || full} onClick={() => setLink("")}
              className="text-gray-500 hover:text-gray-800 disabled:opacity-40">🔗 Link</button>
          : <span className="flex items-center gap-1 flex-1">
              <input autoFocus value={link} onChange={(e) => setLink(e.target.value)} placeholder="https://…"
                onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); addLink(); } if (e.key === "Escape") setLink(null); }}
                className="flex-1 min-w-0 border border-gray-300 rounded px-2 py-0.5" />
              <button type="button" onClick={addLink} className="text-gray-700">Add</button>
              <button type="button" onClick={() => setLink(null)} className="text-gray-400">Cancel</button>
            </span>}
        {err && <span className="text-red-600">{err}</span>}
      </div>
    </div>
  );
}

/** Files as attachments, within the per-file size and per-turn count. */
async function filesToAttachments(files: File[], held: number, onErr: (e: string) => void): Promise<Attachment[]> {
  const out: Attachment[] = [];
  onErr("");
  for (const f of files) {
    if (held + out.length >= MAX_ATTACHMENTS) { onErr(`At most ${MAX_ATTACHMENTS} attachments.`); break; }
    if (f.size > MAX_ATTACHMENT_BYTES) { onErr(`${f.name} is larger than 10 MB.`); continue; }
    out.push({ kind: "file", name: f.name || "pasted-image.png", size: f.size, data: await readBase64(f) });
  }
  return out;
}

/** A paste carrying files (a screenshot) adds them as attachments. */
const pasteFiles = (e: ClipboardEvent, items: Attachment[], onChange: (items: Attachment[]) => void,
  onErr: (e: string) => void) => {
  const files = Array.from(e.clipboardData.files);
  if (!files.length) return;
  e.preventDefault();
  void filesToAttachments(files, items.length, onErr).then((added) => { if (added.length) onChange([...items, ...added]); });
};

type Turn = {
  /** What the user asked: the description on the first turn. */
  ask: string;
  /** What the turn carried beside its words (names and links only). */
  attached?: string[];
  /** The agent's own prose, in order. */
  said: string[];
  /** Tool calls and harness lines. */
  steps: string[];
  state: "running" | "ok" | "err";
  message?: string;
  /** What the turn's verdict judged (`validate`'s `checks`). */
  checks?: VerdictChecks;
  startedAt: number;
  endedAt?: number;
};

type Conversation = { description: string; base?: string; turns: Turn[] };

const KEY = "pg-describe:";
const loadConversation = (modelId: string): Conversation | null => {
  try { return JSON.parse(localStorage.getItem(KEY + modelId) || "null"); } catch { return null; }
};
const saveConversation = (modelId: string, c: Conversation) =>
  localStorage.setItem(KEY + modelId, JSON.stringify(c));

/** The agent's closing message: its last prose block. */
const lastWords = (t: Turn) => t.said[t.said.length - 1] ?? "";

function TurnView({ t, now, modelId }: { t: Turn; now: number; modelId: string | null }) {
  const [open, setOpen] = useState(false);
  const elapsed = (t.endedAt ?? now) - t.startedAt;
  return (
    <div className="space-y-2">
      <div className="ml-6 bg-gray-100 rounded-lg px-3 py-2 text-sm text-gray-800 whitespace-pre-wrap">
        {t.ask || (t.attached?.length ? "(attached files)" : "")}
        {t.attached?.length ? <div className="mt-1 text-xs text-gray-500">{t.attached.map((a) => <div key={a} className="truncate">📎 {a}</div>)}</div> : null}
      </div>
      <button type="button" onClick={() => setOpen(!open)}
        className="text-xs text-gray-400 hover:text-gray-600 flex items-center gap-1.5">
        {t.state === "running" && <Spinner />}
        <span>{open ? "▾" : "▸"} {t.steps.length} steps · {fmtElapsed(elapsed)}</span>
      </button>
      {open && (
        <pre className="text-[11px] leading-4 text-gray-500 bg-gray-50 border border-gray-100 rounded p-2 max-h-56 overflow-auto whitespace-pre-wrap">
          {t.steps.join("\n")}
        </pre>
      )}
      {lastWords(t) && <Markdown text={lastWords(t)} className="text-sm text-gray-800" />}
      {t.state === "ok" && t.checks && <ChecksView checks={t.checks} />}
      {t.state === "ok" && modelId && (
        <a href={`/inference.html#model=${encodeURIComponent(modelId)}`}
           className="text-xs text-gray-600 underline">Run inference on it →</a>
      )}
      {t.state === "err" && <div className="text-xs text-red-600 whitespace-pre-wrap">{t.message}</div>}
    </div>
  );
}

/** What the verdict that passed judged: the checks it ran (a turn ends
 *  well only when every gate among them passed), the ones it had no
 *  checkpoint for, and any that crashed and so judged nothing. */
function ChecksView({ checks }: { checks: VerdictChecks }) {
  const [open, setOpen] = useState(false);
  const crashed = new Set(checks.crashed ?? []);
  return (
    <div className="border border-gray-200 rounded-lg px-3 py-2 text-xs">
      <button type="button" onClick={() => setOpen(!open)} className="font-medium text-gray-800 text-left">
        <span className="text-green-600 mr-1.5">✓</span>Passed validation · {checks.ran.length} checks ran
        {checks.skipped.length > 0 && <span className="text-gray-400 font-normal"> · {checks.skipped.length} skipped (no checkpoint)</span>}
        {crashed.size > 0 && <span className="text-amber-700 font-normal"> · {crashed.size} crashed</span>}
        <span className="text-gray-400 ml-1">{open ? "▾" : "▸"}</span>
      </button>
      {open && (
        <ul className="mt-1 space-y-0.5">
          {checks.ran.map((c) => crashed.has(c)
            ? <li key={c} className="text-amber-700"><span className="mr-1.5">!</span>{c} — crashed, judged nothing</li>
            : <li key={c}><span className="text-gray-400 mr-1.5">•</span>{c}</li>)}
          {checks.skipped.map((c) => <li key={c} className="text-gray-400"><span className="mr-1.5">–</span>{c} — skipped, no checkpoint</li>)}
        </ul>
      )}
    </div>
  );
}

function FilesTab({ modelId, reload, onSaved }: { modelId: string; reload: number; onSaved: () => void }) {
  const [spec, setSpec] = useState("");
  const [config, setConfig] = useState("");
  const [loaded, setLoaded] = useState({ spec: "", config: "", revision: null as number | null });
  const [errors, setErrors] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  const name = modelId.replace(/^custom:/, "");

  useEffect(() => {
    let dead = false;
    void (async () => {
      try {
        const d = await fetchSpecJson<{ spec_yaml: string; config: Record<string, unknown>; revision?: number }>(
          `/api/spec/describe/files?name=${encodeURIComponent(name)}`);
        if (dead) return;
        const c = JSON.stringify(d.config, null, 2);
        setSpec(d.spec_yaml); setConfig(c); setErrors([]); setNote("");
        setLoaded({ spec: d.spec_yaml, config: c, revision: d.revision ?? null });
      } catch (e) { if (!dead) setNote(e instanceof Error ? e.message : String(e)); }
    })();
    return () => { dead = true; };
  }, [name, reload]);

  const dirty = spec !== loaded.spec || config !== loaded.config;
  const save = async () => {
    let parsed: unknown;
    try { parsed = JSON.parse(config); } catch (e) {
      setErrors([`config.json is not valid JSON: ${e instanceof Error ? e.message : String(e)}`]); return;
    }
    setBusy(true); setErrors([]); setNote("Validating…");
    try {
      const r = await fetchSpecJson<{ success: boolean; errors?: string[]; message?: string }>(
        "/api/spec/describe/save", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, spec_yaml: spec, config: parsed, revision: loaded.revision }) });
      if (r.success) {
        setNote("Saved — re-analysing."); onSaved();
      } else {
        setErrors(r.errors?.length ? r.errors : [r.message || "Not saved."]); setNote("Not saved — the stored model stands.");
      }
    } catch (e) {
      setErrors([e instanceof Error ? e.message : String(e)]); setNote("");
    } finally { setBusy(false); }
  };

  const box = "w-full font-mono text-[11px] leading-4 border border-gray-200 rounded-lg p-2 bg-gray-50";
  return (
    <div className="space-y-2 text-sm">
      <label className="block text-xs font-medium text-gray-600">config.json{config !== loaded.config && " ●"}</label>
      <textarea className={`${box} h-40`} value={config} onChange={(e) => setConfig(e.target.value)} spellCheck={false} />
      <label className="block text-xs font-medium text-gray-600">spec.yaml{spec !== loaded.spec && " ●"}</label>
      <textarea className={`${box} h-72`} value={spec} onChange={(e) => setSpec(e.target.value)} spellCheck={false} />
      {errors.length > 0 && (
        <div className="border border-red-200 bg-red-50 rounded-lg p-2 text-xs text-gray-800 space-y-1 max-h-40 overflow-auto">
          <div className="font-medium text-red-700">{errors.length} problem{errors.length > 1 ? "s" : ""}</div>
          {errors.map((e, i) => <div key={i} className="whitespace-pre-wrap">{e}</div>)}
        </div>
      )}
      <div className="flex items-center gap-2">
        <button type="button" disabled={!dirty || busy} onClick={() => void save()}
          className="px-3 py-1.5 bg-gray-800 text-white rounded-lg text-xs disabled:opacity-40">Save &amp; re-analyse</button>
        <button type="button" disabled={!dirty || busy} onClick={() => { setSpec(loaded.spec); setConfig(loaded.config); setErrors([]); setNote(""); }}
          className="px-3 py-1.5 border border-gray-300 rounded-lg text-xs text-gray-700 disabled:opacity-40">Revert</button>
        <span className="text-xs text-gray-500">{note}</span>
      </div>
    </div>
  );
}

type Change = { kind: "describe" | "ask" | "edit" | "restore"; text?: string; attached?: string[]; version?: number };
type VersionRow = { id: number; created_at: string; change?: Change | null };
type VersionDetail = VersionRow & { diff: string };

/** What wrote a version, in a line. */
function changeLine(c?: Change | null): string {
  if (!c) return "Agent run or fix (no request recorded)";
  const attached = c.attached?.length ? ` · 📎 ${c.attached.length}` : "";
  if (c.kind === "describe") return `Described: ${c.text ?? ""}${attached}`;
  if (c.kind === "ask") return `Asked: ${c.text ?? ""}${attached}`;
  if (c.kind === "edit") return "Edited by hand";
  return `Restored version ${c.version}`;
}

function DiffView({ diff }: { diff: string }) {
  if (!diff) return <p className="text-xs text-gray-400">No change to the spec or the config.</p>;
  return (
    <pre className="text-[11px] leading-4 font-mono bg-gray-50 border border-gray-100 rounded p-2 max-h-80 overflow-auto">
      {diff.split("\n").map((line, i) => (
        <div key={i} className={line.startsWith("+") && !line.startsWith("+++") ? "bg-green-50 text-green-800"
          : line.startsWith("-") && !line.startsWith("---") ? "bg-red-50 text-red-800"
          : line.startsWith("@@") ? "text-blue-600" : "text-gray-600"}>{line || " "}</div>
      ))}
    </pre>
  );
}

/** The model's versions, newest first: each one's diff against the one
 *  before it, and restoring it (validated, and kept as a new version). */
function HistoryTab({ modelId, reload, onRestored }: { modelId: string; reload: number; onRestored: () => void }) {
  const name = modelId.replace(/^custom:/, "");
  const [rows, setRows] = useState<VersionRow[] | null>(null);
  const [open, setOpen] = useState<VersionDetail | null>(null);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");

  useEffect(() => {
    let dead = false;
    fetchSpecJson<{ versions: VersionRow[] }>(`/api/spec/describe/versions?name=${encodeURIComponent(name)}`)
      .then((d) => { if (!dead) setRows(d.versions); })
      .catch((e) => { if (!dead) setNote(e instanceof Error ? e.message : String(e)); });
    return () => { dead = true; };
  }, [name, reload]);

  const show = async (id: number) => {
    if (open?.id === id) { setOpen(null); return; }
    const d = await fetchSpecJson<VersionDetail>(`/api/spec/describe/versions?name=${encodeURIComponent(name)}&id=${id}`);
    setOpen(d);
  };
  const restore = async (id: number) => {
    if (!await confirmDialog({ title: `Restore version ${id}?`, confirmLabel: "Restore",
      message: "It is validated first, then becomes the model. The model as it is now stays in the history." })) return;
    setBusy(true); setNote("Validating…");
    try {
      const r = await fetchSpecJson<{ success: boolean; errors?: string[]; message?: string }>("/api/spec/describe/restore", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, version_id: id }) });
      if (r.success) { setNote(`Restored version ${id} — re-analysing.`); onRestored(); }
      else setNote(`Not restored: ${r.errors?.join("\n") || r.message || "validation failed"}`);
    } catch (e) {
      await alertError(e); setNote("");
    } finally { setBusy(false); }
  };

  if (!rows) return <p className="text-sm text-gray-400">{note || "Loading…"}</p>;
  if (!rows.length) return <p className="text-sm text-gray-400">No versions kept yet — the next change keeps one.</p>;
  return (
    <div className="space-y-2 text-sm">
      {note && <div className="text-xs text-gray-600 whitespace-pre-wrap">{note}</div>}
      {rows.map((v, i) => (
        <div key={v.id} className="border border-gray-200 rounded-lg px-3 py-2">
          <div className="flex items-center gap-2 text-xs">
            <span className="font-mono font-semibold text-gray-900">v{v.id}</span>
            {i === 0 && <span className="px-1.5 rounded bg-gray-800 text-white">current</span>}
            <span className="text-gray-400">{new Date(v.created_at).toLocaleString()}</span>
            <span className="ml-auto flex gap-3">
              <button type="button" onClick={() => void show(v.id).catch(alertError)} className="text-gray-600 hover:text-gray-900">
                {open?.id === v.id ? "Hide diff" : "Diff"}</button>
              {i > 0 && <button type="button" disabled={busy} onClick={() => void restore(v.id)}
                className="text-gray-600 hover:text-gray-900 disabled:opacity-40">Restore</button>}
            </span>
          </div>
          <div className="mt-1 text-xs text-gray-700 line-clamp-2" title={changeLine(v.change)}>{changeLine(v.change)}</div>
          {open?.id === v.id && <div className="mt-2"><DiffView diff={open.diff} /></div>}
        </div>
      ))}
    </div>
  );
}

/** A first turn the source card asks for. */
export type FirstTurn = { name: string; description: string; base?: string; attachments: Attachment[]; seq: number };

/** The agent drawer. `modelId`: the described model on screen, null before
 *  the first turn. `pendingEdits`: the editor's unsaved swaps and dim
 *  changes, as words the next turn carries. */
export function DescribeDrawer({ modelId, firstTurn, pendingEdits, openTab, openSeq = 0,
  collapsed = false, onModel, onRunning, onOpen, onClose }: {
  modelId: string | null;
  /** A first turn the source card started: name, description, base. */
  firstTurn: FirstTurn | null;
  pendingEdits: string;
  /** Which tab the page asked for, and when (`openSeq` rises each ask, so
      asking for the tab the reader has since left still opens it). */
  openTab?: "chat" | "files" | "history";
  openSeq?: number;
  /** Shown as a one-line bar instead of the panel: the page closed the
      drawer while a turn is running, and this stays MOUNTED so the turn
      keeps being watched and can still be stopped. */
  collapsed?: boolean;
  onModel: (modelId: string) => void;
  /** Whether a turn is running, for the page to keep this mounted. */
  onRunning?: (running: boolean) => void;
  onOpen?: () => void;
  onClose: () => void;
}) {
  const [conv, setConv] = useState<Conversation | null>(null);
  const [tab, setTab] = useState<"chat" | "files" | "history">("chat");
  const [message, setMessage] = useState("");
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [attachErr, setAttachErr] = useState("");
  const [now, setNow] = useState(Date.now());
  const [filesReload, setFilesReload] = useState(0);
  const stopped = useRef(false);
  // The model the LIVE turn writes — not necessarily the one on screen. A
  // stored conversation can still say "running" after a tab died; that is
  // history, not something this component can stop.
  const [liveRun, setLiveRun] = useState<string | null>(null);
  // the model the drawer shows: a turn on another model keeps writing its
  // own conversation, and stops drawing into this one
  const shown = useRef<string | null>(modelId);
  const running = liveRun !== null;

  useEffect(() => {
    shown.current = modelId;
    setConv(modelId ? loadConversation(modelId) : null);
  }, [modelId]);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [running]);
  useEffect(() => { onRunning?.(running); }, [running, onRunning]);
  useEffect(() => { if (openSeq && openTab) setTab(openTab); }, [openSeq, openTab]);

  const runTurn = useCallback(async (id: string, base: Conversation, ask: string, attached: Attachment[],
    body: Record<string, unknown>) => {
    const turn: Turn = { ask, attached: attached.map(attachmentLabel), said: [], steps: [], state: "running", startedAt: Date.now() };
    let c: Conversation = { ...base, turns: [...base.turns, turn] };
    const put = (t: Turn) => {
      c = { ...c, turns: [...c.turns.slice(0, -1), t] };
      saveConversation(id, c);
      if (shown.current === id) setConv(c);
    };
    put(turn);
    let t = turn;
    try {
      const start = await fetchSpecJson<{ status?: string; message?: string }>("/api/spec/describe", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...body, ...attachmentFields(attached) }) });
      if (start.status !== "started") {
        put({ ...t, state: "err", message: start.message || `Not started (${start.status}).`, endedAt: Date.now() });
        setLiveRun(null);
        return;
      }
      stopped.current = false;
      setLiveRun(id);
      const result = await pollSpecJob(id, {
        authed: true, kind: "generate", stopped: () => stopped.current,
        onLog: (line, author) => {
          t = author === "agent" ? { ...t, said: [...t.said, line] } : { ...t, steps: [...t.steps, line] };
          put(t);
        },
      });
      put({ ...t, state: result.success ? "ok" : "err",
        message: stopped.current ? "Stopped — the model was not changed." : result.message,
        checks: result.checks, endedAt: Date.now() });
      setLiveRun(null);
      if (result.success) { setFilesReload((n) => n + 1); onModel(id); }
    } catch (e) {
      const msg = e instanceof ApiError ? e.message : e instanceof Error ? e.message : String(e);
      put({ ...t, state: "err", message: msg, endedAt: Date.now() });
      setLiveRun(null);
    }
  }, [onModel]);

  // a first turn the source card asked for
  const startedSeq = useRef(0);
  useEffect(() => {
    if (!firstTurn || firstTurn.seq === startedSeq.current) return;
    startedSeq.current = firstTurn.seq;
    const id = `custom:${firstTurn.name}`;
    const c: Conversation = { description: firstTurn.description, base: firstTurn.base, turns: [] };
    shown.current = id; setConv(c); setTab("chat");
    void runTurn(id, c, firstTurn.description, firstTurn.attachments, {
      name: firstTurn.name, description: firstTurn.description,
      base_model_id: firstTurn.base || null });
  }, [firstTurn, runTurn]);

  const send = () => {
    if (!modelId || !(message.trim() || attachments.length)) return;
    const words = message.trim();
    const ask = pendingEdits ? `${words}\n\nAlso apply my edits in the editor: ${pendingEdits}`.trim() : words;
    // the description and base are the stored model's (the server reads
    // them from its record); this browser keeps only the conversation
    const base = loadConversation(modelId) ?? { description: "", turns: [] };
    const attached = attachments;
    setMessage(""); setAttachments([]);
    void runTurn(modelId, base, ask, attached, { name: modelId.replace(/^custom:/, ""), message: ask });
  };
  // Stop the run itself, not only the watching: a stopped turn writes nothing.
  const stop = () => {
    if (!liveRun) return;
    stopped.current = true;
    void stopSpecJob(liveRun, true, "generate").catch(alertError);
  };

  // Closed while a turn runs: the panel is gone, the watching is not. A page
  // that unmounted this would leave the turn "running" in the browser for
  // ever (nothing reads the job again) and take Stop away with the panel.
  if (collapsed) {
    return (
      <div id="pg-describe-bar"
        className="fixed bottom-4 right-4 z-30 card px-3 py-2 flex items-center gap-3 text-sm shadow-lg">
        <span className="text-gray-700">
          {running ? <>Agent is writing <span className="font-mono">{liveRun}</span>…</> : "Agent"}
        </span>
        {running && <button type="button" onClick={stop}
          className="text-xs px-2 py-0.5 rounded border border-red-200 text-red-600 hover:bg-red-50">■ Stop</button>}
        <button type="button" onClick={onOpen} className="text-xs text-gray-600 underline">Open</button>
      </div>
    );
  }

  return (
    <aside id="pg-describe-drawer" className="card flex flex-col min-h-[32rem] max-h-[calc(100vh-6rem)] sticky top-4">
      <div className="px-4 py-3 border-b border-gray-100 flex items-center gap-3 text-sm">
        <span className="font-semibold text-gray-900">Agent</span>
        {(["chat", "files", "history"] as const).map((k) => (
          <button key={k} type="button" disabled={k !== "chat" && !modelId} onClick={() => setTab(k)}
            className={`text-xs ${tab === k ? "text-gray-900 font-medium" : "text-gray-400 hover:text-gray-700"} disabled:opacity-40`}>
            {k === "chat" ? "Conversation" : k === "files" ? "Files" : "History"}
          </button>
        ))}
        {running && <button type="button" onClick={stop}
          className="ml-auto text-xs px-2 py-0.5 rounded border border-red-200 text-red-600 hover:bg-red-50">■ Stop</button>}
        <button type="button" onClick={onClose} title="Close" className={`${running ? "" : "ml-auto"} text-gray-400 hover:text-gray-700`}>×</button>
      </div>
      <div className="flex-1 overflow-auto p-4 space-y-4">
        {tab === "files" && modelId
          ? <FilesTab modelId={modelId} reload={filesReload} onSaved={() => { setFilesReload((n) => n + 1); onModel(modelId); }} />
          : tab === "history" && modelId
          ? <HistoryTab modelId={modelId} reload={filesReload} onRestored={() => { setFilesReload((n) => n + 1); onModel(modelId); }} />
          : conv?.turns.length
            ? conv.turns.map((t, i) => <TurnView key={i} t={t} now={now} modelId={modelId} />)
            : <p className="text-sm text-gray-400">Describe a model in the box on the left to start.</p>}
      </div>
      {tab === "chat" && modelId && (
        <div className="p-3 border-t border-gray-100 space-y-2">
          {pendingEdits && (
            <div className="text-xs text-blue-700 bg-blue-50 border border-blue-200 rounded px-2 py-1">
              Your unsaved editor changes ({pendingEdits}) will be sent with the message.
            </div>
          )}
          <div className="flex gap-2 items-end">
            <textarea value={message} onChange={(e) => setMessage(e.target.value)} disabled={running} rows={3}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }}
              onPaste={(e) => pasteFiles(e, attachments, setAttachments, setAttachErr)}
              placeholder="Ask for a change… (Shift+Enter for a new line; paste a screenshot to attach it)"
              className="flex-1 text-sm border border-gray-300 rounded-lg px-3 py-2 resize-y" />
            <button type="button" onClick={send} disabled={running || !(message.trim() || attachments.length)}
              className="px-3 py-2 bg-gray-800 text-white rounded-lg text-sm disabled:opacity-40">Send</button>
          </div>
          <AttachmentBar items={attachments} onChange={setAttachments} disabled={running} />
          {attachErr && <div className="text-xs text-red-600">{attachErr}</div>}
        </div>
      )}
    </aside>
  );
}

/** The source card's "Describe in words" form. */
export function DescribeForm({ models, signedIn, busy, onStart }: {
  models: string[];
  signedIn: boolean;
  busy: boolean;
  onStart: (name: string, description: string, base: string | undefined, attachments: Attachment[]) => void;
}) {
  const [description, setDescription] = useState("");
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [attachErr, setAttachErr] = useState("");
  const [name, setName] = useState("");
  const [base, setBase] = useState("");
  const examples = [
    "Llama-3-8B but with MLA attention (kv_lora 512)",
    "Qwen3-30B-A3B with 256 experts, top-8",
    "a 7B hybrid: 3 linear-attention layers to 1 GQA layer",
  ];
  const nameOk = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(name);
  if (!signedIn) {
    return <p className="text-sm text-gray-600">Sign in to describe a model — the agent runs on your own API key (account settings).</p>;
  }
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[1fr_16rem] gap-4">
      <div>
        <label className="block text-sm font-medium text-gray-700 mb-1">Describe the model</label>
        <textarea id="pg-describe-text" value={description} onChange={(e) => setDescription(e.target.value)}
          onPaste={(e) => pasteFiles(e, attachments, setAttachments, setAttachErr)}
          className="w-full h-24 text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white"
          placeholder="e.g. a 48-layer MoE, hidden 4096, MLA attention with kv_lora 512, 128 experts top-8, every 4th layer full attention and the rest sliding window 4096, FP8 weights — or attach a diagram / a page of the paper below" />
        <AttachmentBar items={attachments} onChange={setAttachments} />
        {attachErr && <div className="text-xs text-red-600">{attachErr}</div>}
        <div className="flex flex-wrap gap-2 mt-2 text-xs">
          <span className="text-gray-400">Try:</span>
          {examples.map((x) => (
            <button key={x} type="button" onClick={() => setDescription(x)}
              className="px-2 py-0.5 rounded-full bg-gray-100 text-gray-600 hover:bg-gray-200">{x}</button>
          ))}
        </div>
      </div>
      <div className="space-y-3">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Name</label>
          <div className="flex items-center border border-gray-300 rounded-lg bg-white text-sm">
            <span className="pl-3 text-gray-400 font-mono">custom:</span>
            <input id="pg-describe-name" value={name} onChange={(e) => setName(e.target.value)}
              className="flex-1 min-w-0 px-1 py-2 font-mono outline-none rounded-r-lg" placeholder="my-model" />
          </div>
        </div>
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Start from <span className="text-gray-400 font-normal">(optional)</span></label>
          <input list="pg-describe-models" value={base} onChange={(e) => setBase(e.target.value)} placeholder="none — compose from the library"
            className="w-full text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white" />
          <datalist id="pg-describe-models">{models.map((m) => <option key={m} value={m} />)}</datalist>
        </div>
        <button id="pg-describe-start" type="button" disabled={busy || !nameOk || !(description.trim() || attachments.length)}
          onClick={() => { onStart(name.trim(), description.trim(), base.trim() || undefined, attachments); setAttachments([]); }}
          className="px-4 py-2 bg-gray-700 hover:bg-gray-800 text-white rounded-lg text-sm font-medium disabled:opacity-40">
          {busy ? "Generating…" : "Generate"}
        </button>
      </div>
    </div>
  );
}

/** The caller's described models, plus whether the list is known. */
export type MyModels = { models: string[]; unread: boolean; why: string };

/**
 * The caller's described models, for the "My models" source.
 *
 * An empty list is a sentence ("you have none"), so a read that failed keeps
 * the last known list and says it failed. The route answers an outage with a
 * 503 whose sentence the hook carries; it must not turn that into an empty
 * list, which would invite a person to describe a model they already have.
 */
export function useMyModels(
    signedIn: boolean, reload: number,
): MyModels {
  const [state, setState] = useState<MyModels>(
    { models: [], unread: false, why: "" });
  useEffect(() => {
    if (!signedIn) { setState({ models: [], unread: false, why: "" }); return; }
    let dead = false;
    const unread = (why: string) => {
      if (!dead) setState((prev) => ({ ...prev, unread: true, why }));
    };
    fetchSpecJson<{ models?: { model_id: string }[]; message?: string }>(
      "/api/spec/describe/mine")
      .then((d) => {
        if (dead) return;
        // The server wrote the sentence (`routes/spec.records_unavailable`);
        // repeating it here would be a second author for it, and the two
        // would drift the first time one of them learned something — such
        // as whose move it is when no store is configured.
        if (Array.isArray(d.models)) {
          setState({ models: d.models.map((m) => m.model_id),
                     unread: false, why: "" });
        }
        else unread(d.message || "");
      })
      .catch((e: unknown) => unread(e instanceof Error ? e.message : ""));
    return () => { dead = true; };
  }, [signedIn, reload]);
  return state;
}

/** One module of the caller's own: the component its record offers, and the
    host model that record IS. */
export type MyModule = { component: string; host_model_id: string };
export type MyModules = { modules: MyModule[]; unread: boolean };

/** The caller's own-graph modules, for the "My models" source.
 *
 *  A module record is deliberately not among `useMyModels`
 *  (`/api/spec/describe/mine` leaves it out: what it holds is a component
 *  plus a host, and `/api/account/modules` is the one producer of "which
 *  modules are mine, and at which host"). Reading that producer here is
 *  what makes a module of mine reachable from the editor: it is changed by
 *  asking the agent about its HOST, which is the model its record is.
 */
export function useMyModules(
    signedIn: boolean, reload: number,
): MyModules {
  const [state, setState] = useState<MyModules>({ modules: [], unread: false });
  useEffect(() => {
    if (!signedIn) { setState({ modules: [], unread: false }); return; }
    let dead = false;
    fetchSpecJson<{ own?: MyModule[] }>("/api/account/modules")
      .then((d) => {
        if (!dead) setState({ modules: d.own ?? [], unread: false });
      })
      .catch(() => {
        // Keep the last known list: "could not ask" is not "you have none",
        // and the panel decides ownership from this list.
        if (!dead) setState((prev) => ({ ...prev, unread: true }));
      });
    return () => { dead = true; };
  }, [signedIn, reload]);
  return state;
}
