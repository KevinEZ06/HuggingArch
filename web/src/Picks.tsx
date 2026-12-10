/** The control row every section of this app picks with: one shell worn by
 *  a control that holds several values (`MultiPick`) and by one that holds
 *  exactly one (`OnePick`), the popover they hang (`PickPopover`), and the
 *  row that lays them out (`PICK_ROW`). Here rather than in a page because
 *  the Scaling panel and the Gallery pick the same things (cards, contexts,
 *  draft widths) and a second implementation of a multi-select would drift
 *  from this one — the row's manners (held values as text, Escape, the
 *  arrows walking the rows, the panel flipping at the viewport's edge) are
 *  the part a reader learns once. */
import {
  useEffect, useRef, useState,
  type ChangeEvent, type KeyboardEvent as ReactKeyboardEvent, type ReactNode,
} from "react";

/** The one shell every control of these sections wears: a LINE OF TEXT —
 *  the control's name in grey, its value in near-black, one caret — with
 *  no box of its own, whether the control holds several values
 *  (`MultiPick`) or exactly one (`OnePick`). Five boxed controls read as a
 *  form to fill in; the same five as text read as a toolbar, and what a
 *  reader looks for (the values) is what carries the ink. The row's hairline
 *  dividers do the separating a border used to. */
export const PICK_SHELL = "group inline-flex items-center gap-1 h-7 min-w-0 rounded"
  + " transition-colors";
export const PICK_QUIET = "";
/** The trigger of a control that holds something: its value in amber, the
 *  only tint in the row, so what is held is what stands out. */
export const PICK_HELD = "";
/** Open: a wash of grey behind the words (the ring is the padding a
 *  borderless control has none of), and the caret turned over. */
export const PICK_OPEN = "bg-gray-50 ring-4 ring-gray-50";
export const PICK_CAPTION = "text-xs text-gray-400 leading-none whitespace-nowrap";
export const PICK_VALUE = "flex items-center gap-1 min-w-0 text-xs leading-tight font-medium"
  + " text-gray-900 group-hover:underline underline-offset-4 decoration-gray-300";
/** A row of these controls: they wrap, a hairline stands between two of
 *  them, and a popover hangs below one. */
export const PICK_ROW = "flex items-center gap-x-3 gap-y-1 flex-wrap"
  + " [&>*+*]:border-l [&>*+*]:border-gray-200 [&>*+*]:pl-3";
/** The box these controls wear in a row that is NOT a toolbar — a form
 *  row of native selects and number inputs (the Gallery's filters). The
 *  text form above reads as a toolbar only among its own kind; dropped
 *  alone among boxed inputs it reads as a caption that lost its box. One
 *  declaration, so a page does not write a box of its own and contradict
 *  `PICK_SHELL` at the call site. */
export const PICK_BOXED = "inline-flex items-center h-[34px] max-w-full px-3"
  + " border border-gray-300 rounded-lg bg-white";
/** The row's segmented switch (one of a few forms / modes), at the pickers'
 *  height: one choice at a time, so it is buttons and not a dropdown. */
export const SEGMENTED = "inline-flex items-center h-7 rounded-lg border border-gray-200 bg-gray-50 p-0.5 text-xs";
export const SEGMENT = "px-2.5 py-1 rounded-md transition-colors ";

/** The caret every control of the row shows (the native select's own is
 *  turned off, so one shape points one way). */
export function Caret({ up = false }: { up?: boolean }) {
  return (
    <svg className={`w-3 h-3 shrink-0 text-gray-300 group-hover:text-gray-500 transition-transform ${up ? "rotate-180" : ""}`}
      viewBox="0 0 12 12" fill="none" aria-hidden="true">
      <path d="M3 4.5 6 7.5 9 4.5" stroke="currentColor" strokeWidth="1.5"
        strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** A single-valued dropdown in the multi-selects' shell: still a native
 *  <select> — these parameterise one estimate sweep, so one value is the
 *  whole answer — wearing the trigger the holds beside it wear. */
export function OnePick({
  id, label, value, title, disabled, onChange, className = "", children,
}: {
  id: string;
  label: string;
  value: string | number;
  title?: string;
  disabled?: boolean;
  onChange: (e: ChangeEvent<HTMLSelectElement>) => void;
  className?: string;
  children: ReactNode;
}) {
  return (
    <label
      title={title}
      className={`${PICK_SHELL} ${PICK_QUIET} cursor-pointer max-w-full`
        + " focus-within:ring-2 focus-within:ring-amber-400/30 " + className}
    >
      <span className={PICK_CAPTION}>{label}:</span>
      <select
        id={id}
        // `field-sizing-content`: a native select is as wide as its widest
        // option, which in a text toolbar leaves the caret stranded a word
        // away from the value. Where the browser does not have it (Safari)
        // the control is merely wider, never broken.
        className="appearance-none field-sizing-content bg-transparent border-0 p-0 min-w-0
          max-w-full truncate text-xs leading-tight font-medium text-gray-900 cursor-pointer
          focus:outline-none group-hover:underline underline-offset-4 decoration-gray-300
          disabled:cursor-default disabled:no-underline disabled:text-gray-400"
        disabled={disabled}
        value={value}
        onChange={onChange}
      >
        {children}
      </select>
      <Caret />
    </label>
  );
}

/** The popover every multi-valued control of these sections hangs below
 *  its trigger: a `<details>` whose summary IS the trigger, closing on
 *  Escape or a click outside, and hanging from the trigger's right edge
 *  when it would otherwise run past the viewport (a phone, or the row's
 *  last control). */
export function PickPopover({
  id, label, held, title, trigger, open, onOpen, onOpened, onKeyDown,
  panelClass = "", children,
}: {
  id: string;
  label: string;
  /** The trigger wears the held colour (amber) when it holds something. */
  held: boolean;
  title?: string;
  /** What the trigger reads, inside the shell. */
  trigger: ReactNode;
  open: boolean;
  onOpen: (v: boolean) => void;
  /** The panel, once it is on screen and measured: focus, scroll. */
  onOpened?: (panel: HTMLElement) => void;
  onKeyDown?: (e: ReactKeyboardEvent<HTMLElement>) => void;
  panelClass?: string;
  children: ReactNode;
}) {
  const [flip, setFlip] = useState(false);
  const root = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    if (!open) {
      setFlip(false);
      return;
    }
    // Dismissed on the CLICK outside, not its mousedown: closing this
    // popover can move the row under the pointer (the trigger's width
    // follows what it holds, so the controls after it shift), and a
    // control that moves between a press and its release never receives
    // the click at all — the first click outside would be spent on the
    // dismissal.
    const onOutside = (e: MouseEvent) => {
      if (root.current && !root.current.contains(e.target as Node)) onOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      onOpen(false);
      root.current?.querySelector<HTMLElement>("summary")?.focus();
    };
    document.addEventListener("click", onOutside);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("click", onOutside);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, onOpen]);
  // Measured on the way open: the panel's own width against the viewport.
  useEffect(() => {
    if (!open) return;
    const el = root.current;
    const panel = el?.querySelector<HTMLElement>("[data-pick-panel]");
    if (!el || !panel) return;
    setFlip(el.getBoundingClientRect().left + panel.offsetWidth > window.innerWidth - 8);
    onOpened?.(panel);
    // Once per opening: it focuses and scrolls, which a re-render must
    // not repeat under the reader's hands.
  }, [open]);
  return (
    <details
      id={id}
      ref={root}
      className="relative max-w-full"
      open={open}
      onKeyDown={onKeyDown}
    >
      <summary
        // Opened by this handler, not by the browser's own toggling: a
        // re-render between the native toggle and its (async) `toggle`
        // event — another popover closing on the same click, a view
        // landing — put the element's `open` back and swallowed the
        // click. One owner of the state, so that cannot happen.
        onClick={(e) => {
          e.preventDefault();
          onOpen(!open);
        }}
        aria-expanded={open}
        aria-haspopup="listbox"
        title={title}
        className={`${PICK_SHELL} list-none select-none cursor-pointer max-w-[15rem]`
          + " [&::-webkit-details-marker]:hidden"
          + " focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-400/50 "
          + (open ? PICK_OPEN : held ? PICK_HELD : PICK_QUIET)}
      >
        {trigger}
        <Caret up={open} />
      </summary>
      {open ? (
        <div
          data-pick-panel
          role="group"
          aria-label={label}
          className={"absolute z-30 mt-1 w-max min-w-[11rem] max-w-[min(18rem,calc(100vw-2rem))]"
            + " rounded-xl border border-gray-200 bg-white shadow-lg "
            + (flip ? "right-0 " : "left-0 ") + (panelClass || "overflow-hidden")}
        >
          {children}
        </div>
      ) : null}
    </details>
  );
}

/** A dimension's multi-select: a popover of its values, each a checkbox;
 *  none ticked admits every value (no hold). The trigger says how many
 *  values are held — as chips with a × apiece — so several of them are
 *  plain without opening it; the popover filters when the dimension has
 *  many values (every GPU), and closes on Escape or a click outside. */
export function MultiPick<V extends string | number>({
  id, label, options, picked, text, onChange, emptyText = "any", atLeastOne = false,
}: {
  id: string;
  label: string;
  options: readonly V[];
  picked: readonly V[];
  text: (v: V) => string;
  onChange: (next: V[]) => void;
  /** What the trigger reads with nothing ticked; "any" (no hold) by default. */
  emptyText?: string;
  /** A hold that is a CHOICE, not a filter: there is no "any" to fall back
   *  to (one card has to be named to price a curve), so the last held
   *  value cannot be dropped — no × on it, its row is held down, and
   *  nothing offers to clear the control. */
  atLeastOne?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const search = useRef<HTMLInputElement>(null);
  useEffect(() => { if (!open) setQuery(""); }, [open]);
  const held = picked.length ? picked.map(text).join(", ") : emptyText;
  const q = query.trim().toLowerCase();
  const shown = q ? options.filter((v) => text(v).toLowerCase().includes(q)) : options;
  const chips = picked.slice(0, 2);
  const more = picked.length - chips.length;
  const pinned = (v: V) => atLeastOne && picked.length === 1 && picked[0] === v;
  // A hold that cannot be empty refuses the empty hold HERE: the controls
  // below also decline to offer it (no ×, no Clear, the last row held
  // down), but a consumer must not have to remember what an empty array
  // from this control would have meant.
  const hold = (next: V[]) => { if (next.length || !atLeastOne) onChange(next); };
  const toggle = (v: V, on: boolean) =>
    hold(on ? picked.filter((x) => x !== v) : [...picked, v]);
  // Held values are the control's text, each with a faint × that drops it
  // — no chip, no box inside a box: the value IS the control's value, and
  // the amber says this one is held.
  const trigger = (
    <>
      <span className={PICK_CAPTION}>{label}:</span>
      <span className={PICK_VALUE}>
        {picked.length ? (
          <>
            {chips.map((v, i) => (
              <span key={String(v)} className="inline-flex items-center max-w-[8rem] text-amber-800">
                <span className="truncate">{text(v)}</span>
                {pinned(v) ? null : <button
                  type="button"
                  tabIndex={-1}
                  aria-label={`Remove ${text(v)}`}
                  className="px-0.5 leading-none text-amber-300 hover:text-amber-700"
                  onClick={(e) => {
                    // A click inside a <summary> would toggle the popover.
                    e.preventDefault();
                    e.stopPropagation();
                    hold(picked.filter((x) => x !== v));
                  }}
                >
                  ×
                </button>}
                {i < chips.length - 1 || more > 0 ? "," : ""}
              </span>
            ))}
            {more > 0 ? <span className="text-amber-800">+{more}</span> : null}
          </>
        ) : <span className="font-normal text-gray-400 truncate">{emptyText}</span>}
      </span>
    </>
  );
  return (
    <PickPopover
      id={id}
      label={label}
      held={!!picked.length}
      title={`${label}: ${held}`}
      trigger={trigger}
      open={open}
      onOpen={setOpen}
      onOpened={(panel) => {
        if (options.length > 8) search.current?.focus();
        // A long list opens on what it holds, not on its first row.
        panel.querySelector<HTMLElement>("input:checked")
          ?.closest("label")?.scrollIntoView({ block: "nearest" });
      }}
      onKeyDown={(e) => {
        // The arrows walk the rows from wherever the focus is — the
        // trigger (which they open), the filter box, or another row.
        if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
        e.preventDefault();
        if (!open) {
          setOpen(true);
          return;
        }
        // Not the held-down row (`atLeastOne`): `focus()` on a disabled
        // input does nothing, so walking onto it is walking into a wall —
        // the arrows would never get past it.
        const boxes = [...(e.currentTarget.querySelectorAll<HTMLInputElement>(
          "[data-pick-panel] input[type=checkbox]:not([disabled])") || [])];
        if (!boxes.length) return;
        const at = boxes.indexOf(document.activeElement as HTMLInputElement);
        const next = e.key === "ArrowDown"
          ? (at + 1) % boxes.length
          : (at <= 0 ? boxes.length - 1 : at - 1);
        boxes[next].focus();
      }}
    >
      {options.length > 8 ? (
        <div className="p-1.5 border-b border-gray-100">
          <input
            ref={search}
            type="text"
            aria-label={`Filter ${label}`}
            placeholder="Filter…"
            className="w-full px-2 py-1 text-11 border border-gray-200 rounded-md
              focus:outline-none focus:border-amber-400"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
      ) : null}
      {options.length > 3 ? (
        <div className="flex items-center justify-between gap-2 px-2.5 py-1.5
          border-b border-gray-100 text-10 text-gray-500">
          <span>{picked.length ? `${picked.length} of ${options.length} held` : emptyText}</span>
          {/* A hold that cannot be empty offers neither end of the range:
              "clear" is the state it refuses, and "all of them" is rarely
              a choice a reader means — on the Gallery it is six
              full-corpus computes in one click. */}
          {atLeastOne ? null : (
            <span className="flex items-center gap-1.5">
              <button type="button" data-pick-all className="hover:text-amber-700"
                onClick={() => hold([...options])}>
                Select all
              </button>
              <span className="text-gray-200">|</span>
              <button type="button" data-pick-clear className="hover:text-amber-700"
                onClick={() => onChange([])}>
                Clear
              </button>
            </span>
          )}
        </div>
      ) : null}
      <div className="max-h-56 overflow-y-auto py-1">
        {shown.map((v) => {
          const on = picked.some((x) => x === v);
          return (
            <label
              key={String(v)}
              className={"flex items-center gap-2 px-2.5 py-1.5 text-11 cursor-pointer "
                + (on ? "bg-amber-50/70 text-amber-900" : "text-gray-700 hover:bg-gray-50")}
            >
              <input
                type="checkbox"
                className="w-3.5 h-3.5 shrink-0 accent-amber-500"
                value={String(v)}
                checked={on}
                disabled={pinned(v)}
                onChange={() => toggle(v, on)}
              />
              <span className="truncate">{text(v)}</span>
            </label>
          );
        })}
        {!shown.length ? (
          <div className="px-2.5 py-2 text-11 text-gray-400">no match</div>
        ) : null}
      </div>
      {!atLeastOne && options.length <= 3 && picked.length ? (
        <button type="button" data-pick-clear
          className="block w-full border-t border-gray-100 px-2.5 py-1.5 text-left
            text-10 text-gray-500 hover:text-amber-700"
          onClick={() => onChange([])}>
          Clear (any)
        </button>
      ) : null}
    </PickPopover>
  );
}
