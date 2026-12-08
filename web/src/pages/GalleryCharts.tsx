import type { EChartsOption, EChartsType } from "echarts";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { batchKeyLabel, binaryUnit, escapeHtml, fmtCompact, formatGiB } from "../format";
import { AXIS, HaChart, interactiveBits } from "../charts/HaChart";
import { formulaHTML, type FormulaFields } from "../tooltip";
import { makeLineEndLabelLayout, makeScatterLabelLayout } from "../charts/labelLayout";
import { legendRows, useWidth } from "../charts/useWidth";

/** Twenty hues no two of which read as the same line: Tableau 10, then ten
 *  more chosen apart from it (the old second half was category10, the same
 *  ten hues again a shade off — line 11 looked like line 1). A chart draws
 *  at most `LINE_MAX` = 20 lines, so a colour names one line. */
export const G_PALETTE = [
  "#4e79a7", "#f28e2c", "#e15759", "#76b7b2", "#59a14f",
  "#edc949", "#af7aa1", "#ff9da7", "#9c755f", "#bab0ac",
  "#1d3557", "#c51b7d", "#00a6a6", "#8c2d04", "#6a3d9a",
  "#7fbc41", "#b8860b", "#2f4f4f", "#a6cee3", "#525252",
];

export type SeriesPt = {
  x: number;
  y: number;
  label?: string;
  tip?: string;
  attention?: string[];
  /** Point diameter in px. The caller encodes a third quantity as area. */
  size?: number;
  /** Full model id for tooltips; on-chart labels stay short. */
  full?: string;
};
export type LineSeries = {
  key: string;
  label: string;
  color: string;
  points: SeriesPt[];
  /** Full model id for tooltips; legend and end labels stay short. */
  full?: string;
};

export function shortName(modelId: string): string {
  const i = modelId.lastIndexOf("/");
  return i >= 0 ? modelId.slice(i + 1) : modelId;
}

export function parseReleaseDate(s: string | null | undefined): number | null {
  if (!s) return null;
  const m = s.match(/^(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?/);
  if (!m) return null;
  const y = Number(m[1]), mo = m[2] ? Number(m[2]) : 1, d = m[3] ? Number(m[3]) : 1;
  if (mo < 1 || mo > 12 || d < 1 || d > 31) return null;
  return y + (mo - 1) / 12 + (d - 1) / 365;
}


export function fmtYear(n: number): string {
  return String(Math.round(n));
}

/** Fractional year (parseReleaseDate) as "YYYY-MM" — the release timeline's
 *  tick label; a bare year is too coarse once several models share one. */
export function fmtYearMonth(n: number): string {
  const y = Math.floor(n);
  const mo = Math.min(12, Math.round((n - y) * 12) + 1);
  return `${y}-${String(mo).padStart(2, "0")}`;
}

/** Break long model names at hyphens so legend/point labels wrap instead of
 *  paginating (`1/3`) or colliding. Short names stay one line. */
export function wrapChartLabel(name: string, max = 14): string {
  if (!name || name.length <= max) return name;
  const parts: string[] = [];
  let rest = name;
  while (rest.length > max) {
    // Break at any separator — hyphen, dash or the " · " before params — so
    // labels like "GLM–5.1 · 41.78B" never split mid-number.
    let cut = Math.max(
      rest.lastIndexOf("-", max), rest.lastIndexOf("–", max),
      rest.lastIndexOf("—", max), rest.lastIndexOf(" ", max),
    );
    if (cut < Math.floor(max / 3)) cut = max;
    parts.push(rest.slice(0, cut));
    rest = "-–— ".includes(rest.charAt(cut)) ? rest.slice(cut + 1) : rest.slice(cut);
  }
  if (rest) parts.push(rest);
  return parts.join("\n");
}

function labelName(p: { data?: unknown; name?: string }): string {
  const d = p.data;
  if (d && typeof d === "object" && "name" in d && typeof (d as { name: unknown }).name === "string") {
    return wrapChartLabel((d as { name: string }).name);
  }
  return wrapChartLabel(p.name || "");
}

function attentionBadges(labels: string[] | undefined): string {
  return (labels || []).map((label) => {
    const text = escapeHtml(label);
    return `<span style="display:inline-block;margin-left:5px;padding:0 5px;border:1px solid #fcd34d;border-radius:9999px;background:#fffbeb;color:#92400e;font-size:10px;font-weight:600;line-height:15px;vertical-align:1px" title="Attention family">${text}</span>`;
  }).join("");
}

function legendOpts(names?: string[]) {
  return {
    type: "plain" as const,
    bottom: 0,
    left: "center" as const,
    width: "92%",
    itemGap: 10,
    itemWidth: 10,
    itemHeight: 8,
    textStyle: { fontSize: 10, lineHeight: 13 },
    formatter: (name: string) => wrapChartLabel(name),
    ...(names ? { data: names } : {}),
  };
}

/** An axis of the frontier chart: a scale a reader can measure a curve
 *  against, not just two numbers at the ends. ECharts' five divisions
 *  across a decade of throughput leave nothing to read a mid-curve point
 *  off, so there are about ten labelled ones, each with its own line, and
 *  an unlabelled line between them to halve the distance by eye. Labels
 *  that would collide are dropped rather than overprinted, so a narrow
 *  chart loses labels and keeps the grid. */
function axis(
  type: "log" | "value",
  name: string,
  fmt?: (n: number) => string,
  nameGap = 36,
) {
  return {
    type,
    name,
    nameLocation: "middle" as const,
    nameGap,
    ...AXIS,
    splitNumber: 10,
    minorTick: { show: true, splitNumber: 2, lineStyle: { color: "#e5e7eb" } },
    minorSplitLine: { show: true, lineStyle: { color: "#f8fafc" } },
    axisLabel: {
      ...AXIS.axisLabel,
      hideOverlap: true,
      formatter: fmt ? (v: string | number) => fmt(Number(v)) : undefined,
    },
  };
}

/** The line that follows the mouse down the plot, with the value it sits
 *  on in a chip on the axis. The chart's tooltip answers for ONE point —
 *  which curve, which layout, which batch — and that is the wrong shape
 *  for "how do these two curves compare here": the reader is asking about
 *  a place on the axis, not about a point. The line is that place, held
 *  still across every curve so they can be read against each other.
 *  It does not drag the tooltip with it (`triggerTooltip`), so hovering a
 *  point still answers about the point. */
function axisPointer(fmt: (n: number) => string) {
  return {
    show: true,
    snap: false,
    triggerTooltip: false,
    lineStyle: { color: "#94a3b8", width: 1, type: "dashed" as const },
    label: {
      show: true,
      formatter: (p: unknown) => fmt(Number((p as { value: number | string }).value)),
      backgroundColor: "#475569",
      color: "#ffffff",
      fontSize: 10,
      padding: [3, 5, 3, 5],
    },
  };
}

export function ScatterChart({
  title, subtitle, series, xTitle, yTitle, xLog, yLog, xFmt, yFmt, xInterval, height = 420, empty = "no points",
  note, controls,
}: {
  title: string;
  subtitle?: string;
  /** Extra header matter (how many points are plotted), right of the title.
   *  Not part of the title, which names the image the toolbox saves. */
  controls?: ReactNode;
  series: LineSeries[];
  xTitle: string;
  yTitle: string;
  xLog?: boolean;
  yLog?: boolean;
  xFmt?: (n: number) => string;
  yFmt?: (n: number) => string;
  /** Fixed X tick step in axis units (e.g. 0.25 = quarterly on the
   *  fractional-year release axis); unset lets ECharts pick. */
  xInterval?: number;
  height?: number;
  /** Shown instead of the chart when there is nothing to plot. */
  empty?: ReactNode;
  /** Under the chart: what it could not place (e.g. models with no date). */
  note?: ReactNode;
}) {
  const [box, width] = useWidth<HTMLDivElement>();
  const xf = xFmt || fmtCompact;
  const yf = yFmt || fmtCompact;
  const pts = series.flatMap((s) => s.points).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && p.x > 0 && p.y > 0);
  // Every bubble's box, from the last layout pass, so a label keeps off the
  // bubbles laid out after it too (`makeScatterLabelLayout`). Started afresh
  // for another set of points or size; once drawn, the chart lays its labels
  // out once more with every bubble known.
  const layoutKey = `${width}x${height}|${series.map((s) => `${s.label}:${s.points.map((p) => `${p.x},${p.y},${p.size ?? ""}`).join(";")}`).join("|")}`;
  const bubbles = useMemo(() => new Map<string, { x1: number; y1: number; x2: number; y2: number }>(),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [layoutKey]);
  const chartRef = useRef<EChartsType | null>(null);
  useEffect(() => {
    const id = requestAnimationFrame(() => chartRef.current?.resize());
    return () => cancelAnimationFrame(id);
  }, [layoutKey]);
  const head = (
    <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
      <h2 className="text-base font-semibold text-gray-800">{title}</h2>
      {controls}
    </div>
  );
  if (!pts.length) {
    return (
      <section className="card p-5 mb-6">
        {head}
        {subtitle ? <p className="text-xs text-gray-400 mb-3">{subtitle}</p> : null}
        <div className="text-xs text-gray-400 py-10 text-center">{empty}</div>
        {note}
      </section>
    );
  }
  // The legend sits under the x-axis name and wraps: every row past the
  // first is height the plot gives up, or the legend climbs over the axis.
  const legendH = legendRows(series.map((s) => s.label), width,
    { iconPx: 10, gapPx: 10, charPx: 6 }) * 16;
  const chartH = height + Math.max(0, legendH - 16);
  const grid = { left: 72, right: 24, top: 36, bottom: 80 + legendH };
  // Labels stay inside the plot: one at the right edge goes to the left of
  // its bubble rather than off the card.
  const scatterLayout = makeScatterLabelLayout({
    top: grid.top, bottom: chartH - grid.bottom,
    ...(width ? { left: grid.left, right: width - grid.right } : {}),
  }, bubbles);
  // Room past the outermost bubbles, so none is cut in half by the plot edge.
  const span = (lo: number, hi: number, log?: boolean) => log
    ? { min: (v: { min: number }) => v.min / 1.6, max: (v: { max: number }) => v.max * 1.6 }
    : { min: (v: { min: number; max: number }) => v.min - (v.max - v.min) * 0.04 - (lo === hi ? 1 : 0),
        max: (v: { min: number; max: number }) => v.max + (v.max - v.min) * 0.04 + (lo === hi ? 1 : 0) };
  const xsAll = pts.map((p) => p.x);
  const ysAll = pts.map((p) => p.y);
  const option: EChartsOption = {
    color: series.map((s) => s.color),
    ...interactiveBits({ name: title }),
    grid,
    tooltip: {
      trigger: "item",
      formatter: (p: unknown) => {
        const d = p as { seriesName?: string; data?: { value?: number[]; name?: string; tip?: string; attention?: string[]; full?: string } };
        const v = d.data?.value || [];
        const name = d.data?.full || d.data?.name || d.seriesName || "";
        return `${escapeHtml(name)}${attentionBadges(d.data?.attention)}<br/>${escapeHtml(
          d.data?.tip || `${xf(v[0] || 0)} · ${yf(v[1] || 0)}`,
        )}`;
      },
    },
    legend: legendOpts(series.map((s) => s.label)),
    // Linear X (release year) must not start at 0 — that pins every 2020s
    // model to the right edge; each axis runs a little past its data. The
    // padded ends are not round values, so they carry no label of their own
    // (a log axis cut at the data used to label its floor "30.53B").
    xAxis: {
      ...axis(xLog ? "log" : "value", xTitle, xf, 28),
      ...(xLog ? {} : { scale: true }),
      ...span(Math.min(...xsAll), Math.max(...xsAll), xLog),
      ...(xInterval ? { interval: xInterval } : {}),
      axisLabel: { ...AXIS.axisLabel, formatter: (v: string | number) => xf(Number(v)), showMinLabel: false, showMaxLabel: false },
    },
    yAxis: {
      ...axis(yLog ? "log" : "value", yTitle, yf, 52),
      ...span(Math.min(...ysAll), Math.max(...ysAll), yLog),
      axisLabel: { ...AXIS.axisLabel, formatter: (v: string | number) => yf(Number(v)), showMinLabel: false, showMaxLabel: false },
    },
    series: [...series]
      .sort((a, b) => Math.max(0, ...b.points.map((p) => p.x)) - Math.max(0, ...a.points.map((p) => p.x)))
      .map((s) => ({
      type: "scatter" as const,
      name: s.label,
      data: s.points
        .filter((p) => p.x > 0 && p.y > 0)
        .slice()
        .sort((a, b) => b.x - a.x)
        .map((p) => ({
          value: [p.x, p.y],
          name: p.label || s.label,
          full: p.full,
          tip: p.tip,
          attention: p.attention,
          symbolSize: p.size,
        })),
      symbolSize: 8,
      itemStyle: { color: s.color },
      label: {
        show: true,
        formatter: (p: unknown) => labelName(p as { data?: unknown; name?: string }),
        fontSize: 9,
        lineHeight: 12,
        color: "#4b5563",
        position: "right",
      },
      labelLine: { show: true, lineStyle: { width: 0.6, color: "rgba(107,114,128,0.45)" } },
      labelLayout: scatterLayout,
    })),
  };
  return (
    <section className="card p-5 mb-6">
      {head}
      {subtitle ? <p className="text-xs text-gray-400 mb-3">{subtitle}</p> : null}
      <div ref={box}>
        <HaChart option={option} height={chartH} onInstance={(c) => { chartRef.current = c; }} />
      </div>
      {note}
    </section>
  );
}

export type KvBarRow = {
  key: string;
  label: string;
  /** Per-request KV at 256K context, as its formula (null = no data);
   *  the bar is its `result_bytes`. */
  f256k: FormulaFields | null;
  /** Per-request KV at 1M context, as its formula (null = no data). */
  f1M: FormulaFields | null;
  /** Full model id for the tooltip; row labels stay short. */
  full?: string;
  /** The element dtypes the cache is stored in, most bytes first — shown
   *  under the name when given. */
  dtypes?: string[];
};

/** A row's bytes at 256K / 1M (null = no data). */
export const v256k = (r: KvBarRow) => r.f256k?.result_bytes ?? null;
export const v1M = (r: KvBarRow) => r.f1M?.result_bytes ?? null;

/** Leaderboard-style horizontal bar chart of per-request KV cache at the two
 *  longest gallery contexts. One row per model, grouped bars for 256K / 1M.
 *  Linear X, sorted small → large: bar length stays proportional to cache
 *  size, so the GQA-vs-MLA gap reads off the chart directly. */
export function KvBarChart({
  title, subtitle, rows, empty = "no data", controls,
}: {
  title: string;
  subtitle?: string;
  /** Extra header controls (the precision switcher), right of the title. */
  controls?: ReactNode;
  /** Shown instead of the chart when there are no rows. */
  empty?: ReactNode;
  /** Pre-sorted by the caller: primary 1M asc, secondary 256K asc. */
  rows: KvBarRow[];
}) {
  const head = (
    <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
      <h2 className="text-base font-semibold text-gray-800">{title}</h2>
      {controls}
    </div>
  );
  if (!rows.length) {
    return (
      <section className="card p-5 mb-6">
        {head}
        {subtitle ? <p className="text-xs text-gray-400 mb-3">{subtitle}</p> : null}
        <div className="text-xs text-gray-400 py-10 text-center">{empty}</div>
      </section>
    );
  }
  const height = Math.max(320, 110 + rows.length * 46);
  // Ratio anchor: the leader (first row after the small → large sort) at
  // 1M — the primary sort key. Every 1M bar label carries `×N` vs it.
  const leader1M = rows.map(v1M).find((v): v is number => (v ?? 0) > 0) ?? null;
  const fmtRatio = (v: number) => {
    const r = v / (leader1M as number);
    return `×${r >= 100 ? r.toFixed(0) : r.toFixed(1)}`;
  };
  const seriesFor = (name: string, pick: (r: KvBarRow) => FormulaFields | null, color: string, ratio = false) => ({
    type: "bar" as const,
    name,
    data: rows.map((r) => {
      const v = pick(r)?.result_bytes;
      return v == null ? null : v / unit.scale;
    }),
    barMaxWidth: 14,
    itemStyle: { color, borderRadius: [0, 3, 3, 0] },
    label: {
      show: true,
      position: "right" as const,
      fontSize: 9,
      color: "#4b5563",
      formatter: (p: unknown) => {
        const scaled = (p as { value?: unknown }).value;
        if (typeof scaled !== "number" || !Number.isFinite(scaled)) return "";
        const v = scaled * unit.scale;
        const base = formatGiB(v);
        return ratio && leader1M ? `${base} · ${fmtRatio(v)}` : base;
      },
    },
  });
  // Bars are plotted in one binary unit so the axis picks round ticks in it
  // (16 GiB, 32 GiB); labels and tooltips read the raw bytes.
  const unit = binaryUnit(Math.max(0, ...rows.flatMap((r) => [v256k(r) ?? 0, v1M(r) ?? 0])));
  const option: EChartsOption = {
    ...interactiveBits({ name: title }),
    grid: { left: 8, right: 118, top: 34, bottom: 46, containLabel: true },
    // One bar, one tooltip: its value, then the formula it is.
    tooltip: {
      trigger: "item",
      confine: true,
      extraCssText: "max-width: 560px; white-space: normal;",
      formatter: (item: unknown) => {
        const c = item as { seriesIndex?: number; seriesName?: string; marker?: string; dataIndex?: number };
        const r = rows[c.dataIndex ?? -1];
        if (!r) return "";
        const f = c.seriesIndex === 1 ? r.f1M : r.f256k;
        const v = f?.result_bytes;
        if (v == null) return "";
        const base = `${c.marker || ""}${escapeHtml(c.seriesName || "")}: ${formatGiB(v)}`;
        const head = c.seriesIndex === 1 && leader1M ? `${base} · ${fmtRatio(v)}` : base;
        return `<div class="text-xs"><div class="font-semibold">${escapeHtml(r.full || r.label)}</div>`
          + `<div class="mb-2">${head}</div>${formulaHTML(f as FormulaFields)}</div>`;
      },
    },
    legend: {
      top: 0,
      right: 8,
      itemWidth: 10,
      itemHeight: 8,
      textStyle: { fontSize: 10 },
    },
    xAxis: {
      type: "value",
      name: "Per-request KV cache",
      nameLocation: "middle",
      nameGap: 30,
      ...AXIS,
      axisLabel: {
        ...AXIS.axisLabel,
        formatter: (v: string | number) => (Number(v) === 0 ? "0" : `${fmtCompact(Number(v))} ${unit.unit}`),
      },
    },
    yAxis: {
      type: "category",
      data: rows.map((r) => r.label),
      inverse: true,
      ...AXIS,
      axisLabel: {
        ...AXIS.axisLabel, fontSize: 10, color: "#374151", lineHeight: 14,
        formatter: (label: string, i: number) => {
          const dt = rows[i]?.dtypes;
          return dt?.length ? `${label}\n{dt|${dt.join(" + ")}}` : label;
        },
        rich: { dt: { fontSize: 9, lineHeight: 12, color: "#9ca3af", align: "right" } },
      },
    },
    series: [
      seriesFor("256K context", (r) => r.f256k, "#76b7b2"),
      seriesFor("1M context", (r) => r.f1M, "#4e79a7", true),
    ],
  };
  return (
    <section className="card p-5 mb-6">
      {head}
      {subtitle ? <p className="text-xs text-gray-400 mb-3">{subtitle}</p> : null}
      <HaChart option={option} height={height} />
    </section>
  );
}

/** One point of a Pareto frontier (`/gallery/frontier`,
 *  `/inference/parallel-sweep/frontier`). The decode rates are the fields a
 *  point has carried since the cloud had one phase; a point that also
 *  prices prefill carries that phase's pair under its own names, and the
 *  chart is told which pair to draw (`FrontierAxes`). */
export type FrontierPt = {
  tok_s_per_user: number;
  tok_s_per_gpu: number;
  /** What a RUNG carries and a band vertex does not: a point between
   *  two batches of one deployment (`interpolated`) is a bend of an
   *  envelope, not something anyone runs, so it states the two axes and
   *  the line it belongs to and nothing else. Read these behind a check,
   *  or behind the `interpolated` one. */
  tpot_s?: number;
  batch?: number | null;
  batch_key?: string;
  layout?: string;
  num_gpus?: number;
  /** A vertex of an ENVELOPE that is no rung of any line: where two lines
   *  cross, or where one's flat part begins (`frontier.envelope_front`).
   *  It carries the two axes and the owning deployment and nothing else —
   *  no batch, no step time — so it is drawn without a marker and says so
   *  when hovered. */
  interpolated?: boolean;
  /** Requests the cluster decodes at once. */
  concurrent_requests?: number;
  tok_s_per_user_measured?: number | null;
  tok_s_per_gpu_measured?: number | null;
  tpot_measured_s?: number | null;
  /** The partial track: measured ops measured, the rest at SOL, and the
   *  share of the step's time that is measured (0–1). */
  tok_s_per_user_partial?: number | null;
  tok_s_per_gpu_partial?: number | null;
  tpot_partial_s?: number | null;
  partial_measured_share?: number | null;
};

/** Which fields of a point a frontier is drawn from, per track: the rate
 *  one request sees and the rate per GPU. The backend names them with every
 *  view it serves (`frontier.AXES`), so no page restates the vocabulary;
 *  the Gallery draws decode and passes nothing. */
export type FrontierAxes = {
  sol: [string, string];
  measured?: [string, string] | null;
  partial?: [string, string] | null;
};

const DECODE_AXES: FrontierAxes = {
  sol: ["tok_s_per_user", "tok_s_per_gpu"],
  measured: ["tok_s_per_user_measured", "tok_s_per_gpu_measured"],
  partial: ["tok_s_per_user_partial", "tok_s_per_gpu_partial"],
};

/** A point's value on one of its axes; NaN-free: absent reads as null. */
function at(p: FrontierPt, field: string): number | null {
  const v = (p as unknown as Record<string, unknown>)[field];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** Which of a curve's three lines a point was read off: the roofline, the
 *  measured line, or the blend of the two. A page that acts on a click has
 *  to know — the number the reader just looked at is the track's, and a
 *  page that opens that point elsewhere under another track is showing
 *  them a different number for the thing they clicked. */
export type FrontierTrack = "sol" | "measured" | "partial";
/** Every line a curve may be drawn as, in the order a pick prefers them
 *  when two land on one pixel: the roofline is the one always drawn. */
const TRACKS: readonly FrontierTrack[] = ["sol", "measured", "partial"];
/** How far from a CURVE a click still means that curve. Measured to the
 *  line, not to its points: on a frontier two points can be most of the
 *  plot apart, and the stretch between them is as much a place a reader
 *  points at as the points are. Generous on purpose — the alternative is
 *  the chart's own five-pixel symbol and two-pixel stroke. */
const PICK_RADIUS_PX = 36;

/** How near a point a click must land to be about THAT POINT rather than
 *  about the curve it sits on. Two different questions, so two radii: the
 *  curve is a generous target (`PICK_RADIUS_PX`, a reader aims at the line
 *  between two points as readily as at either), while opening a point is
 *  an act on one layout and asks to be aimed at. */
const POINT_RADIUS_PX = 12;

/** A curve is drawn as several series: the curve itself at its key, and one
 *  per track beside it. The separator is this module's, so a caller's key
 *  must not contain it — `curveOf` is how a click finds its curve back, and
 *  a key with a bar in it would send the click to a curve that is not
 *  there. Build and read the ids only through this pair. */
const SEP = "|";
const trackId = (key: string, track: FrontierTrack | "end") => `${key}${SEP}${track}`;
const curveOf = (id: string) => id.split(SEP)[0];

/** How far `(px, py)` is from the segment `a`–`b`, all in pixels. */
function gapToSegment(a: number[], b: number[], px: number, py: number): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = dx * dx + dy * dy;
  // A segment of no length is its own endpoint.
  const t = len === 0 ? 0
    : Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / len));
  return Math.hypot(a[0] + t * dx - px, a[1] + t * dy - py);
}

export type FrontierSeries<P extends FrontierPt = FrontierPt> = {
  /** The series' id on the chart: unique, and stable across updates. */
  key: string;
  /** Series that share a label share one legend entry, which shows and
   *  hides them together. */
  label: string;
  color: string;
  full?: string;
  points: P[];
  measured?: P[];
  /** The partial-measured frontier (opt-in), drawn dotted. */
  partial?: P[];
  /** Line style, for series that share a colour (one card under several
   *  layouts). */
  lineType?: "solid" | "dashed" | "dotted";
  symbol?: string;
  /** An envelope over other series of the chart — the best any ONE of a
   *  card's deployments reaches at each interactivity
   *  (`frontier.envelope_front`), which rides those lines rather than
   *  cutting across them. Drawn as a broad translucent band under the
   *  lines it follows, so it reads as the best of them and not as one
   *  more line. */
  envelope?: boolean;
  /** Name the line at its most interactive end (the default). A line that
   *  is one deployment is named on the curve already — its layout at its
   *  first point — and turns it off: a second name at the crowded end of
   *  forty lines names none. */
  endLabel?: boolean;
};

/** The forms a line can take beside its colour, as `FrontierSeries`
 *  carries them: three dashes and seven markers, so a chart that has run
 *  out of colours (several cards under one model's colour, several
 *  layouts under one card's) still tells its lines apart. Declared with
 *  the fields they fill, so no page keeps a second table of them. */
export const LINE_TYPES = ["solid", "dashed", "dotted"] as const;
export const SYMBOLS = ["circle", "rect", "triangle", "diamond", "roundRect", "pin", "arrow"];

/** The nth form: the pair repeats only every 21 (3 dashes, 7 markers), so
 *  the forms a chart deals are distinct well past the cards there are. */
export function seriesForm(i: number): { lineType: "solid" | "dashed" | "dotted"; symbol: string } {
  return { lineType: LINE_TYPES[i % LINE_TYPES.length], symbol: SYMBOLS[i % SYMBOLS.length] };
}

/** Decode Pareto frontier: tokens/s one request sees (x) against tokens/s
 *  each GPU outputs (y), one line per model through its frontier points.
 *  Log on both axes — twenty models span decades on each. */
export function FrontierChart<P extends FrontierPt = FrontierPt>({
  title, subtitle, series, controls, height = 480, empty = "no curve", stale, footer,
  onPoint, bare, axes = DECODE_AXES,
  xTitle = "Interactivity (tok/s per user)",
  yTitle = "Output throughput (tok/s per GPU)",
  hover,
}: {
  title: string;
  subtitle?: string;
  series: FrontierSeries<P>[];
  controls?: ReactNode;
  /** The fields each track is drawn from; decode's by default. */
  axes?: FrontierAxes;
  xTitle?: string;
  yTitle?: string;
  /** The line of hover text under the series name, in place of the decode
   *  one (batch · TPOT). */
  hover?: (p: P) => string;
  height?: number;
  empty?: ReactNode;
  stale?: ReactNode;
  /** Drawn under the chart in the same card, only when a curve is: it
   *  reads the chart's controls, so it shares the chart's stale note. */
  footer?: ReactNode;
  /** A click on a frontier point. */
  /** A click on a point: the curve, the point, and which of its three
   *  lines the point was read off. A chart that takes this does not also
   *  pin the curve — one click, one thing. */
  onPoint?: (s: FrontierSeries<P>, p: P, track: FrontierTrack) => void;
  /** Drawn inside another card: no card of its own, a smaller heading. */
  bare?: boolean;
}) {
  const [box, width] = useWidth<HTMLDivElement>();
  const drawn = series.filter(
    (s) => s.points.some((p) => at(p, axes.sol[0]) != null
      && at(p, axes.sol[1]) != null));
  // Before the early return below: every hook this component calls has to
  // be called on every render, and a chart with nothing to draw returns
  // before the plot is built.
  const [chart, setChart] = useState<EChartsType | null>(null);
  // A click on a line pins it: the rest fade, it is drawn on top and named.
  // A second click on it, or Esc, unpins; other lines unpin it too.
  const [pin, setPin] = useState<string | null>(null);
  // Other lines are another answer: nothing stays pinned across them.
  const lineKeys = drawn.map((s) => s.key).join("\n");
  useEffect(() => { setPin(null); }, [lineKeys]);
  const pinned = drawn.some((s) => s.key === pin) ? pin : null;
  // A series is found by its id, never its index: the chart merges an
  // update into the series it has (`merge`), so a line that arrives later
  // can take an index another held.
  const byId = (id: unknown) => drawn.find((s) => s.key === curveOf(String(id ?? "")));
  /** The points one of a curve's three lines DRAWS, and the fields they
   *  are drawn from — null when this chart does not draw that line at
   *  all. One producer: the series below and the click above read the
   *  same answer, so nothing can be clickable that is not on screen. */
  const lineOf = (s: FrontierSeries<P>, track: FrontierTrack)
    : { points: P[]; fields: [string, string] } | null => {
    const pair = track === "sol" ? axes.sol
      : track === "measured" ? axes.measured : axes.partial;
    if (!pair) return null;
    const raw = track === "sol" ? s.points
      : track === "measured" ? (s.measured || []) : (s.partial || []);
    // Sorted as the chart draws them: a segment is between NEIGHBOURS on
    // screen, and a picker walking another order would measure to lines
    // nobody drew.
    const points = raw
      .filter((p) => at(p, pair[0]) != null && at(p, pair[1]) != null)
      .sort((a, b) => (at(a, pair[0]) ?? 0) - (at(b, pair[0]) ?? 0));
    return points.length ? { points, fields: pair } : null;
  };
  /** Where each of those points sits on screen, in order; a point the
   *  chart cannot place, or places off the plot (a zoom leaves its
   *  points in the series and crops them), is not a target. */
  const pixels = (s: FrontierSeries<P>, track: FrontierTrack): (number[] | null)[] => {
    const line = lineOf(s, track);
    if (!chart || !line) return [];
    return line.points.map((p) => {
      const v = (f: string) => (p as unknown as Record<string, number>)[f];
      const xy = chart.convertToPixel({ gridIndex: 0 }, [v(line.fields[0]), v(line.fields[1])]) as number[] | null;
      if (!xy || !Number.isFinite(xy[0]) || !Number.isFinite(xy[1])) return null;
      return chart.containPixel({ gridIndex: 0 }, xy) ? xy : null;
    });
  };
  /** What a click means for one line: how far it is from the LINE, and
   *  the point to open — the nearer end of the segment pointed at. A
   *  reader aims at the curve between two points as readily as at a
   *  point, and on a frontier two points can be most of the plot apart,
   *  so measuring to the points alone leaves the long middles dead. */
  const aimedAt = (
    s: FrontierSeries<P>, track: FrontierTrack, at: { offsetX: number; offsetY: number },
  ): { p: P; gap: number; dot: number } | null => {
    const line = lineOf(s, track);
    if (!line) return null;
    const { points } = line;
    const xy = pixels(s, track);
    let best: { p: P; gap: number; dot: number } | null = null;
    const take = (p: P, gap: number, dot: number) => {
      if (!Number.isFinite(gap)) return;
      if (!best || gap < best.gap) best = { p, gap, dot };
    };
    const to = (a: number[]) => Math.hypot(a[0] - at.offsetX, a[1] - at.offsetY);
    // What a click can OPEN is a rung — a point of the cloud, with a
    // deployment and a batch. A line of several deployments also bends
    // where two of them hand over (`frontier.line_front`), and those
    // vertices are nothing to open, so a click near one opens the
    // nearest rung along the line instead of applying a plan nobody
    // priced. The curve a click highlights is unaffected: the gap is
    // still measured to the segments as drawn.
    const rung = (i: number, step: number): P | null => {
      for (let k = i; k >= 0 && k < points.length; k += step) {
        if (!points[k].interpolated) return points[k];
      }
      return null;
    };
    const opens = (i: number): P | null => rung(i, -1) ?? rung(i, 1);
    for (let i = 0; i < points.length; i += 1) {
      const a = xy[i];
      if (!a) continue;
      const b = xy[i + 1];
      // The last point, or one whose neighbour is not on the plot, is a
      // target on its own.
      if (!b) {
        const p = opens(i);
        if (p) take(p, to(a), to(a));
        continue;
      }
      const near = to(a) <= to(b);
      const p = opens(near ? i : i + 1);
      if (p) {
        take(p, gapToSegment(a, b, at.offsetX, at.offsetY),
             near ? to(a) : to(b));
      }
    }
    return best;
  };
  // Every point, not every pixel of a symbol. The chart hit-tests a
  // five-pixel symbol and a two-pixel line, which is not a target a
  // reader can aim at — measured on this chart, a click had to land
  // within two pixels of a point to count. So the click is taken at the
  // canvas (what `onInstance` exists for), and the point NEAREST it
  // opens: within `PICK_RADIUS_PX`, over every curve and all three of
  // each curve's lines, so what opens is what the reader was aiming at.
  // A click with nothing near it does nothing.
  useEffect(() => {
    if (!chart || chart.isDisposed()) return;
    const zr = chart.getZr();
    const pick = (e: { offsetX: number; offsetY: number }) => {
      if (!chart.containPixel({ gridIndex: 0 }, [e.offsetX, e.offsetY])) return;
      let best: { s: FrontierSeries<P>; p: P; track: FrontierTrack; gap: number; dot: number } | null = null;
      for (const s of drawn) {
        // An envelope is no curve to pin — it is the band over all of them,
        // drawn eight pixels wide right on top of whichever curve is best,
        // so taking clicks would fade every line the reader was aiming at.
        if (s.envelope) continue;
        for (const track of TRACKS) {
          const aim = aimedAt(s, track, e);
          if (aim && (best == null || aim.gap < best.gap)) {
            best = { s, p: aim.p, track, gap: aim.gap, dot: aim.dot };
          }
        }
      }
      if (!best || best.gap > PICK_RADIUS_PX) {
        // Nothing aimed at: the same click that clears a pin.
        setPin(null);
        return;
      }
      // Which of the two gestures this was: a click near a POINT is about
      // that point and opens it; anywhere else along the curve is about
      // the curve, and only highlights it (clicking it again, or Esc,
      // lets it go). Opening leaves the curve pinned rather than unpinning
      // it under the act.
      const aimedAtPoint = best.dot <= POINT_RADIUS_PX;
      setPin((k) => (aimedAtPoint ? (best as NonNullable<typeof best>).s.key
        : k === (best as NonNullable<typeof best>).s.key
          ? null : (best as NonNullable<typeof best>).s.key));
      if (aimedAtPoint) onPoint?.(best.s, best.p, best.track);
    };
    zr.on("click", pick);
    return () => { zr.off("click", pick); };
  }, [chart, onPoint, drawn]);
  // A caller that draws its own header (the Scaling panel: one header for
  // every form of its section) passes neither, and gets no empty row.
  const head = title || controls ? (
    <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
      {bare
        ? <div className="text-sm font-medium text-gray-800">{title}</div>
        : <h2 className="text-base font-semibold text-gray-800">{title}</h2>}
      {controls}
    </div>
  ) : null;
  const shell = bare ? "mb-6" : "card p-5 mb-6";
  const staleNote = stale
    ? <div className="g-stale-note text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1 mb-2">{stale}</div>
    : null;
  if (!drawn.length) {
    return (
      <section className={shell}>
        {head}
        {subtitle ? <p className="text-xs text-gray-400 mb-3">{subtitle}</p> : null}
        {staleNote}
        <div className="text-xs text-gray-400 py-10 text-center">{empty}</div>
      </section>
    );
  }
  // The legend sits under the x-axis name: the plot gives up a row of
  // height per row past the ones the default margin holds.
  // Series that share a label share one legend entry, which shows and
  // hides them together (several lines of one group, told apart by shade).
  const names = [...new Set(drawn.map((s) => s.label))];
  const wrapped = names.map((n) => wrapChartLabel(n).split("\n"));
  const rowH = wrapped.some((ls) => ls.length > 1) ? 28 : 16;
  const rows = legendRows(wrapped.map((ls) => ls.reduce((a, b) => (b.length > a.length ? b : a))),
    width, { iconPx: 10, gapPx: 10, charPx: 6 });
  const extra = Math.max(0, 56 + rows * rowH - 108);
  const chartH = height + extra;
  const grid = { left: 72, right: 24, top: 28, bottom: 108 + extra, containLabel: false };
  const endLayout = makeLineEndLabelLayout({
    top: grid.top, bottom: chartH - grid.bottom,
    ...(width ? { left: grid.left, right: width - grid.right } : {}),
  });
  const perUser = (n: number) => `${fmtCompact(n)} tok/s/user`;
  const perGpu = (n: number) => `${fmtCompact(n)} tok/s/GPU`;
  const [xField, yField] = axes.sol;
  const xOf = (p: FrontierPt) => at(p, xField) ?? 0;
  const yOf = (p: FrontierPt) => at(p, yField) ?? 0;
  // Linear axes from zero: both rates are non-negative, and a shared zero
  // keeps the gaps between curves proportional to the rates themselves.
  const linearSpan = {
    min: 0,
    max: (v: { max: number }) => v.max * 1.05,
  };
  const option: EChartsOption = {
    color: drawn.map((s) => s.color),
    ...interactiveBits({ name: title }),
    grid,
    tooltip: {
      trigger: "item",
      formatter: (item: unknown) => {
        const it = item as { seriesId?: string; data?: { pt?: P } };
        // A measured or partial line is named as its model's SOL line.
        const s = byId(it.seriesId);
        const p = it.data?.pt;
        if (!s || !p) return "";
        // A vertex between rungs names its deployment and its two rates,
        // and stops there: it has no batch and no step time to report.
        if (p.interpolated) {
          // Two kinds, told apart by whether the vertex knows its batch
          // (`frontier.envelope_front`): on the flat part the deployment
          // is held at one batch and simply serves faster than asked;
          // elsewhere it is between two of its batches.
          const what = p.batch_key != null
            ? `${batchKeyLabel(p.batch_key)}, faster than asked here`
            : "between its batches";
          return [`<b>${escapeHtml(s.full || s.label)}</b>`,
            escapeHtml(p.layout ? `${p.layout} · ${what}` : what),
            `${perUser(xOf(p))} · ${perGpu(yOf(p))}`].join("<br/>");
        }
        const lines = [
          `<b>${escapeHtml(s.full || s.label)}</b>`,
          escapeHtml(`${p.num_gpus}×GPU · ${p.layout}`),
          escapeHtml(hover ? hover(p)
            : `batch ${p.batch ?? "—"} / GPU${p.concurrent_requests != null ? ` · ${p.concurrent_requests} concurrent` : ""} · TPOT ${p.tpot_s != null ? `${(p.tpot_s * 1000).toPrecision(3)} ms` : "—"}`),
          `${perUser(xOf(p))} · ${perGpu(yOf(p))}`,
        ];
        for (const [name, pair] of [["measured", axes.measured],
                                    ["partial measured", axes.partial]] as const) {
          const u = pair ? at(p, pair[0]) : null;
          const g = pair ? at(p, pair[1]) : null;
          if (u == null || g == null) continue;
          const share = name === "partial measured" ? p.partial_measured_share : null;
          lines.push(`${name} ${perUser(u)} · ${perGpu(g)}`
            + (share != null ? ` (${(share * 100).toFixed(0)}% of time measured)` : ""));
        }
        return lines.join("<br/>");
      },
    },
    legend: legendOpts(names),
    xAxis: {
      ...axis("value", xTitle, fmtCompact, 28), ...linearSpan,
      axisLabel: { ...AXIS.axisLabel, hideOverlap: true, formatter: (v: string | number) => fmtCompact(Number(v)), showMinLabel: true, showMaxLabel: false },
      // Vertical, because the question it answers is "these curves, at
      // this interactivity".
      axisPointer: axisPointer(perUser),
    },
    yAxis: {
      ...axis("value", yTitle, fmtCompact, 52), ...linearSpan,
      axisLabel: { ...AXIS.axisLabel, hideOverlap: true, formatter: (v: string | number) => fmtCompact(Number(v)), showMinLabel: true, showMaxLabel: false },
    },
    series: [
      ...drawn.map((s) => {
        const isPinned = pinned === s.key;
        const faded = pinned != null && !isPinned;
        return {
        type: "line" as const,
        // Stable across a pin, so the update restyles the series in place.
        id: s.key,
        name: s.label,
        // A click on the line itself, not only on a point, pins it.
        triggerLineEvent: true,
        // The best layout is named where it changes along the curve;
        // hovering a curve names every point.
        data: (lineOf(s, "sol")?.points ?? [])
          .map((p, i, sorted) => ({
            value: [xOf(p), yOf(p)],
            pt: p,
            // A vertex between rungs is a bend of the band, not a point
            // anyone can run: it carries no marker.
            ...(p.interpolated ? { symbol: "none" } : {}),
            label: { show: !faded
              && (i === 0 || sorted[i - 1].layout !== p.layout) },
          })),
        showSymbol: true,
        symbol: s.symbol || "emptyCircle",
        symbolSize: isPinned ? 7 : 5,
        lineStyle: s.envelope
          ? { width: 8, color: s.color, opacity: faded ? 0.1 : 0.3, type: s.lineType || "solid" }
          : { width: isPinned ? 3 : 1.6, color: s.color, opacity: faded ? 0.12 : 1,
              type: s.lineType || "solid" },
        itemStyle: { color: s.color, opacity: faded ? 0.15 : 1 },
        z: isPinned ? 10 : s.envelope ? 1 : 2,
        label: {
          formatter: (x: unknown) => (x as { data?: { pt?: FrontierPt } }).data?.pt?.layout ?? "",
          fontSize: 9,
          color: s.color,
          position: "top" as const,
        },
        // The pinned line's names are never the ones an overlap hides.
        labelLayout: { hideOverlap: !isPinned },
        emphasis: { focus: "series" as const, label: { show: true } },
        };
      }),
      ...drawn.flatMap((s) => {
        const pair = axes.measured;
        const pts = !pair ? [] : (s.measured || []).filter(
          (p) => at(p, pair[0]) != null && at(p, pair[1]) != null,
        );
        if (!pair || !pts.length) return [];
        return [{
          type: "line" as const,
          id: trackId(s.key, "measured"),
          name: s.label,
          data: [...pts]
            .sort((a, b) => (at(a, pair[0]) ?? 0) - (at(b, pair[0]) ?? 0))
            .map((p) => ({ value: [at(p, pair[0]), at(p, pair[1])], pt: p })),
          showSymbol: true,
          symbolSize: 5,
          lineStyle: { width: 1.4, type: "dashed" as const, color: s.color },
          itemStyle: { color: s.color },
        }];
      }),
      ...drawn.flatMap((s) => {
        const pair = axes.partial;
        const pts = !pair ? [] : (s.partial || []).filter(
          (p) => at(p, pair[0]) != null && at(p, pair[1]) != null,
        );
        if (!pair || !pts.length) return [];
        return [{
          type: "line" as const,
          id: trackId(s.key, "partial"),
          name: s.label,
          data: [...pts]
            .sort((a, b) => (at(a, pair[0]) ?? 0) - (at(b, pair[0]) ?? 0))
            .map((p) => ({ value: [at(p, pair[0]), at(p, pair[1])], pt: p })),
          showSymbol: true,
          symbol: "triangle",
          symbolSize: 5,
          lineStyle: { width: 1.4, type: "dotted" as const, color: s.color },
          itemStyle: { color: s.color },
        }];
      }),
      // The name rides the most interactive end, as LineChart's end labels.
      ...drawn.filter((s) => s.endLabel !== false
        && (pinned == null || pinned === s.key)).map((s) => {
        const last = s.points
          .filter((p) => at(p, xField) != null && at(p, yField) != null)
          .reduce((a, b) => (xOf(b) > xOf(a) ? b : a));
        return {
          type: "scatter" as const,
          id: trackId(s.key, "end"),
          name: s.label,
          data: [{ value: [xOf(last), yOf(last)], name: s.label, itemStyle: { color: s.color } }],
          symbolSize: 6,
          label: {
            show: true,
            formatter: (p: unknown) => labelName(p as { data?: unknown; name?: string }),
            fontSize: 9,
            lineHeight: 12,
            color: "#4b5563",
            position: "right" as const,
          },
          labelLine: { show: false },
          labelLayout: endLayout,
          tooltip: { show: false },
          silent: true,
          clip: true,
          legendHoverLink: false,
        };
      }),
    ],
  };
  return (
    <section className={shell}>
      {head}
      {subtitle ? <p className="text-xs text-gray-400 mb-3">{subtitle}</p> : null}
      {staleNote}
      <div
        ref={box}
        // The plot's inset inside the canvas, as the chart itself states
        // it. A reader never sees this; a test that has to put the mouse
        // on a point does — a point on a canvas is not an element, and
        // the alternative is a second copy of these four numbers living
        // in the test, drifting the next time the legend grows a row.
        data-plot-inset={`${grid.left},${grid.right},${grid.top},${grid.bottom}`}
        className={stale ? "opacity-40 transition-opacity" : "transition-opacity"}
        aria-busy={stale ? true : undefined}
      >
        {/* Merged, not replaced: a pin restyles the same series in place. */}
        <HaChart option={option} height={chartH} merge
          onInstance={setChart} />
        {footer}
      </div>
    </section>
  );
}
