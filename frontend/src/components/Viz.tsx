/**
 * Results and planning charts. Dependency-free SVG; every number drawn comes from an API response.
 * Conventions: thin marks, recessive grid, text in ink colours (never the series colour), a legend for 2+ series,
 * hover tooltips on every mark, 90% intervals wherever the backend returns them.
 */
import { useMemo, useState } from "react";
import type { BridgeStep, Curve, FitSeries, FrontierPoint, RoiRow, WaterfallStep } from "../api/types";
import { inr } from "./ui";

export const INK = { t1: "#1a1f24", t2: "#4a5560", t3: "#7b8692", grid: "#eef1f4", axis: "#cfd6de", navy: "#051c2c", accent: "#2251ff", ok: "#1b7f5a", bad: "#b42318", warn: "#9a6700" };
/** Categorical slots in fixed order (validated reference palette, light mode). Colour follows the brand, never its rank. */
export const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
export const brandColor = (brands: string[], b: string) => SERIES[Math.max(0, brands.indexOf(b)) % SERIES.length];
export const TYPE_COLOR: Record<string, string> = {
  BASE: "#cfd6de", PRICE: "#ec4647", DISTRIBUTION: "#008a17", PROMO: "#f2a600", SEASONALITY: "#9aa5b1",
  ATL: "#051c2c", DIGITAL: "#257de0", RETAIL: "#00b894", BTL: "#6a4ce2", HALO: "#ee7fac",
};
export const TYPE_LABEL: Record<string, string> = {
  BASE: "Base demand", PRICE: "Price", DISTRIBUTION: "Distribution", PROMO: "Promotions", SEASONALITY: "Seasonality and festive",
  ATL: "ATL media", DIGITAL: "Digital media", RETAIL: "Retail media", BTL: "BTL activation", HALO: "Umbrella halo",
};

function Tip({ x, y, w, lines }: { x: number; y: number; w: number; lines: string[] }) {
  const h = 8 + lines.length * 15, bw = Math.max(...lines.map((l) => l.length)) * 6.1 + 16;
  const tx = Math.min(Math.max(x + 12, 4), w - bw - 4), ty = Math.max(y - h - 8, 2);
  return (
    <g pointerEvents="none">
      <rect x={tx} y={ty} width={bw} height={h} rx="4" fill="#fff" stroke={INK.axis} />
      {lines.map((l, i) => <text key={i} x={tx + 8} y={ty + 16 + i * 15} fontSize="11" fill={i ? INK.t2 : INK.t1} fontWeight={i ? 400 : 600}>{l}</text>)}
    </g>
  );
}

function ticks(lo: number, hi: number, n = 4): number[] {
  const span = hi - lo || 1, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n + 0.5) ?? mag * 10;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}

const Legend = ({ items }: { items: { label: string; color: string; kind?: "line" | "box" | "dash" | "dot" }[] }) => (
  <div className="viz-legend">{items.map((i) => (
    <span key={i.label}>
      {i.kind === "line" ? <span className="lg-line" style={{ background: i.color }} /> : i.kind === "dash" ? <span className="lg-dash" style={{ borderColor: i.color }} />
        : i.kind === "dot" ? <span className="lg-dot" style={{ background: i.color }} /> : <span className="lg-box" style={{ background: i.color }} />}
      {i.label}
    </span>
  ))}</div>
);

// ----------------------------------------------------------------------------------------------------------- fit

/** Weekly actual vs predicted revenue with the base line; the shaded gap above base is media-driven revenue. */
export function FitChart({ s }: { s: FitSeries }) {
  const W = 960, H = 300, pad = { l: 70, r: 16, t: 14, b: 30 };
  const [hov, setHov] = useState<number | null>(null);
  const n = s.weeks.length;
  const vals = [...s.predicted_p95, ...s.actual.filter((v): v is number => v != null), ...s.base];
  const lowest = Math.min(...vals);
  const ymin = lowest > 0 && lowest > Math.max(...vals) * 0.35 ? lowest * 0.9 : 0, ymax = Math.max(...vals) * 1.03;
  const X = (i: number) => pad.l + (i / Math.max(n - 1, 1)) * (W - pad.l - pad.r);
  const Y = (v: number) => H - pad.b - ((v - ymin) / (ymax - ymin)) * (H - pad.t - pad.b);
  const path = (arr: (number | null)[]) => {
    let d = "", pen = false;
    arr.forEach((v, i) => { if (v == null) { pen = false; return; } d += `${pen ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; });
    return d;
  };
  const area = (top: number[], bot: number[]) => `${path(top)} ${bot.map((v, i) => [i, v] as const).reverse().map(([i, v]) => `L${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")} Z`;
  const baseArea = `${path(s.base)} L${X(n - 1)},${H - pad.b} L${X(0)},${H - pad.b} Z`;
  const yt = ticks(ymin, ymax, 4);
  const years = s.weeks.map((w, i) => [w.slice(0, 4), i] as const).filter(([y], i, a) => i === 0 || a[i - 1][0] !== y);
  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W;
    const i = Math.round(((x - pad.l) / (W - pad.l - pad.r)) * (n - 1));
    setHov(i >= 0 && i < n ? i : null);
  };
  const h = hov;
  return (
    <div>
      <Legend items={[{ label: "Actual", color: INK.t1, kind: "line" }, { label: "Predicted (90% band)", color: INK.accent, kind: "line" },
        { label: "Media-driven revenue", color: "#b9c8ff" }, { label: "Base (no media)", color: "#e6eaee" }]} />
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Actual versus predicted weekly revenue with base" onMouseMove={onMove} onMouseLeave={() => setHov(null)}>
        {yt.map((t) => <g key={t}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke={INK.grid} /><text x={pad.l - 8} y={Y(t) + 4} fontSize="10" textAnchor="end" fill={INK.t3}>{inr(t)}</text></g>)}
        {years.map(([y, i]) => <g key={y}><line x1={X(i)} x2={X(i)} y1={pad.t} y2={H - pad.b} stroke={INK.grid} /><text x={X(i) + 4} y={H - 10} fontSize="10" fill={INK.t3}>{y}</text></g>)}
        {(s.holdout_weeks ?? 0) > 0 && s.holdout_weeks! < n && <>
          <rect x={X(n - s.holdout_weeks! - 0.5)} y={pad.t} width={W - pad.r - X(n - s.holdout_weeks! - 0.5)} height={H - pad.t - pad.b} fill="#fff7e6" />
          <text x={W - pad.r - 4} y={pad.t + 12} fontSize="10.5" textAnchor="end" fill={INK.warn}>held out: the model never saw these {s.holdout_weeks} weeks</text>
        </>}
        <path d={baseArea} fill="#e6eaee" />
        <path d={area(s.predicted, s.base)} fill="#b9c8ff" opacity="0.75" />
        <path d={area(s.predicted_p95, s.predicted_p05)} fill={INK.accent} opacity="0.12" />
        <path d={path(s.base)} fill="none" stroke="#9aa5b1" strokeWidth="1.2" />
        <path d={path(s.predicted)} fill="none" stroke={INK.accent} strokeWidth="2" />
        <path d={path(s.actual)} fill="none" stroke={INK.t1} strokeWidth="1.4" />
        {ymin > 0 && <text x={pad.l + 4} y={H - pad.b - 6} fontSize="10" fill={INK.t2}>axis starts at {inr(ymin)}</text>}
        {h != null && <>
          <line x1={X(h)} x2={X(h)} y1={pad.t} y2={H - pad.b} stroke={INK.t3} strokeDasharray="3 3" />
          {s.actual[h] != null && <circle cx={X(h)} cy={Y(s.actual[h]!)} r="4" fill={INK.t1} stroke="#fff" strokeWidth="2" />}
          <circle cx={X(h)} cy={Y(s.predicted[h])} r="4" fill={INK.accent} stroke="#fff" strokeWidth="2" />
          <Tip x={X(h)} y={Y(s.predicted[h])} w={W} lines={[`Week of ${s.weeks[h]}`,
            `Actual ${s.actual[h] != null ? inr(s.actual[h]!) : "not fully observed"}`,
            `Predicted ${inr(s.predicted[h])} [${inr(s.predicted_p05[h])} – ${inr(s.predicted_p95[h])}]`,
            `Base ${inr(s.base[h])}`, `Media-driven ${inr(s.predicted[h] - s.base[h])}`]} />
        </>}
      </svg>
    </div>
  );
}

// ----------------------------------------------------------------------------------------------------------- donut

export interface DonutPart { label: string; value: number; color: string }
/** Contribution donut. Negative drivers cannot be a slice; they are listed underneath as drags. */
export function Donut({ parts, center, sub }: { parts: DonutPart[]; center: string; sub: string }) {
  const [hov, setHov] = useState<string | null>(null);
  const pos = parts.filter((p) => p.value > 0);
  const neg = parts.filter((p) => p.value < 0);
  const tot = pos.reduce((a, p) => a + p.value, 0) || 1;
  const net = parts.reduce((a, p) => a + p.value, 0) || 1; // predicted revenue: shares are quoted against this
  const R = 92, r = 60, cx = 110, cy = 110;
  let ang = -Math.PI / 2;
  const arcs = pos.map((p) => {
    const a0 = ang, a1 = ang + (p.value / tot) * Math.PI * 2 - 0.012; ang += (p.value / tot) * Math.PI * 2;
    const big = a1 - a0 > Math.PI ? 1 : 0;
    const pt = (a: number, rr: number) => `${(cx + rr * Math.cos(a)).toFixed(2)},${(cy + rr * Math.sin(a)).toFixed(2)}`;
    return { p, d: `M${pt(a0, R)} A${R},${R} 0 ${big} 1 ${pt(a1, R)} L${pt(a1, r)} A${r},${r} 0 ${big} 0 ${pt(a0, r)} Z` };
  });
  const cur = pos.find((p) => p.label === hov);
  return (
    <div className="donut-wrap">
      <svg viewBox="0 0 220 220" width="220" height="220" role="img" aria-label="Contribution by driver">
        {arcs.map(({ p, d }) => <path key={p.label} d={d} fill={p.color} opacity={hov && hov !== p.label ? 0.45 : 1} onMouseEnter={() => setHov(p.label)} onMouseLeave={() => setHov(null)}><title>{`${p.label}: ${inr(p.value)} (${((p.value / net) * 100).toFixed(1)}% of predicted revenue)`}</title></path>)}
        <text x={cx} y={cy - 4} textAnchor="middle" fontSize="18" fontWeight="600" fill={INK.t1}>{cur ? `${((cur.value / net) * 100).toFixed(1)}%` : center}</text>
        <text x={cx} y={cy + 14} textAnchor="middle" fontSize="10.5" fill={INK.t3}>{cur ? cur.label : sub}</text>
      </svg>
      <table className="donut-table">
        <tbody>
          {pos.map((p) => (
            <tr key={p.label} onMouseEnter={() => setHov(p.label)} onMouseLeave={() => setHov(null)} className={hov === p.label ? "hov" : ""}>
              <td><span className="lg-box" style={{ background: p.color }} />{p.label}</td>
              <td className="num">{inr(p.value)}</td><td className="num muted">{((p.value / net) * 100).toFixed(1)}%</td>
            </tr>
          ))}
          {neg.map((p) => <tr key={p.label}><td><span className="lg-box" style={{ background: "#fff", border: `1px solid ${p.color}` }} />{p.label} <span className="small muted">drag</span></td><td className="num">{inr(p.value)}</td><td className="num muted">{Math.abs(p.value / net) < 0.0005 ? "<0.1%" : `${((p.value / net) * 100).toFixed(1)}%`}</td></tr>)}
        </tbody>
      </table>
    </div>
  );
}

// ----------------------------------------------------------------------------------------------------------- waterfall

/** Vertical revenue bridge: period A, each driver's change (with its 90% interval), period B. */
export function BridgeChart({ start, end, steps, labelA, labelB, maxSteps = 9, width = 960 }: { start: number; end: number; steps: BridgeStep[]; labelA: string; labelB: string; maxSteps?: number; width?: number }) {
  const [hov, setHov] = useState<number | null>(null);
  const shown = steps.slice(0, maxSteps);
  const rest = steps.slice(maxSteps);
  const bars: { label: string; v: number; lo?: number; hi?: number; kind: "total" | "step"; type?: string }[] = [
    { label: labelA, v: start, kind: "total" },
    ...shown.map((s) => ({ label: s.driver, v: s.change, lo: s.p05, hi: s.p95, kind: "step" as const, type: s.type })),
    ...(rest.length ? [{ label: `${rest.length} other drivers`, v: rest.reduce((a, s) => a + s.change, 0), kind: "step" as const }] : []),
    { label: labelB, v: end, kind: "total" },
  ];
  let run = start;
  const geo = bars.map((b, i) => {
    if (b.kind === "total") return { ...b, y0: 0, y1: b.v };
    if (i === 0) return { ...b, y0: 0, y1: b.v };
    const y0 = run; run += b.v; return { ...b, y0, y1: run };
  });
  const tops = geo.flatMap((g) => [g.y0, g.y1, ...(g.kind === "step" && g.hi != null ? [g.y0 + g.hi, g.y0 + (g.lo ?? 0)] : [])]);
  const stepVals = geo.filter((g) => g.kind === "step").flatMap((g) => [g.y0, g.y1]);
  // zoom the axis around the moving part so small changes on a big base stay visible (axis break marked)
  const lo = Math.min(...stepVals, start, end) - Math.max(...geo.filter((g) => g.kind === "step").map((g) => Math.abs(g.v)), 1) * 1.2;
  const hi = Math.max(...tops) + (Math.max(...tops) - lo) * 0.06;
  const W = width, H = 340, pad = { l: 66, r: 8, t: 26, b: 78 };
  const bw = (W - pad.l - pad.r) / geo.length;
  const Y = (v: number) => H - pad.b - ((Math.max(v, lo) - lo) / (hi - lo)) * (H - pad.t - pad.b);
  const yt = ticks(lo, hi, 4);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Revenue bridge">
      {yt.map((t) => <g key={t}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke={INK.grid} /><text x={pad.l - 8} y={Y(t) + 4} fontSize="10" textAnchor="end" fill={INK.t3}>{inr(t)}</text></g>)}
      <text x={pad.l} y={11} fontSize="10" fill={INK.t3}>Axis starts at {inr(lo)}, not zero, so the changes are readable.</text>
      {geo.map((g, i) => {
        const x = pad.l + i * bw + bw * 0.18, w = bw * 0.64;
        const col = g.kind === "total" ? INK.navy : g.v >= 0 ? INK.ok : INK.bad;
        const yTop = Y(Math.max(g.y0, g.y1)), yBot = Y(Math.min(g.y0, g.y1));
        return (
          <g key={i} onMouseEnter={() => setHov(i)} onMouseLeave={() => setHov(null)}>
            <rect x={pad.l + i * bw} y={pad.t} width={bw} height={H - pad.t - pad.b} fill="transparent" />
            <rect x={x} y={yTop} width={w} height={Math.max(yBot - yTop, 1.5)} fill={col} opacity={g.kind === "total" ? 0.9 : 0.8} rx="2" />
            {g.kind === "step" && g.lo != null && g.hi != null && <line x1={x + w / 2} x2={x + w / 2} y1={Y(g.y0 + g.lo)} y2={Y(g.y0 + g.hi)} stroke={INK.t1} strokeWidth="1.2" />}
            {i < geo.length - 1 && <line x1={x + w} x2={x + bw} y1={Y(g.y1)} y2={Y(g.y1)} stroke={INK.axis} strokeDasharray="2 2" />}
            <text x={x + w / 2} y={yTop - 5} fontSize="10" textAnchor="middle" fill={INK.t2}>{g.kind === "total" ? inr(g.v) : `${g.v >= 0 ? "+" : "−"}${inr(Math.abs(g.v))}`}</text>
            <text transform={`translate(${x + w / 2 + 3},${H - pad.b + 12}) rotate(-35)`} fontSize="10.5" textAnchor="end" fill={INK.t1}>{g.label.length > 20 ? g.label.slice(0, 19) + "…" : g.label}</text>
            {hov === i && <Tip x={x + w / 2} y={yTop} w={W} lines={[g.label, g.kind === "total" ? `Predicted revenue ${inr(g.v)}` : `Change ${g.v >= 0 ? "+" : "−"}${inr(Math.abs(g.v))}`,
              ...(g.kind === "step" && g.lo != null ? [`90% interval ${inr(g.lo)} to ${inr(g.hi!)}`] : []), ...(g.type ? [`Driver type: ${TYPE_LABEL[g.type] ?? g.type}`] : [])]} />}
          </g>
        );
      })}
    </svg>
  );
}

/** Horizontal waterfall: profit change attributed to each channel move, adding up to the plan's total. */
export function ProfitWaterfall({ steps, total }: { steps: WaterfallStep[]; total: number }) {
  const [hov, setHov] = useState<number | null>(null);
  const shown = steps.filter((s) => Math.abs(s.profit_change) > 0).slice(0, 14);
  const rest = steps.slice(shown.length).reduce((a, s) => a + s.profit_change, 0);
  const rows = [...shown.map((s) => ({ label: s.key, v: s.profit_change, spend: s.spend_change })), ...(Math.abs(rest) > 1 ? [{ label: "Other moves", v: rest, spend: NaN }] : [])];
  let run = 0;
  const geo = rows.map((r) => { const a = run; run += r.v; return { ...r, a, b: run }; });
  const all = [0, total, ...geo.flatMap((g) => [g.a, g.b])];
  const lo = Math.min(...all), hi = Math.max(...all);
  const W = 960, L = 190, R = 250, rowH = 24, top = 8;
  const H = top + (geo.length + 1) * rowH + 24;
  const X = (v: number) => L + ((v - lo) / (hi - lo || 1)) * (W - L - R);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Profit change by channel move">
      <line x1={X(0)} x2={X(0)} y1={top} y2={H - 20} stroke={INK.axis} />
      {geo.map((g, i) => {
        const y = top + i * rowH;
        const col = g.v >= 0 ? INK.ok : INK.bad;
        return (
          <g key={g.label} onMouseEnter={() => setHov(i)} onMouseLeave={() => setHov(null)}>
            <rect x={0} y={y} width={W} height={rowH} fill={hov === i ? "#f6f8ff" : "transparent"} />
            <text x={L - 8} y={y + 16} fontSize="11" textAnchor="end" fill={INK.t1}>{g.label}</text>
            <rect x={X(Math.min(g.a, g.b))} y={y + 5} width={Math.max(Math.abs(X(g.b) - X(g.a)), 1.5)} height={rowH - 10} fill={col} opacity="0.8" rx="2" />
            {i < geo.length - 1 && <line x1={X(g.b)} x2={X(g.b)} y1={y + rowH - 5} y2={y + rowH + 5} stroke={INK.axis} />}
            <text x={W - R + 8} y={y + 16} fontSize="10.5" fill={INK.t2}>{g.v >= 0 ? "+" : "−"}{inr(Math.abs(g.v))}{Number.isFinite(g.spend) ? ` · spend ${g.spend >= 0 ? "+" : "−"}${inr(Math.abs(g.spend))}` : ""}</text>
          </g>
        );
      })}
      {(() => { const y = top + geo.length * rowH; return (
        <g>
          <text x={L - 8} y={y + 16} fontSize="11" textAnchor="end" fill={INK.t1} fontWeight="600">Total profit change</text>
          <rect x={X(Math.min(0, total))} y={y + 5} width={Math.max(Math.abs(X(total) - X(0)), 1.5)} height={rowH - 10} fill={INK.navy} rx="2" />
          <text x={W - R + 8} y={y + 16} fontSize="10.5" fill={INK.t1} fontWeight="600">{total >= 0 ? "+" : "−"}{inr(Math.abs(total))}</text>
        </g>); })()}
      <text x={L} y={H - 6} fontSize="10" fill={INK.t3}>Moves applied one at a time, largest spend change first; steps add up exactly to the expected total.</text>
    </svg>
  );
}

// ----------------------------------------------------------------------------------------------------------- curves

/** Small multiples: one response curve per channel, current spend marked, beyond-history region shaded. */
export function CurveGrid({ curves, roi }: { curves: Curve[]; roi: RoiRow[] }) {
  const byKey = useMemo(() => Object.fromEntries(roi.map((r) => [r.key, r])), [roi]);
  return (
    <div className="curve-grid">
      {curves.map((c) => <MiniCurve key={c.key} c={c} r={byKey[c.key]} />)}
    </div>
  );
}

function MiniCurve({ c, r }: { c: Curve; r?: RoiRow }) {
  const [hov, setHov] = useState<number | null>(null);
  const W = 300, H = 170, pad = { l: 46, r: 8, t: 8, b: 22 };
  const pts = c.points;
  const xmax = Math.max(...pts.map((p) => p.spend), 1), ymax = Math.max(...pts.map((p) => p.p95), 1);
  const X = (v: number) => pad.l + (v / xmax) * (W - pad.l - pad.r);
  const Y = (v: number) => H - pad.b - (v / ymax) * (H - pad.t - pad.b);
  const line = (k: "p50" | "p05" | "p95") => pts.map((p, i) => `${i ? "L" : "M"}${X(p.spend).toFixed(1)},${Y(p[k]).toFixed(1)}`).join(" ");
  const band = `${line("p95")} ${[...pts].reverse().map((p) => `L${X(p.spend).toFixed(1)},${Y(p.p05).toFixed(1)}`).join(" ")} Z`;
  const cur = pts.find((p) => p.multiplier === 1);
  const beyond = pts.find((p) => p.beyond_history);
  const mpr = r?.marginal_profit_return.mean;
  const tone = mpr == null ? INK.t3 : mpr >= 1 ? INK.ok : INK.bad;
  return (
    <div className="curve-cell">
      <div className="curve-head"><strong>{c.brand} · {c.media}</strong>{mpr != null && <span style={{ color: tone }}>next ₹ returns {mpr.toFixed(2)}× profit</span>}</div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Response curve ${c.key}`} onMouseLeave={() => setHov(null)}>
        {beyond && <rect x={X(beyond.spend * 0.97)} y={pad.t} width={W - pad.r - X(beyond.spend * 0.97)} height={H - pad.t - pad.b} fill="#f3f4f6" />}
        {[0.5, 1].map((f) => <g key={f}><line x1={pad.l} x2={W - pad.r} y1={Y(f * ymax)} y2={Y(f * ymax)} stroke={INK.grid} /><text x={pad.l - 4} y={Y(f * ymax) + 3} fontSize="9" textAnchor="end" fill={INK.t3}>{inr(f * ymax)}</text></g>)}
        <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} stroke={INK.axis} />
        <path d={band} fill={INK.accent} opacity="0.12" />
        <path d={line("p50")} fill="none" stroke={INK.navy} strokeWidth="1.8" />
        {cur && <><line x1={X(cur.spend)} x2={X(cur.spend)} y1={pad.t} y2={H - pad.b} stroke={INK.accent} strokeDasharray="3 3" /><circle cx={X(cur.spend)} cy={Y(cur.p50)} r="4" fill={INK.accent} stroke="#fff" strokeWidth="2" /></>}
        <text x={pad.l} y={H - 6} fontSize="9" fill={INK.t3}>0</text>
        <text x={W - pad.r} y={H - 6} fontSize="9" textAnchor="end" fill={INK.t3}>{inr(xmax)} spend</text>
        {pts.map((p, i) => <rect key={i} x={X(p.spend) - 10} y={pad.t} width={20} height={H - pad.t - pad.b} fill="transparent" onMouseEnter={() => setHov(i)} />)}
        {hov != null && <>
          <circle cx={X(pts[hov].spend)} cy={Y(pts[hov].p50)} r="3.5" fill={INK.navy} />
          <Tip x={X(pts[hov].spend)} y={Y(pts[hov].p50)} w={W} lines={[`${pts[hov].multiplier}× last year's plan`, `Spend ${inr(pts[hov].spend)}`, `Revenue ${inr(pts[hov].p50)}`, `90%: ${inr(pts[hov].p05)}–${inr(pts[hov].p95)}`]} />
        </>}
      </svg>
    </div>
  );
}

// ----------------------------------------------------------------------------------------------------------- bubble

/** Average vs marginal return per channel. Size = spend, colour = brand. Profit view has breakeven quadrants at 1.0x. */
export function ReturnBubble({ rows, brands, view }: { rows: RoiRow[]; brands: string[]; view: "profit" | "roas" }) {
  const [hov, setHov] = useState<string | null>(null);
  const xv = (r: RoiRow) => (view === "profit" ? r.profit_return.mean : r.roas.mean);
  const yv = (r: RoiRow) => (view === "profit" ? r.marginal_profit_return.mean : r.mroas.mean);
  const W = 960, H = 440, pad = { l: 60, r: 24, t: 18, b: 44 };
  // square-root axes: most channels sit well below breakeven; a linear axis piles them into one corner
  const xmax = Math.max(...rows.map(xv), 1.2) * 1.08, ymax = Math.max(...rows.map(yv), 1.2) * 1.08;
  const X = (v: number) => pad.l + Math.sqrt(Math.max(v, 0) / xmax) * (W - pad.l - pad.r);
  const Y = (v: number) => H - pad.b - Math.sqrt(Math.max(v, 0) / ymax) * (H - pad.t - pad.b);
  const smax = Math.max(...rows.map((r) => r.spend), 1);
  const rad = (s: number) => 4 + Math.sqrt(s / smax) * 18;
  const sorted = [...rows].sort((a, b) => b.spend - a.spend);
  // greedy labels: biggest spend first, skip any label that would collide with one already placed
  const placed: { x: number; y: number; w: number }[] = [];
  const labelled = new Set<string>();
  for (const r of sorted) {
    const t = r.key.replace("@", " · "), w = t.length * 5.6, x = X(xv(r)), y = Y(yv(r)) - rad(r.spend) - 4;
    if (placed.some((p) => Math.abs(p.x - x) < (p.w + w) / 2 + 4 && Math.abs(p.y - y) < 12)) continue;
    placed.push({ x, y, w }); labelled.add(r.key);
  }
  const xt = [0, 0.25, 0.5, 1, 2, 3, 4, 6, 8].filter((t) => t <= xmax), yt = [0, 0.25, 0.5, 1, 2, 3, 4, 6, 8].filter((t) => t <= ymax);
  const h = rows.find((r) => r.key === hov);
  return (
    <div>
      <Legend items={brands.map((b) => ({ label: `Brand ${b}`, color: brandColor(brands, b), kind: "dot" as const }))} />
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Average versus marginal return by channel">
        {view === "profit" && <>
          <rect x={X(1)} y={pad.t} width={W - pad.r - X(1)} height={Y(1) - pad.t} fill="#eef8f3" />
          <rect x={pad.l} y={Y(1)} width={X(1) - pad.l} height={H - pad.b - Y(1)} fill="#fdf1f0" />
        </>}
        {xt.map((t) => <g key={`x${t}`}><line x1={X(t)} x2={X(t)} y1={pad.t} y2={H - pad.b} stroke={INK.grid} /><text x={X(t)} y={H - pad.b + 14} fontSize="10" textAnchor="middle" fill={INK.t3}>{t}×</text></g>)}
        {yt.map((t) => <g key={`y${t}`}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke={INK.grid} /><text x={pad.l - 6} y={Y(t) + 4} fontSize="10" textAnchor="end" fill={INK.t3}>{t}×</text></g>)}
        <line x1={X(1)} x2={X(1)} y1={pad.t} y2={H - pad.b} stroke={INK.navy} strokeDasharray="4 3" />
        <line x1={pad.l} x2={W - pad.r} y1={Y(1)} y2={Y(1)} stroke={INK.navy} strokeDasharray="4 3" />
        <text x={(W + pad.l) / 2} y={H - 8} fontSize="11" textAnchor="middle" fill={INK.t2}>{view === "profit" ? "Average profit return (contribution profit per rupee of media)" : "ROAS (revenue per rupee of media)"}</text>
        <text transform={`translate(14,${(H - pad.b + pad.t) / 2}) rotate(-90)`} fontSize="11" textAnchor="middle" fill={INK.t2}>{view === "profit" ? "Marginal profit return (next rupee)" : "Marginal ROAS (next rupee)"}</text>
        {sorted.map((r) => (
          <g key={r.key} onMouseEnter={() => setHov(r.key)} onMouseLeave={() => setHov(null)}>
            <circle cx={X(xv(r))} cy={Y(yv(r))} r={rad(r.spend)} fill={brandColor(brands, r.brand)} opacity={hov && hov !== r.key ? 0.25 : 0.72} stroke="#fff" strokeWidth="2" />
            {(labelled.has(r.key) || hov === r.key) && <text x={X(xv(r))} y={Y(yv(r)) - rad(r.spend) - 4} fontSize="10" textAnchor="middle" fill={INK.t1}>{r.key.replace("@", " · ")}</text>}
          </g>
        ))}
        {h && <Tip x={X(xv(h))} y={Y(yv(h))} w={W} lines={[h.key, `Spend ${inr(h.spend)}`, `ROAS ${h.roas.mean.toFixed(2)}× [${h.roas.p05.toFixed(2)}–${h.roas.p95.toFixed(2)}]`,
          `mROAS ${h.mroas.mean.toFixed(2)}×`, `Profit return ${h.profit_return.mean.toFixed(2)}× · marginal ${h.marginal_profit_return.mean.toFixed(2)}×`, `P(profitable) ${Math.round(h.p_profitable * 100)}%`]} />}
      </svg>
      {view === "profit" && <div className="quad-key">
        <span><b style={{ color: INK.ok }}>Top right · scale up:</b> profitable on average and the next rupee still pays back</span>
        <span><b style={{ color: INK.warn }}>Bottom right · hold:</b> profitable on average, saturated at the margin</span>
        <span><b style={{ color: INK.warn }}>Top left · test and grow:</b> the next rupee pays back, the average does not yet</span>
        <span><b style={{ color: INK.bad }}>Bottom left · cut or rework:</b> below breakeven on both</span>
      </div>}
      <div className="small muted">{view === "profit"
        ? "Square-root axes so the many low-return channels stay readable. Breakeven is 1.0× on both axes because returns are already net of each channel's effective margin. Bubble size is spend; points are posterior means (see the ROI tab for 90% intervals)."
        : "Each channel has its own breakeven ROAS (1 / effective margin), so ROAS quadrants are not drawn; switch to the profit view for a common breakeven."}</div>
    </div>
  );
}

// ----------------------------------------------------------------------------------------------------------- share

/** Share of spend vs share of media effect, per channel (a Robyn-style efficiency read). */
export function ShareCompare({ rows }: { rows: { label: string; spend: number; effect: number }[] }) {
  const ts = rows.reduce((a, r) => a + r.spend, 0) || 1, te = rows.reduce((a, r) => a + Math.max(r.effect, 0), 0) || 1;
  const data = rows.map((r) => ({ ...r, s: r.spend / ts, e: Math.max(r.effect, 0) / te })).sort((a, b) => b.s - a.s);
  const W = 960, L = 190, R = 150, rowH = 24, top = 4;
  const H = top + data.length * rowH + 6;
  const m = Math.max(...data.flatMap((d) => [d.s, d.e]), 0.01);
  const X = (v: number) => (v / m) * (W - L - R - 110);
  return (
    <div>
      <Legend items={[{ label: "Share of media spend", color: "#cfd6de" }, { label: "Share of media-driven revenue", color: INK.accent }]} />
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Share of spend versus share of effect">
        {data.map((d, i) => {
          const y = top + i * rowH, ratio = d.s ? d.e / d.s : 0;
          return (
            <g key={d.label}>
              <title>{`${d.label}: ${(d.s * 100).toFixed(1)}% of spend, ${(d.e * 100).toFixed(1)}% of effect`}</title>
              <text x={L - 8} y={y + 15} fontSize="11" textAnchor="end" fill={INK.t1}>{d.label}</text>
              <rect x={L} y={y + 3} width={Math.max(X(d.s), 1)} height="8" fill="#cfd6de" rx="2" />
              <rect x={L} y={y + 12} width={Math.max(X(d.e), 1)} height="8" fill={INK.accent} rx="2" />
              <text x={L + Math.max(X(d.s), X(d.e)) + 6} y={y + 15} fontSize="10.5" fill={INK.t2}>{(d.s * 100).toFixed(1)}% → {(d.e * 100).toFixed(1)}%</text>
              <text x={W - 8} y={y + 15} fontSize="10.5" textAnchor="end" fill={ratio >= 1.2 ? INK.ok : ratio <= 0.8 ? INK.bad : INK.t3}>{ratio >= 1.2 ? "over-delivers" : ratio <= 0.8 ? "under-delivers" : "in line"} ({ratio.toFixed(2)})</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ----------------------------------------------------------------------------------------------------------- frontier

/** Budget frontier: net profit after media spend at each total budget, best allocation at every point. */
export function FrontierChart({ points, current, best }: { points: FrontierPoint[]; current: FrontierPoint | null; best: FrontierPoint | null }) {
  const [hov, setHov] = useState<number | null>(null);
  const W = 960, H = 300, pad = { l: 72, r: 20, t: 24, b: 40 };
  const xs = points.map((p) => p.spend), ys = points.map((p) => p.net);
  const xmin = Math.min(...xs) * 0.95, xmax = Math.max(...xs) * 1.03;
  const ylo = Math.min(...ys), yhi = Math.max(...ys), yp = (yhi - ylo || 1) * 0.15;
  const X = (v: number) => pad.l + ((v - xmin) / (xmax - xmin)) * (W - pad.l - pad.r);
  const Y = (v: number) => H - pad.b - ((v - (ylo - yp)) / (yhi - ylo + 2 * yp)) * (H - pad.t - pad.b);
  const isCur = (p: FrontierPoint) => current != null && p.scale === current.scale;
  const isBest = (p: FrontierPoint) => best != null && p.scale === best.scale;
  const anchor = (x: number) => (x < pad.l + 80 ? "start" : x > W - pad.r - 80 ? "end" : "middle");
  const d = points.map((p, i) => `${i ? "L" : "M"}${X(p.spend).toFixed(1)},${Y(p.net).toFixed(1)}`).join(" ");
  const yt = ticks(ylo - yp, yhi + yp, 4), xt = ticks(xmin, xmax, 6);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Budget frontier" onMouseLeave={() => setHov(null)}>
      {yt.map((t) => <g key={t}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke={INK.grid} /><text x={pad.l - 8} y={Y(t) + 4} fontSize="10" textAnchor="end" fill={INK.t3}>{inr(t)}</text></g>)}
      {xt.map((t) => <text key={t} x={X(t)} y={H - pad.b + 14} fontSize="10" textAnchor="middle" fill={INK.t3}>{inr(t)}</text>)}
      <text x={(W + pad.l) / 2} y={H - 6} fontSize="11" textAnchor="middle" fill={INK.t2}>Total media budget for the plan quarter (each point re-optimised)</text>
      <path d={d} fill="none" stroke={INK.navy} strokeWidth="2" />
      {points.map((p, i) => (
        <g key={p.scale} onMouseEnter={() => setHov(i)}>
          <circle cx={X(p.spend)} cy={Y(p.net)} r="12" fill="transparent" />
          <circle cx={X(p.spend)} cy={Y(p.net)} r={isCur(p) || isBest(p) ? 6 : 3.5} fill={isBest(p) ? INK.ok : isCur(p) ? INK.accent : INK.navy} stroke="#fff" strokeWidth="2" />
        </g>
      ))}
      {current && <text x={X(current.spend)} y={Y(current.net) - 12} fontSize="10.5" textAnchor={anchor(X(current.spend))} fill={INK.t1}>Last year's budget</text>}
      {best && best.scale !== current?.scale && <text x={X(best.spend)} y={Y(best.net) + 20} fontSize="10.5" textAnchor={anchor(X(best.spend))} fill={INK.t1}>Highest net profit</text>}
      {hov != null && <Tip x={X(points[hov].spend)} y={Y(points[hov].net)} w={W} lines={[`${points[hov].scale}× last year's budget`, `Spend ${inr(points[hov].spend)}`,
        `Contribution profit ${inr(points[hov].profit)}`, `Net after media ${inr(points[hov].net)}`, `Revenue ${inr(points[hov].revenue)}`]} />}
    </svg>
  );
}


// ----------------------------------------------------------------------------------------------------------- calibration

export interface CalRow { key: string; study: { estimate: number; low: number | null; high: number | null };
  before: { mean: number | null; p05: number | null; p95: number | null }; after: { mean: number; p05: number; p95: number }; true_roas: number | null }

/** Calibration before / after: ROAS interval before and after the lift study, against the study's own interval (and the truth on synthetic runs). */
export function CalibrationChart({ rows }: { rows: CalRow[] }) {
  const W = 960, L = 170, R = 30, rowH = 74, top = 10;
  const H = top + rows.length * rowH + 28;
  const vals = rows.flatMap((r) => [r.before.p95 ?? 0, r.after.p95, r.study.high ?? r.study.estimate, r.true_roas ?? 0]);
  const max = Math.max(...vals, 1) * 1.08;
  const X = (v: number) => L + (Math.max(v, 0) / max) * (W - L - R);
  const tk = ticks(0, max, 6);
  return (
    <div>
      <Legend items={[{ label: "Before calibration", color: "#9aa5b1", kind: "line" }, { label: "After calibration", color: INK.accent, kind: "line" },
        { label: "Lift study interval", color: "#cdebdc" }, ...(rows.some((r) => r.true_roas != null) ? [{ label: "True ROAS (synthetic)", color: INK.t1, kind: "dash" as const }] : [])]} />
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="ROAS before and after calibration">
        {tk.map((t) => <g key={t}><line x1={X(t)} x2={X(t)} y1={top} y2={H - 24} stroke={INK.grid} /><text x={X(t)} y={H - 8} fontSize="10" textAnchor="middle" fill={INK.t3}>{t}×</text></g>)}
        {rows.map((r, i) => {
          const y = top + i * rowH;
          const lo = r.study.low ?? r.study.estimate, hi = r.study.high ?? r.study.estimate;
          return (
            <g key={r.key}>
              <rect x={X(lo)} y={y + 4} width={Math.max(X(hi) - X(lo), 2)} height={rowH - 14} fill="#cdebdc" rx="3" />
              <text x={L - 10} y={y + rowH / 2} fontSize="12" textAnchor="end" fill={INK.t1} fontWeight="600">{r.key}</text>
              {r.before.mean != null && <g>
                <line x1={X(r.before.p05 ?? r.before.mean)} x2={X(r.before.p95 ?? r.before.mean)} y1={y + 20} y2={y + 20} stroke="#9aa5b1" strokeWidth="2.5" strokeLinecap="round" />
                <circle cx={X(r.before.mean)} cy={y + 20} r="5" fill="#9aa5b1"><title>{`Before: ${r.before.mean.toFixed(2)}× [${(r.before.p05 ?? 0).toFixed(2)}–${(r.before.p95 ?? 0).toFixed(2)}]`}</title></circle>
                <text x={X(r.before.p95 ?? r.before.mean) + 8} y={y + 24} fontSize="10.5" fill={INK.t2}>before {r.before.mean.toFixed(2)}×</text>
              </g>}
              <line x1={X(r.after.p05)} x2={X(r.after.p95)} y1={y + 42} y2={y + 42} stroke={INK.accent} strokeWidth="2.5" strokeLinecap="round" />
              <circle cx={X(r.after.mean)} cy={y + 42} r="5" fill={INK.accent}><title>{`After: ${r.after.mean.toFixed(2)}× [${r.after.p05.toFixed(2)}–${r.after.p95.toFixed(2)}]`}</title></circle>
              <text x={X(r.after.p95) + 8} y={y + 46} fontSize="10.5" fill={INK.t2}>after {r.after.mean.toFixed(2)}×</text>
              {r.true_roas != null && <line x1={X(r.true_roas)} x2={X(r.true_roas)} y1={y + 4} y2={y + rowH - 10} stroke={INK.t1} strokeDasharray="3 2" strokeWidth="1.5"><title>{`True ROAS ${r.true_roas.toFixed(2)}×`}</title></line>}
              <text x={X(hi) + 0} y={y + rowH - 2} fontSize="10" textAnchor="end" fill={INK.ok}>study {r.study.estimate}× [{lo}–{hi}]</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
