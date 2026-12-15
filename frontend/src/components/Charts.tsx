/**
 * Small, dependency-free SVG charts in the workbench style. Every number drawn comes from an API response;
 * nothing is computed for display that the backend did not return.
 */
import type { ReactNode } from "react";

const C = { navy: "#051c2c", accent: "#2251ff", ok: "#1b7f5a", bad: "#b42318", warn: "#9a6700", grid: "#e3e7eb", ink3: "#7b8692" };

export interface IntervalRow { label: string; mean: number; lo: number; hi: number; ref?: number | null; note?: string }

/** Horizontal point-and-interval chart. Rows whose whole interval clears their reference line are green, below are red. */
export function IntervalChart({ rows, refLabel = "breakeven", unit = "×", height = 22 }: { rows: IntervalRow[]; refLabel?: string; unit?: string; height?: number }) {
  if (!rows.length) return null;
  const W = 640, L = 170, R = 60, top = 24;
  const H = top + rows.length * height + 26;
  const maxV = Math.max(...rows.map((r) => Math.max(r.hi, r.ref ?? 0)), 0.5) * 1.05;
  const X = (v: number) => L + (Math.max(0, v) / maxV) * (W - L - R);
  const ticks = niceTicks(maxV);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Estimates with 90% intervals">
      {ticks.map((t) => <g key={t}><line x1={X(t)} x2={X(t)} y1={top - 6} y2={H - 22} stroke={C.grid} /><text x={X(t)} y={H - 8} fontSize="10" textAnchor="middle" fill={C.ink3}>{t}{unit}</text></g>)}
      {rows.map((r, i) => {
        const y = top + i * height + height / 2;
        const ref = r.ref ?? null;
        const col = ref == null ? C.accent : r.lo > ref ? C.ok : r.hi < ref ? C.bad : C.warn;
        return (
          <g key={r.label}>
            <text x={L - 8} y={y + 4} fontSize="11" textAnchor="end" fill="#1a1f24">{r.label}</text>
            {ref != null && <line x1={X(ref)} x2={X(ref)} y1={y - height / 2 + 3} y2={y + height / 2 - 3} stroke={C.navy} strokeDasharray="2 2" />}
            <line x1={X(r.lo)} x2={X(r.hi)} y1={y} y2={y} stroke={col} strokeWidth="2.5" strokeLinecap="round" opacity="0.8" />
            <circle cx={X(r.mean)} cy={y} r="4.2" fill={col} />
            <text x={W - R + 6} y={y + 4} fontSize="10.5" fill={C.ink3}>{r.mean.toFixed(2)}{unit}</text>
          </g>
        );
      })}
      <text x={L} y={12} fontSize="10" fill={C.ink3}>● mean, line = 90% interval{rows.some((r) => r.ref != null) ? `, dashes = ${refLabel}` : ""}</text>
    </svg>
  );
}

/** Before / after bars per channel (spend), sorted by the size of the move. */
export function ChangeBars({ rows, fmt }: { rows: { label: string; before: number; after: number; flag?: string }[]; fmt: (v: number) => string }) {
  if (!rows.length) return null;
  const W = 640, L = 170, R = 110, rowH = 24, top = 22;
  const H = top + rows.length * rowH + 8;
  const maxV = Math.max(...rows.flatMap((r) => [r.before, r.after]), 1);
  const X = (v: number) => (v / maxV) * (W - L - R);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Spend by channel, last year vs plan">
      <g fontSize="10" fill={C.ink3}><rect x={L} y={4} width="10" height="8" fill="#cfd6de" /><text x={L + 14} y={12}>last year</text>
        <rect x={L + 80} y={4} width="10" height="8" fill={C.accent} /><text x={L + 94} y={12}>plan</text></g>
      {rows.map((r, i) => {
        const y = top + i * rowH;
        const d = r.after - r.before;
        const pct = r.before ? (d / r.before) * 100 : 0;
        return (
          <g key={r.label}>
            <text x={L - 8} y={y + 13} fontSize="11" textAnchor="end" fill="#1a1f24">{r.label}</text>
            <rect x={L} y={y + 2} width={X(r.before)} height="8" fill="#cfd6de" rx="1" />
            <rect x={L} y={y + 11} width={X(r.after)} height="8" fill={d > 0 ? C.accent : d < 0 ? "#8aa0ff" : C.accent} rx="1" />
            <text x={L + X(Math.max(r.before, r.after)) + 6} y={y + 15} fontSize="10.5" fill={Math.abs(pct) < 0.5 ? C.ink3 : d > 0 ? C.ok : C.bad}>
              {Math.abs(pct) < 0.5 ? "held" : `${pct > 0 ? "+" : ""}${pct.toFixed(0)}%`} · {fmt(r.after)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** One distribution summarised as a 90% range with its mean, against zero: "is the gain proven?" */
export function RangeBar({ p05, mean, p95, fmt, label }: { p05: number; mean: number; p95: number; fmt: (v: number) => string; label: string }) {
  const W = 640, H = 70, L = 20, R = 20;
  const lo = Math.min(p05, 0), hi = Math.max(p95, 0);
  const span = hi - lo || 1;
  const X = (v: number) => L + ((v - lo) / span) * (W - L - R);
  const proven = p05 > 0;
  const col = proven ? C.ok : C.warn;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={label}>
      <text x={L} y={12} fontSize="11" fill="#1a1f24">{label}</text>
      <line x1={X(0)} x2={X(0)} y1={20} y2={50} stroke={C.navy} strokeDasharray="3 2" />
      <text x={X(0) - 4} y={47} fontSize="10" textAnchor="end" fill={C.navy}>0</text>
      <rect x={X(p05)} y={28} width={Math.max(X(p95) - X(p05), 2)} height="14" rx="7" fill={col} opacity="0.25" />
      <circle cx={X(mean)} cy={35} r="6" fill={col} />
      <text x={X(p05)} y={64} fontSize="10" textAnchor="middle" fill={C.ink3}>{fmt(p05)}</text>
      <text x={X(p95)} y={64} fontSize="10" textAnchor="middle" fill={C.ink3}>{fmt(p95)}</text>
      <text x={Math.min(X(mean) + 10, W - 160)} y={24} fontSize="10.5" fill={col}>{proven ? "gain proven at 90%" : "interval includes zero: not proven"}</text>
    </svg>
  );
}

/** Horizontal stacked share bar (e.g. revenue drivers by type). */
export function ShareBar({ parts }: { parts: { label: string; value: number; color: string }[] }) {
  const tot = parts.reduce((a, p) => a + Math.max(p.value, 0), 0) || 1;
  let x = 0;
  return (
    <div>
      <div style={{ display: "flex", height: 16, borderRadius: 3, overflow: "hidden", border: "1px solid var(--line)" }}>
        {parts.map((p) => { const w = (Math.max(p.value, 0) / tot) * 100; x += w; return <div key={p.label} title={`${p.label} ${w.toFixed(1)}%`} style={{ width: `${w}%`, background: p.color }} />; })}
      </div>
      <div className="row small" style={{ marginTop: 6, gap: 12 }}>
        {parts.map((p) => <span key={p.label}><span style={{ display: "inline-block", width: 9, height: 9, background: p.color, marginRight: 5, borderRadius: 2 }} />{p.label} {((Math.max(p.value, 0) / tot) * 100).toFixed(1)}%</span>)}
      </div>
    </div>
  );
}

/** "How this agent works" strip: the loop, with the deterministic gates marked. */
export function AgentStrip({ steps }: { steps: { label: string; kind: "llm" | "det" | "human" }[] }) {
  const tone = { llm: "agent-step-llm", det: "agent-step-det", human: "agent-step-human" } as const;
  return (
    <div className="agent-strip">
      {steps.map((s, i) => (
        <span key={i} className="agent-strip-item">
          <span className={`agent-step ${tone[s.kind]}`}>{s.label}</span>
          {i < steps.length - 1 && <span className="agent-arrow">→</span>}
        </span>
      ))}
      <span className="agent-legend"><span className="agent-step agent-step-llm">LLM</span><span className="agent-step agent-step-det">deterministic</span><span className="agent-step agent-step-human">human</span></span>
    </div>
  );
}

export function AgentTitle({ name, role }: { name: string; role: ReactNode }) {
  return <div className="agent-title"><span className="agent-name">{name}</span><span className="agent-badge">Agent-assisted</span><span className="agent-role">{role}</span></div>;
}

function niceTicks(max: number): number[] {
  const step = max <= 1 ? 0.25 : max <= 3 ? 0.5 : max <= 6 ? 1 : max <= 12 ? 2 : 5;
  const out = [];
  for (let v = 0; v <= max + 1e-9; v += step) out.push(+v.toFixed(2));
  return out;
}
