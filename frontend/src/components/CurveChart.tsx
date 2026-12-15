import type { CurvePoint } from "../api/types";
import { inr } from "./ui";

/** Response curve: incremental revenue vs spend, 90% band, current spend marked, beyond-history region shaded. */
export function CurveChart({ points, height = 240 }: { points: CurvePoint[]; height?: number }) {
  const W = 640, H = height, pad = { l: 64, r: 16, t: 12, b: 36 };
  if (points.length < 2) return null;
  const xs = points.map((p) => p.spend), ymax = Math.max(...points.map((p) => p.p95), 1);
  const xmax = Math.max(...xs, 1);
  const X = (v: number) => pad.l + (v / xmax) * (W - pad.l - pad.r);
  const Y = (v: number) => H - pad.b - (v / ymax) * (H - pad.t - pad.b);
  const line = (k: "p50" | "p05" | "p95") => points.map((p, i) => `${i ? "L" : "M"}${X(p.spend).toFixed(1)},${Y(p[k]).toFixed(1)}`).join(" ");
  const band = `${line("p95")} ${[...points].reverse().map((p) => `L${X(p.spend).toFixed(1)},${Y(p.p05).toFixed(1)}`).join(" ")} Z`;
  const cur = points.find((p) => p.multiplier === 1);
  const hist = points.find((p) => p.beyond_history);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * ymax);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Response curve">
      {hist && <rect x={X(hist.spend * 0.96)} y={pad.t} width={W - pad.r - X(hist.spend * 0.96)} height={H - pad.t - pad.b} fill="#f3f4f6" />}
      {ticks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke="#eef1f4" />
          <text x={pad.l - 8} y={Y(t) + 4} fontSize="10" textAnchor="end" fill="#7b8692">{inr(t)}</text>
        </g>
      ))}
      <path d={band} fill="#2251ff" opacity="0.12" />
      <path d={line("p50")} fill="none" stroke="#051c2c" strokeWidth="2" />
      {cur && <>
        <line x1={X(cur.spend)} x2={X(cur.spend)} y1={pad.t} y2={H - pad.b} stroke="#2251ff" strokeDasharray="4 3" />
        <text x={X(cur.spend) + 4} y={pad.t + 12} fontSize="10" fill="#2251ff">current spend</text>
      </>}
      {hist && <text x={W - pad.r - 4} y={pad.t + 12} fontSize="10" textAnchor="end" fill="#7b8692">beyond historical range</text>}
      {points.map((p) => <text key={p.multiplier} x={X(p.spend)} y={H - pad.b + 16} fontSize="10" textAnchor="middle" fill="#7b8692">{p.multiplier}×</text>)}
      <text x={(W + pad.l) / 2} y={H - 4} fontSize="10" textAnchor="middle" fill="#4a5560">spend relative to the historical plan (flighting pattern kept)</text>
    </svg>
  );
}
