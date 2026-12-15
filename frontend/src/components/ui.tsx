import { Component, type ErrorInfo, type ReactNode } from "react";
import { ApiError } from "../api/client";
import type { Source, StageStatus } from "../api/types";
import { useUi } from "../state/ui";

export function Card({ title, actions, children, pad = true }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; pad?: boolean }) {
  return (
    <section className="card">
      {(title || actions) && (
        <div className="card-head">
          {typeof title === "string" ? <h2>{title}</h2> : title}
          <div className="row">{actions}</div>
        </div>
      )}
      {pad ? <div className="card-body">{children}</div> : children}
    </section>
  );
}

export function PageHead({ title, subtitle, actions }: { title: string; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <h1>{title}</h1>
        {subtitle && <p>{subtitle}</p>}
      </div>
      <div className="row">{actions}</div>
    </div>
  );
}

export function Kpi({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="card kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {note && <div className="kpi-note">{note}</div>}
    </div>
  );
}

type Tone = "ok" | "warn" | "bad" | "info" | "neutral" | "accent" | "outline";
export const Badge = ({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) => <span className={`badge b-${tone}`}>{children}</span>;

const STAGE_TONE: Record<string, Tone> = { ok: "ok", warn: "warn", blocked: "bad", running: "info", pending: "neutral" };
const STAGE_TEXT: Record<string, string> = { ok: "Complete", warn: "Needs review", blocked: "Blocked", running: "Running", pending: "Not started" };
export const StageBadge = ({ status }: { status: StageStatus | string }) => <Badge tone={STAGE_TONE[status] ?? "neutral"}>{STAGE_TEXT[status] ?? status}</Badge>;

const SEV_TONE: Record<string, Tone> = { blocker: "bad", warn: "warn", info: "info" };
export const SeverityBadge = ({ severity }: { severity: string }) => <Badge tone={SEV_TONE[severity] ?? "neutral"}>{severity}</Badge>;

export const TierBadge = ({ tier }: { tier: number }) =>
  tier === 2 ? <Badge tone="accent">Tier 2 · approval</Badge> : tier === 1 ? <Badge tone="outline">Tier 1 · auto with proof</Badge> : <Badge tone="outline">Tier 0 · read-only</Badge>;

const SRC_TONE: Record<string, Tone> = { live: "ok", replay: "warn", fallback: "warn", deterministic: "neutral" };
const SRC_TEXT: Record<string, string> = { live: "Live LLM", replay: "Replay", fallback: "Fallback", deterministic: "Deterministic" };
export const SourceBadge = ({ source }: { source: Source | string }) => <Badge tone={SRC_TONE[source] ?? "neutral"}>{SRC_TEXT[source] ?? source}</Badge>;

export const Spinner = () => <span className="spinner" aria-label="Loading" />;

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}

export function ErrorNotice({ error }: { error: unknown }) {
  if (!error) return null;
  const e = error instanceof ApiError ? error : null;
  return (
    <div className="notice notice-bad">
      <strong>{e ? e.message : "Something went wrong."}</strong>
      {e?.fix && <div style={{ marginTop: 4 }}>{e.fix}</div>}
      {e && <div className="small mono" style={{ marginTop: 6, opacity: 0.7 }}>{e.code}</div>}
    </div>
  );
}

export function Loading({ what = "Loading" }: { what?: string }) {
  return <div className="empty"><Spinner /> <span style={{ marginLeft: 8 }}>{what}</span></div>;
}

export function Toasts() {
  const { toasts, dismiss } = useUi();
  return (
    <div className="toast-host">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.error ? "err" : ""}`} onClick={() => dismiss(t.id)}>{t.text}</div>
      ))}
    </div>
  );
}

/** Contains a render failure to one panel; the rest of the workspace keeps working. */
export class ErrorBoundary extends Component<{ children: ReactNode; label?: string }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Panel error", error, info.componentStack);
  }
  render() {
    if (this.state.error) {
      return (
        <div className="notice notice-bad">
          <strong>{this.props.label ?? "This panel"} could not be displayed.</strong>
          <div style={{ marginTop: 4 }}>The rest of the workspace is unaffected. Reload the page to retry.</div>
          <div className="small mono" style={{ marginTop: 6 }}>{this.state.error.message}</div>
          <button className="btn btn-sm" style={{ marginTop: 10 }} onClick={() => this.setState({ error: null })}>Retry</button>
        </div>
      );
    }
    return this.props.children;
  }
}

export function fmt(n: unknown, digits = 0): string {
  if (typeof n !== "number" || !Number.isFinite(n)) return n === null || n === undefined ? "–" : String(n);
  return n.toLocaleString("en-IN", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function inr(n: unknown): string {
  if (typeof n !== "number" || !Number.isFinite(n)) return "–";
  const sign = n < 0 ? "−" : "";
  const a = Math.abs(n);
  if (a >= 1e7) return `${sign}₹${(a / 1e7).toFixed(2)} Cr`;
  if (a >= 1e5) return `${sign}₹${(a / 1e5).toFixed(2)} L`;
  return `${sign}₹${fmt(a)}`;
}

export function useNotifyError() {
  const notify = useUi((s) => s.notify);
  return (e: unknown) => notify(e instanceof ApiError ? `${e.message}${e.fix ? ` ${e.fix}` : ""}` : "Action failed.", true);
}
