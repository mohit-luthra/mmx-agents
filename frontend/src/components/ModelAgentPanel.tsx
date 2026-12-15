import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { keys, useAgentRuns, useCalibrationActions, useCalibrations, useHealth, useModels, useRunAction } from "../api/hooks";
import type { AgentRun, CalibrationProposal, LiftStudy, RoiRow } from "../api/types";
import { Badge, Card, Empty, SourceBadge, Spinner, useNotifyError } from "./ui";
import { AgentStrip } from "./Charts";
import { useUi } from "../state/ui";

const STATUS_TONE = { running: "info", completed: "ok", escalated: "warn", failed: "bad" } as const;
const STEP_TONE = { pass: "ok", warn: "warn", fail: "bad", info: "info" } as const;

/** Model Agent: one change at a time, locked scorecard decides, champion choice stays with the human. */
export function ModelAgentPanel({ runId }: { runId: string }) {
  const first = useAgentRuns(runId, false);
  const running = (first.data ?? []).some((a) => a.agent === "model_agent" && a.status === "running");
  const runs = useAgentRuns(runId, running);
  const act = useRunAction(runId);
  const health = useHealth();
  const onError = useNotifyError();
  const qc = useQueryClient();
  const list = (runs.data ?? first.data ?? []).filter((a) => a.agent === "model_agent");
  const latest: AgentRun | undefined = list[list.length - 1];
  const prev = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (latest) qc.invalidateQueries({ queryKey: keys.models(runId) });
    prev.current = latest?.status;
  }, [latest?.events.length, latest?.status, qc, runId]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <Card title={<div className="row"><h2>Model Agent</h2>{latest && <Badge tone={STATUS_TONE[latest.status as keyof typeof STATUS_TONE] ?? "neutral"}>{latest.status}</Badge>}</div>}
      actions={<button className="btn btn-accent" disabled={running || act.startAgent.isPending} onClick={() => act.startAgent.mutate("model_agent", { onError })}>
        {running ? <><Spinner /> Running</> : latest ? "Run again" : "Start Model Agent"}</button>}>
      <AgentStrip steps={[{ label: "Read locked scorecard", kind: "det" }, { label: "Rules propose one-change candidates", kind: "det" },
        { label: "LLM orders and explains", kind: "llm" }, { label: "Refit as a new version", kind: "det" }, { label: "Scorecard keeps or rejects", kind: "det" },
        { label: "You choose the champion", kind: "human" }]} />
      <div className="small muted" style={{ marginBottom: 10 }}>
        Reads the locked scorecard, proposes exactly one change (sampler settings, one Fourier harmonic, or the fallback specification), refits it as a new version and keeps it only if
        the scorecard improves. Up to 2 experiments, each a full quick refit (about 12 minutes each on a laptop). Collinearity and prior-dominated channels cannot be fixed by refitting: it recommends a lift study or a geo test.
        {health.data?.llm.available ? ` Planning: ${health.data.llm.provider} live.` : " LLM off: fixed, pre-declared candidate order."}
      </div>
      {!latest ? <Empty>The Model Agent has not run yet.</Empty> : (
        <>
          <div className="transcript" style={{ maxHeight: 340, overflow: "auto", border: "1px solid var(--line)", borderRadius: 4 }}>
            {latest.events.map((e) => (
              <div className="ev" key={e.seq}><span className="ev-seq">{e.seq}</span><span className="ev-kind">{e.kind}</span><span><SourceBadge source={e.source} /></span><span>{e.message}</span></div>
            ))}
          </div>
          {latest.brief && (
            <div className="notice notice-warn" style={{ marginTop: 10 }}>
              <strong>{latest.brief.reason}</strong>
              {latest.brief.tried.length > 0 && <div className="small" style={{ marginTop: 4 }}>Experiment log: {latest.brief.tried.join(" · ")}</div>}
              <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>{latest.brief.options.map((o, i) => <li key={i}>{o}</li>)}</ul>
            </div>
          )}
        </>
      )}
    </Card>
  );
}

const EMPTY: LiftStudy = { key: "", estimand: "incremental_roas", estimate: 1.6, ci_low: 1.1, ci_high: 2.3, ci_level: 0.9, start: null, end: null, test_spend_inr: null, source: "" };

/** Calibration protocol (design 9.4a): estimand check -> overlap -> prior from the study's interval -> human approves exact prior -> refit. */
export function CalibrationPanel({ runId, roi }: { runId: string; roi: RoiRow[] }) {
  const cals = useCalibrations(runId);
  const act = useCalibrationActions(runId);
  const models = useModels(runId);
  const notify = useUi((s) => s.notify);
  const onError = useNotifyError();
  const [s, setS] = useState<LiftStudy>({ ...EMPTY, key: roi.find((r) => r.key.endsWith(":YOUTUBE"))?.key ?? roi[0]?.key ?? "" });
  const list = (cals.data ?? []).slice().reverse();
  const approved = list.filter((c) => c.status === "approved");
  const busy = (models.data ?? []).some((m) => m.status === "running" || m.status === "queued");
  const set = (p: Partial<LiftStudy>) => setS((x) => ({ ...x, ...p }));

  return (
    <Card title={<div className="row"><h2>Calibration</h2><Badge tone="accent">Tier 2 · you approve the exact prior</Badge></div>}>
      <div className="small muted" style={{ marginBottom: 10 }}>Bring an experiment (geo holdout, conversion-lift study). The agent checks what it measured, whether it overlaps the modelling window, builds a prior from the study's own interval
        (never tighter) and shows it beside the current estimate. It never "sets YouTube to 2×".</div>
      <div className="grid g4">
        <label className="field">Channel<select value={s.key} onChange={(e) => set({ key: e.target.value })}>{roi.map((r) => <option key={r.key}>{r.key}</option>)}</select></label>
        <label className="field">What the study measured
          <select value={s.estimand} onChange={(e) => set({ estimand: e.target.value as LiftStudy["estimand"] })}>
            <option value="incremental_roas">Incremental revenue ROAS</option><option value="pct_sales_lift">% sales lift (short term)</option><option value="brand_awareness">Brand awareness lift</option>
          </select></label>
        <label className="field">Estimate<input type="number" step="0.1" value={s.estimate} onChange={(e) => set({ estimate: +e.target.value })} /></label>
        <label className="field">Interval (low, high, level)
          <div className="row">
            <input type="number" step="0.1" placeholder="low" value={s.ci_low ?? ""} onChange={(e) => set({ ci_low: e.target.value === "" ? null : +e.target.value })} style={{ width: 70 }} />
            <input type="number" step="0.1" placeholder="high" value={s.ci_high ?? ""} onChange={(e) => set({ ci_high: e.target.value === "" ? null : +e.target.value })} style={{ width: 70 }} />
            <select value={s.ci_level} onChange={(e) => set({ ci_level: +e.target.value })}><option value={0.8}>80%</option><option value={0.9}>90%</option><option value={0.95}>95%</option></select>
          </div></label>
        <label className="field">Study start (optional)<input type="date" value={s.start ?? ""} onChange={(e) => set({ start: e.target.value || null })} /></label>
        <label className="field">Study end (optional)<input type="date" value={s.end ?? ""} onChange={(e) => set({ end: e.target.value || null })} /></label>
        <label className="field">Source<input placeholder="e.g. Geo holdout, 4 states, Q2" value={s.source} onChange={(e) => set({ source: e.target.value })} /></label>
        <div className="field"><span>&nbsp;</span><button className="btn btn-primary" disabled={!s.key || act.check.isPending} onClick={() => act.check.mutate(s, { onError })}>Check study</button></div>
      </div>

      {list.length > 0 && <div className="stack" style={{ marginTop: 14 }}>{list.slice(0, 3).map((c) => <Proposal key={c.proposal_id} c={c} runId={runId} />)}</div>}

      <div className="row" style={{ marginTop: 14 }}>
        <button className="btn btn-accent" disabled={!approved.length || busy || act.refit.isPending}
          onClick={() => act.refit.mutate({ ids: approved.map((c) => c.proposal_id), mode: "validation" }, { onSuccess: () => notify("Calibrated refit started (validation mode)."), onError })}>
          Refit with {approved.length} approved calibration(s)</button>
        <button className="btn" disabled={!approved.length || busy || act.refit.isPending} title="4 chains × 2,000 iterations; about an hour on a laptop"
          onClick={() => act.refit.mutate({ ids: approved.map((c) => c.proposal_id), mode: "full" }, { onSuccess: () => notify("Calibrated full fit started (about an hour)."), onError })}>
          Full fit with calibration</button>
        <span className="small muted">Starts a new version from the active model's settings plus these priors (validation: about 15–20 minutes; full: about an hour). Compare it with the uncalibrated model on the scorecard and the Results page, then make it active if you agree.</span>
      </div>
    </Card>
  );
}

function Proposal({ c, runId }: { c: CalibrationProposal; runId: string }) {
  const act = useCalibrationActions(runId);
  const onError = useNotifyError();
  const tone = c.status === "approved" ? "ok" : c.status === "pending" ? "accent" : c.status === "rejected" || c.status === "declined" ? "bad" : "warn";
  return (
    <div className="card" style={{ padding: 14 }}>
      <div className="row"><strong>{c.study.key}</strong><Badge tone={tone}>{c.status.replace("_", " ")}</Badge><span className="small muted">{c.study.estimand} · {c.study.estimate}{c.study.ci_low ? ` [${c.study.ci_low}–${c.study.ci_high}]` : ""}{c.study.source ? ` · ${c.study.source}` : ""}</span>
        <span className="spacer" />{c.used_by_models.length > 0 && <span className="small muted">used by {c.used_by_models.join(", ")}</span>}</div>
      <table style={{ marginTop: 8 }}><tbody>{c.steps.map((s, i) => <tr key={i}><td style={{ width: 120 }} className="small">{s.step}</td><td className="small">{s.detail}</td><td><Badge tone={STEP_TONE[s.status]}>{s.status}</Badge></td></tr>)}</tbody></table>
      {c.status === "pending" && (
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn btn-primary btn-sm" onClick={() => act.decide.mutate({ proposalId: c.proposal_id, approve: true, param_hash: c.param_hash }, { onError })}>Approve this exact prior</button>
          <button className="btn btn-sm" onClick={() => act.decide.mutate({ proposalId: c.proposal_id, approve: false, param_hash: c.param_hash }, { onError })}>Reject</button>
          <span className="small muted mono">param hash {c.param_hash}</span>
        </div>
      )}
    </div>
  );
}
