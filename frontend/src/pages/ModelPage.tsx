import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useLocation } from "react-router-dom";
import { useModelActions, useModelResults, useModels, useRun } from "../api/hooks";
import type { ModelVersion, RoiRow } from "../api/types";
import { CalibrationPanel, ModelAgentPanel } from "../components/ModelAgentPanel";
import { Badge, Card, Empty, ErrorNotice, Loading, PageHead, Spinner, useNotifyError } from "../components/ui";
import { useUi } from "../state/ui";

const MODES = [
  { mode: "quick", title: "Run live · quick", body: "Same model, short chains. 1 to 3 minutes on a workstation, about 12 on a laptop (the first fit also compiles). Screening only: results are labelled preliminary and never certify ROI." },
  { mode: "validation", title: "Run live · validation", body: "Quick fit with the last 13 weeks held out, then scored once on them. Checks out-of-sample accuracy. Same time as quick." },
  { mode: "full", title: "Run live · full", body: "4 chains × 2,000 iterations. The only mode that can certify ROI if the scorecard passes. About an hour on a laptop: run it in the background or overnight." },
] as const;

const TONE = { pass: "ok", warn: "warn", fail: "bad", info: "info" } as const;

function Provenance({ v }: { v: ModelVersion }) {
  return (
    <dl className="kv">
      <dt>Model</dt><dd className="mono small">{v.model_id}</dd>
      <dt>Specification</dt><dd>{v.spec.variant === "champion" ? "Champion: pooled hierarchy, mixture likelihood, cross-channel correlation" : "Fallback: no pooling, Gaussian errors"}</dd>
      <dt>Sampling</dt><dd>{v.spec.chains} chains × ({v.spec.tune} tune + {v.spec.draws} draws), seed {v.spec.seed}{v.spec.holdout_weeks ? `, last ${v.spec.holdout_weeks} weeks held out` : ""}</dd>
      <dt>Time</dt><dd>{v.sampler_s ? `${v.sampler_s.toFixed(0)} s sampling` : "–"} · {v.elapsed_s.toFixed(0)} s total</dd>
      <dt>Dataset version</dt><dd className="mono small">{v.dataset_version} {v.matches_current_data ? <Badge tone="ok">matches current data</Badge> : <Badge tone="warn">data changed since this fit</Badge>}</dd>
      <dt>Spec hash</dt><dd className="mono small">{v.spec_hash}</dd>
      <dt>Data fingerprint</dt><dd className="mono small">{v.data_fingerprint || "–"}</dd>
      <dt>Libraries</dt><dd className="mono small">{Object.entries(v.library_versions).map(([k, x]) => `${k} ${x}`).join(" · ") || "–"}</dd>
      {v.spec.parent_brands && Object.keys(v.spec.parent_brands).length > 0 && <><dt>Borrowing</dt><dd>{Object.entries(v.spec.parent_brands).map(([c, p]) => `${c} borrows from ${p}`).join("; ")}</dd></>}
    </dl>
  );
}

export function ModelPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  const models = useModels(runId);
  const act = useModelActions(runId);
  const notify = useUi((s) => s.notify);
  const onError = useNotifyError();
  const [variant, setVariant] = useState("champion");
  const [sel, setSel] = useState<string | undefined>();
  if (run.isLoading || models.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;
  const ready = run.data.panel?.model_ready;
  const list = models.data ?? [];
  const busy = list.some((m) => m.status === "running" || m.status === "queued");
  const chosen = list.find((m) => m.model_id === sel) ?? list.find((m) => m.is_active) ?? list[0];
  const activeModel = list.find((m) => m.is_active);

  return (
    <>
      <PageHead title="Model" subtitle="Hierarchical Bayesian MMM (PyMC, nutpie). Run it live on this dataset, or load a saved version. Every version shows exactly which data, specification and sampler produced it." />
      {!ready && <div className="notice notice-warn" style={{ marginBottom: 16 }}>The panel is not model-ready. <Link to={`/runs/${runId}/panel`}>Build the panel</Link> first.</div>}
      <Card title="Run selector" actions={<label className="row small">Specification
        <select value={variant} onChange={(e) => setVariant(e.target.value)}>
          <option value="champion">Champion</option><option value="fallback">Fallback</option>
        </select></label>}>
        <div className="grid g3">
          {MODES.map((m) => (
            <div key={m.mode} className="card" style={{ padding: 16 }}>
              <div style={{ fontWeight: 600, marginBottom: 6 }}>{m.title}</div>
              <div className="small muted" style={{ minHeight: 54 }}>{m.body}</div>
              <button className="btn btn-primary" style={{ marginTop: 10 }} disabled={!ready || busy || act.start.isPending}
                onClick={() => act.start.mutate({ mode: m.mode, variant }, { onSuccess: (v) => { setSel(v.model_id); notify("Fit started in a separate process."); }, onError })}>Start</button>
            </div>
          ))}
        </div>
        {(() => { const am = models.data?.find((x) => x.is_active); if (!am) return null;
          const bits = [`seasonality order ${am.spec.fourier_order}`, `target_accept ${am.spec.target_accept}`, `${am.spec.calibrations.length} approved calibration${am.spec.calibrations.length === 1 ? "" : "s"}`];
          return <div className="small" style={{ marginTop: 12 }}>New fits start from the active model's settings ({am.model_id}: {bits.join(", ")}), so accepted improvements and approved lift studies carry forward.</div>; })()}
        <div className="small muted" style={{ marginTop: 12 }}>To load a saved model, choose it below and click Make active. The Results page always shows which model it is reading.</div>
      </Card>

      <div style={{ marginTop: 16 }}>
        <Card title="Model versions" pad={false}>
          {!list.length ? <Empty>No fits yet.</Empty> : (
            <table>
              <thead><tr><th>Model</th><th>Mode</th><th>Specification</th><th>Change (experiment log)</th><th>Status</th><th className="num">Time</th><th>Checks</th><th>Data</th><th></th></tr></thead>
              <tbody>{list.map((m) => (
                <tr key={m.model_id} onClick={() => setSel(m.model_id)} style={{ cursor: "pointer", background: chosen?.model_id === m.model_id ? "#f6f8ff" : undefined }}>
                  <td className="mono small">{m.model_id}{m.is_active && <> <Badge tone="accent">active</Badge></>}</td>
                  <td>{m.spec.mode}</td><td>{m.spec.variant}</td>
                  <td className="small">{m.spec.change ?? (m.spec.calibrations?.length ? "calibrated" : "–")}{m.spec.parent_model && <div className="muted mono">parent {m.spec.parent_model}</div>}{m.spec.started_by === "model_agent" && <div><Badge tone="outline">Model Agent</Badge></div>}</td>
                  <td>{m.status === "running" || m.status === "queued" ? <RunningCell m={m as Live} onStop={() => act.stop.mutate(m.model_id, { onSuccess: () => notify("Fit stopped."), onError })} />
                    : m.status === "completed" ? <Badge tone="ok">completed</Badge> : m.phase === "stopped" ? <Badge tone="neutral">stopped</Badge> : <Badge tone="bad">failed</Badge>}</td>
                  <td className="num">{m.elapsed_s ? `${m.elapsed_s.toFixed(0)} s` : "–"}</td>
                  <td>{m.status !== "completed" ? "–" : m.certified ? <Badge tone="ok">certified</Badge> : <Badge tone="warn">preliminary</Badge>}</td>
                  <td>{m.matches_current_data ? <Badge tone="outline">current</Badge> : <Badge tone="warn">different data</Badge>}</td>
                  <td>{m.status === "completed" && !m.is_active && <button className="btn btn-sm" onClick={(e) => { e.stopPropagation(); act.activate.mutate(m.model_id, { onSuccess: () => notify("Model is now active for Results."), onError }); }}>Make active</button>}</td>
                </tr>
              ))}</tbody>
            </table>
          )}
        </Card>
      </div>

      {chosen && (
        <div className="grid g2" style={{ marginTop: 16 }}>
          <Card title="Provenance"><Provenance v={chosen} />
            {chosen.error && <div className="notice notice-bad" style={{ marginTop: 12 }}>{chosen.error}</div>}
            {chosen.notes.length > 0 && <ul className="small" style={{ margin: "12px 0 0", paddingLeft: 18 }}>{chosen.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}
          </Card>
          <Card title="Scorecard" actions={<span className="small muted">Locked rules; agents can read, not change</span>} pad={false}>
            {!chosen.scorecard.length ? <Empty>{chosen.status === "completed" ? "No scorecard." : "Available when the fit completes."}</Empty> : (
              <table>
                <thead><tr><th>Check</th><th>Value</th><th>Threshold</th><th></th></tr></thead>
                <tbody>{chosen.scorecard.map((r, i) => (
                  <tr key={i}><td>{r.check}{r.note && <div className="small muted">{r.note}</div>}</td><td className="mono small">{r.value}</td><td className="small muted">{r.threshold}</td><td><Badge tone={TONE[r.status]}>{r.status}</Badge></td></tr>
                ))}</tbody>
              </table>
            )}
          </Card>
        </div>
      )}

      {activeModel && <ActivePanels runId={runId} modelId={activeModel.model_id} />}
    </>
  );
}

function ActivePanels({ runId, modelId }: { runId: string; modelId: string }) {
  const res = useModelResults(runId, modelId);
  const loc = useLocation();
  useEffect(() => {
    if (loc.hash === "#model-agent") setTimeout(() => document.getElementById("model-agent")?.scrollIntoView({ behavior: "smooth", block: "start" }), 300);
  }, [loc.hash]);
  const roi = (res.data?.roi ?? []) as unknown as RoiRow[];
  return (
    <div className="stack" style={{ marginTop: 16 }}>
      <div id="model-agent"><ModelAgentPanel runId={runId} /></div>
      {roi.length ? <CalibrationPanel runId={runId} roi={roi} /> : <Card title="Calibration"><Loading /></Card>}
    </div>
  );
}


type Live = ModelVersion & { progress?: { draws_done: number; draws_total: number; divergences: number; tuning: boolean } | null; stalled?: boolean; stalled_for_s?: number | null };

/** Running fit: live phase, a progress bar once sampling reports, and a stall warning with a Stop button. */
function RunningCell({ m, onStop }: { m: Live; onStop: () => void }) {
  const p = m.progress;
  const pct = p && p.draws_total ? Math.min(100, (100 * p.draws_done) / p.draws_total) : null;
  return (
    <div className="small" style={{ minWidth: 220 }} onClick={(e) => e.stopPropagation()}>
      <div><Spinner /> {m.phase}</div>
      {pct != null && <div className="progress"><div style={{ width: `${pct}%` }} /></div>}
      {m.stalled && <div className="notice notice-warn" style={{ marginTop: 6, padding: "6px 8px" }}>
        No new draws for {Math.round((m.stalled_for_s ?? 0) / 60)} min: the sampler looks stuck. The time limit will stop it; you can stop it now.
      </div>}
      <button className="btn btn-sm" style={{ marginTop: 6 }} onClick={() => { if (window.confirm("Stop this fit? Saved models are unaffected.")) onStop(); }}>Stop</button>
    </div>
  );
}
