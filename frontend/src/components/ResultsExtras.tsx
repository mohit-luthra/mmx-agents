import { useState } from "react";
import { exportUrl, useAdvisories, useChangeLog, useDecomposition, useInsightActions } from "../api/hooks";
import type { BrandDecomp, Reconciliation, RoiRow } from "../api/types";
import { Badge, Card, Empty, ErrorNotice, Loading, inr, useNotifyError } from "./ui";

const TYPE_COLOR: Record<string, string> = { ATL: "#051c2c", DIGITAL: "#2251ff", RETAIL: "#00a9f4", BTL: "#7b61ff", HALO: "#8a94a0", PROMO: "#d97706", PRICE: "#b42318", DISTRIBUTION: "#1b7f5a", SEASONALITY: "#9aa5b1", BASE: "#cfd6de" };

function Bars({ items, max }: { items: { label: string; value: number; lo?: number; hi?: number; color: string; note?: string }[]; max: number }) {
  const lo = Math.min(0, ...items.map((i) => i.lo ?? i.value));
  const span = Math.max(max - lo, 1);
  const X = (v: number) => ((v - lo) / span) * 100;
  return (
    <div>{items.map((i) => (
      <div className="bar-row" key={i.label}>
        <div>{i.label}{i.note && <span className="small muted"> {i.note}</span>}</div>
        <div className="bar-track">
          <div className="bar-zero" style={{ left: `${X(0)}%` }} />
          <div className="bar-fill" style={{ left: `${X(Math.min(0, i.value))}%`, width: `${Math.abs(X(i.value) - X(0))}%`, background: i.color, opacity: 0.85 }} />
          {i.lo !== undefined && i.hi !== undefined && <div style={{ position: "absolute", top: 6, height: 2, left: `${X(i.lo)}%`, width: `${Math.max(X(i.hi) - X(i.lo), 0.3)}%`, background: "#111" }} />}
        </div>
        <div className="num">{inr(i.value)}</div>
      </div>
    ))}</div>
  );
}

function BrandWaterfall({ b, view }: { b: BrandDecomp; view: "statistical" | "executive" }) {
  const resid = b.residual_observed_total;
  const baseVal = view === "executive" ? b.baseline.mean + resid : b.baseline.mean;
  const items = [
    { label: view === "executive" ? "Base + unexplained demand" : "Baseline (intercept + trend)", value: baseVal, color: TYPE_COLOR.BASE },
    ...b.contributions.map((c) => ({ label: c.group, value: c.total.mean, lo: c.total.p05, hi: c.total.p95, color: TYPE_COLOR[c.type] ?? "#999", note: c.type })),
  ];
  if (view === "statistical") items.push({ label: "Residual (actual − prediction)", value: resid, color: "#e5e7eb" });
  const contribMax = Math.max(...b.contributions.map((c) => c.total.p95), 1);
  return (
    <>
      <div className="small muted" style={{ marginBottom: 6 }}>Predicted revenue {inr(b.prediction.mean)} = baseline {inr(b.baseline.mean)} + contributions (reconciliation error {b.reconciliation_rel_error.toExponential(1)}).
        Bars for drivers are on their own scale; the black line is the 90% interval.</div>
      <Bars items={items.slice(0, 1)} max={Math.max(baseVal, 1)} />
      <Bars items={items.slice(1)} max={contribMax} />
      <div className="row" style={{ marginTop: 10 }}>{b.type_rollup.map((t) => <Badge key={t.type} tone="outline">{t.type} {(t.share_of_prediction * 100).toFixed(1)}%</Badge>)}</div>
    </>
  );
}

export function DecompositionCard({ runId, modelId, brand }: { runId: string; modelId: string; brand: string }) {
  const dq = useDecomposition(runId, modelId);
  const [view, setView] = useState<"statistical" | "executive">("statistical");
  const [b, setB] = useState<string | undefined>();
  if (dq.isLoading) return <Card title="Contribution decomposition"><Loading what="Computing grouped Shapley (first time only, about 10 s)" /></Card>;
  if (dq.isError || !dq.data) return <Card title="Contribution decomposition"><ErrorNotice error={dq.error} /></Card>;
  const brands = dq.data.brands;
  const cur = brands.find((x) => x.brand === (brand !== "All" ? brand : b)) ?? brands[0];
  return (
    <Card title="Contribution decomposition · grouped Shapley, revenue scale"
      actions={<div className="row">
        {brand === "All" && <select value={cur.brand} onChange={(e) => setB(e.target.value)}>{brands.map((x) => <option key={x.brand}>{x.brand}</option>)}</select>}
        <div className="tabs" style={{ margin: 0, border: "none" }}>
          <button className={`tab ${view === "statistical" ? "active" : ""}`} onClick={() => setView("statistical")}>Statistical</button>
          <button className={`tab ${view === "executive" ? "active" : ""}`} onClick={() => setView("executive")}>Executive</button>
        </div></div>}>
      <BrandWaterfall b={cur} view={view} />
      <details className="tool"><summary>Reference levels ("removed" means) and method</summary>
        <table><tbody>{dq.data.reference_levels.map((r) => <tr key={r.group}><td className="small">{r.group}</td><td className="small">{r.removed_means}</td></tr>)}</tbody></table>
        <div className="small muted" style={{ marginTop: 6 }}>{dq.data.method}. {cur.orderings} orderings × {cur.draws} draws. The price contribution bundles elasticity and the INR conversion; it is not the revenue effect of a price change (that is a scenario).</div>
      </details>
    </Card>
  );
}

export function AdoptionCards({ runId, modelId, roi }: { runId: string; modelId: string; roi: RoiRow[] }) {
  const cl = useChangeLog(runId, modelId);
  const adv = useAdvisories(runId, modelId);
  const act = useInsightActions(runId);
  const onError = useNotifyError();
  const digital = roi.filter((r) => r.media_type === "DIGITAL" || r.media_type === "RETAIL");
  const [key, setKey] = useState(digital[0]?.key ?? roi[0]?.key ?? "");
  const [plat, setPlat] = useState(6);
  const [rec, setRec] = useState<Reconciliation | null>(null);
  return (
    <div className="grid g2" style={{ marginTop: 16, alignItems: "start" }}>
      <Card title="Platform reconciliation" actions={<span className="small muted">"Why does Google report a higher ROAS?"</span>}>
        <div className="row">
          <select value={key} onChange={(e) => setKey(e.target.value)}>{digital.map((r) => <option key={r.key}>{r.key}</option>)}</select>
          <label className="row small">Platform-reported ROAS <input type="number" step="0.1" value={plat} onChange={(e) => setPlat(+e.target.value)} style={{ width: 80 }} /></label>
          <button className="btn btn-primary btn-sm" disabled={!key || act.reconcile.isPending} onClick={() => act.reconcile.mutate({ key, platform_roas: plat }, { onSuccess: setRec, onError })}>Compare</button>
        </div>
        {rec && (
          <div style={{ marginTop: 10 }}>
            <div className="row"><Badge tone="outline">Platform {rec.platform_roas.toFixed(2)}×</Badge><Badge tone="accent">MMM incremental {rec.mmm_roas.mean.toFixed(2)}× [{rec.mmm_roas.p05.toFixed(2)}–{rec.mmm_roas.p95.toFixed(2)}]</Badge></div>
            <div style={{ marginTop: 6 }}><strong>{rec.verdict}</strong> <span className="small muted">{rec.decision_label}</span></div>
            <ul className="small" style={{ margin: "6px 0 0", paddingLeft: 18 }}>{rec.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
            <div className="small muted" style={{ marginTop: 6 }}>{rec.next_step}</div>
          </div>
        )}
      </Card>
      <Card title="Where the model is least certain · recommended tests" pad={false}>
        {adv.isLoading ? <Loading /> : !(adv.data?.advisories ?? []).length ? <Empty>No collinear pairs or prior-dominated channels flagged.</Empty> : (
          <table><tbody>{adv.data!.advisories.slice(0, 8).map((a, i) => (
            <tr key={i}><td><Badge tone={a.kind === "collinearity" ? "warn" : "info"}>{a.kind.replace("_", " ")}</Badge></td><td className="small">{a.finding}<div className="muted">{a.remedy}</div></td></tr>
          ))}</tbody></table>
        )}
      </Card>
      <Card title="Change log vs previous model" pad={false}>
        {cl.isLoading ? <Loading /> : cl.isError ? <ErrorNotice error={cl.error} /> : !cl.data?.previous ? <Empty>{cl.data?.note ?? "No earlier model."}</Empty> : (
          <>
            <div className="small muted" style={{ padding: "10px 12px" }}>{cl.data.active} vs {cl.data.previous}{cl.data.differences ? <> · <strong>differences:</strong> {cl.data.differences}</> : null}. {cl.data.note}</div>
            <table><thead><tr><th>Channel</th><th className="num">Before</th><th className="num">Now</th><th className="num">Change</th><th>Reason</th></tr></thead>
              <tbody>{cl.data.rows.slice(0, 10).map((r) => (
                <tr key={r.key}><td>{r.key}</td><td className="num">{r.old_roas.toFixed(2)}×</td><td className="num">{r.new_roas.toFixed(2)}×</td>
                  <td className="num">{r.flagged ? <Badge tone="warn">{r.change_pct > 0 ? "+" : ""}{r.change_pct}%</Badge> : `${r.change_pct > 0 ? "+" : ""}${r.change_pct}%`}</td><td className="small">{r.reason}</td></tr>
              ))}</tbody></table>
          </>
        )}
      </Card>
      <Card title="Downloads · portable JSON for other dashboards">
        <div className="small muted" style={{ marginBottom: 10 }}>Every file carries schema_version, run_id and created_at. Any dashboard can run what-ifs by interpolating the response-curve grids, with no model and no LLM.</div>
        <div className="row">
          {["results_bundle", "model_card", "scenarios", "dataset_manifest", "audit_log"].map((n) => <a key={n} className="btn btn-sm" href={exportUrl(runId, n)}>{n}.json</a>)}
        </div>
      </Card>
    </div>
  );
}
