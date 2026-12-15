import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useBridge, useCalibrationEffect, useDecomposition, useFitSeries, useModelResults, useModels, usePromoRoi, useRun } from "../api/hooks";
import type { Curve, RecoveryRow, RoiRow } from "../api/types";
import { CurveChart } from "../components/CurveChart";
import { AdoptionCards, DecompositionCard } from "../components/ResultsExtras";
import { IntervalChart } from "../components/Charts";
import { decisionLabel } from "../components/decision";
import { BridgeChart, CalibrationChart, CurveGrid, Donut, FitChart, ReturnBubble, ShareCompare, TYPE_COLOR, TYPE_LABEL } from "../components/Viz";
import type { DonutPart } from "../components/Viz";
import { Badge, Card, Empty, ErrorNotice, Kpi, Loading, PageHead, inr } from "../components/ui";

const x2 = (v: number) => `${v.toFixed(2)}×`;
const LABEL_TONE: Record<string, "ok" | "warn" | "info"> = { measured: "ok", "prior-dominated": "warn" };

function Verdict({ r }: { r: RoiRow }) {
  const pp = r.p_profitable;
  const text = pp >= 0.8 ? "Likely profitable" : pp <= 0.2 ? "Likely loss-making" : "Not distinguishable from breakeven";
  return <span className="small">{text}<div className="muted">{decisionLabel(r)}</div></span>;
}

export function ResultsPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  const models = useModels(runId);
  const active = models.data?.find((m) => m.is_active) ?? models.data?.find((m) => m.status === "completed");
  const res = useModelResults(runId, active?.model_id);
  const decq = useDecomposition(runId, active?.model_id);
  const [brand, setBrand] = useState("All");
  const [selKey, setSelKey] = useState<string | undefined>();
  const [retView, setRetView] = useState<"profit" | "roas">("profit");
  const [tab, setTab] = useState<"drivers" | "roi" | "curves" | "details">("drivers");

  const roi = useMemo(() => (res.data?.roi ?? []) as unknown as RoiRow[], [res.data]);
  const curves = useMemo(() => (res.data?.curves ?? []) as unknown as Curve[], [res.data]);
  const recovery = (res.data?.recovery ?? null) as unknown as RecoveryRow[] | null;
  if (run.isLoading || models.isLoading) return <Loading />;
  if (!active) return (<><PageHead title="Results and ROI" /><Card><Empty>No completed model yet. <Link to={`/runs/${runId}/model`}>Run a fit</Link>.</Empty></Card></>);
  if (res.isLoading) return <Loading what="Loading results" />;
  if (res.isError || !res.data) return <ErrorNotice error={res.error} />;

  const brands = ["All", ...(run.data?.profile?.brands ?? [])];
  const nat = roi.filter((r) => r.level === "brand" && (brand === "All" || r.brand === brand));
  const ret = roi.filter((r) => r.level === "cell" && (brand === "All" || r.brand === brand));
  const sel = roi.find((r) => r.key === selKey) ?? nat[0];
  const curve = curves.find((c) => c.key === sel?.key);
  const bsum = res.data.brands.filter((b) => brand === "All" || b.brand === brand) as { brand: string; total_revenue: number; media_revenue: number }[];
  // one definition of "media-driven" everywhere a headline is shown: the Shapley contribution of media (incl. retail media and halo)
  const dsum = (decq.data?.brands ?? []).filter((b) => brand === "All" || b.brand === brand);
  const tot = dsum.length ? dsum.reduce((a, b) => a + b.prediction.mean, 0) : bsum.reduce((a, b) => a + b.total_revenue, 0);
  const med = dsum.length ? dsum.reduce((a, b) => a + b.type_rollup.filter((t) => ["ATL", "DIGITAL", "RETAIL", "BTL", "HALO"].includes(t.type)).reduce((x, t) => x + t.total.mean, 0), 0)
    : bsum.reduce((a, b) => a + b.media_revenue, 0);
  const cov = recovery ? recovery.filter((r) => r.covered).length / Math.max(recovery.length, 1) : null;

  return (
    <>
      <PageHead title="Results and ROI"
        subtitle="National media is reported at brand level (there is no separate investment per sales channel); retail media per channel. Breakeven ROAS = 1 / effective margin, weighted by where the incremental revenue lands." />
      <div className="row" style={{ marginBottom: 16 }}>
        <Badge tone="outline">Model {active.model_id}</Badge>
        {active.certified ? <Badge tone="ok">Certified (full fit, scorecard passed)</Badge> : <Badge tone="warn">Preliminary: {active.spec.mode} fit</Badge>}
        {!active.matches_current_data && <Badge tone="warn">Data changed since this fit</Badge>}
        <span className="spacer" />
        <div className="tabs" style={{ margin: 0, border: "none" }}>{brands.map((b) => <button key={b} className={`tab ${brand === b ? "active" : ""}`} onClick={() => { setBrand(b); setSelKey(undefined); }}>{b}</button>)}</div>
      </div>
      <div className="grid g3" style={{ marginBottom: 16 }}>
        <Kpi label="Revenue (model expectation)" value={inr(tot)} note="Full period, all cells" />
        <Kpi label="Media-driven revenue" value={inr(med)} note={`${tot ? ((med / tot) * 100).toFixed(1) : "–"}% of revenue (Shapley contribution, incl. retail media and halo)`} />
        <Kpi label="Channels profitable (P > 0.8)" value={`${nat.filter((r) => r.p_profitable >= 0.8).length} of ${nat.length}`} note="National media, profit return above 1.0×" />
      </div>

      <div className="tabs page-tabs">
        {([["drivers", "What drives revenue"], ["roi", "Return on media"], ["curves", "Response curves"], ["details", "Detail tables"]] as const).map(([k, l]) =>
          <button key={k} className={`tab ${tab === k ? "active" : ""}`} onClick={() => setTab(k)}>{l}</button>)}
      </div>

      {tab === "drivers" && <DriversTab runId={runId} modelId={active.model_id} brand={brand} />}

      {tab === "roi" && <>
      <CalibrationCard runId={runId} modelId={active.model_id} />
      <div style={{ marginBottom: 16 }}>
        <Card title="Where the next rupee works · average vs marginal return by channel" actions={<div className="tabs" style={{ margin: 0, border: "none" }}>
          <button className={`tab ${retView === "profit" ? "active" : ""}`} onClick={() => setRetView("profit")}>Profit view</button>
          <button className={`tab ${retView === "roas" ? "active" : ""}`} onClick={() => setRetView("roas")}>ROAS view</button></div>}>
          <ReturnBubble rows={[...nat, ...ret]} brands={run.data?.profile?.brands ?? []} view={retView} />
        </Card>
      </div>
      <div style={{ marginBottom: 16 }}>
        <Card title="Share of spend vs share of media-driven revenue">
          <ShareCompare rows={[...nat, ...ret].map((r) => ({ label: r.key.replace("@", " · "), spend: r.spend, effect: r.incremental_revenue.mean }))} />
          <div className="small muted">A channel whose share of effect exceeds its share of spend is pulling more than its weight. Read with the interval chart below: a large share of effect on a wide interval is not yet a reliable signal.</div>
        </Card>
      </div>
      <div style={{ marginBottom: 16 }}>
        <Card title="ROAS with 90% intervals against each channel's breakeven">
          <div style={{ maxWidth: 820 }}><IntervalChart rows={[...nat].sort((a, b) => b.roas.mean - a.roas.mean).slice(0, 14).map((r) => ({ label: r.key, mean: r.roas.mean, lo: r.roas.p05, hi: r.roas.p95, ref: r.breakeven_roas }))} refLabel="breakeven ROAS" /></div>
          <div className="small muted">Green: the whole interval is above the channel's breakeven ROAS · amber: the interval straddles it · red: the whole interval is below. Breakeven = 1 / effective margin, so it differs by channel.</div>
        </Card>
      </div>
      </>}

      {tab === "curves" && <Card title="Response curves · every channel" actions={<span className="small muted">dot = last year's spend · shaded = beyond the historical range · band = 90% interval</span>}>
        <CurveGrid curves={curves.filter((c) => brand === "All" || c.brand === brand)} roi={roi} />
        <div className="small muted" style={{ marginTop: 8 }}>Incremental revenue if the channel's whole plan is scaled, flighting pattern kept. Where the curve flattens near the dot, the channel is close to saturation; the label above each panel gives the profit return on the next rupee (1.0× = breakeven).</div>
      </Card>}

      {tab === "details" && <>
      <Card title="National media · brand level" pad={false}>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Brand</th><th>Media</th><th className="num">Spend</th><th className="num">ROAS (90% interval)</th><th className="num">Breakeven</th><th className="num">Profit return</th><th className="num">mROAS</th><th>Verdict</th><th>Evidence</th></tr></thead>
            <tbody>{nat.map((r) => (
              <tr key={r.key} onClick={() => setSelKey(r.key)} style={{ cursor: "pointer", background: sel?.key === r.key ? "#f6f8ff" : undefined }}>
                <td>{r.brand}</td><td>{r.media} <span className="small muted">{r.media_type}</span>{r.spend_proxy === true && <div className="small muted">spend used as exposure</div>}</td>
                <td className="num">{inr(r.spend)}</td>
                <td className="num"><strong>{x2(r.roas.mean)}</strong> <span className="small muted">[{r.roas.p05.toFixed(2)}–{r.roas.p95.toFixed(2)}]</span></td>
                <td className="num">{r.breakeven_roas ? x2(r.breakeven_roas) : "–"}</td>
                <td className="num">{x2(r.profit_return.mean)}</td>
                <td className="num">{x2(r.mroas.mean)}</td>
                <td><Verdict r={r} /></td>
                <td><Badge tone={LABEL_TONE[r.label] ?? "info"}>{r.label}</Badge></td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </Card>

      {sel && (
        <div className="grid g2" style={{ marginTop: 16 }}>
          <Card title={`Response curve · ${sel.brand} ${sel.media}`}>
            {curve ? <CurveChart points={curve.points} /> : <Empty>No curve.</Empty>}
            <div className="small muted">Incremental revenue (median and 90% band) if this channel's whole plan is scaled up or down. Constant cost per exposure assumed; shaded area is beyond the historical range and not recommended.</div>
          </Card>
          <Card title="Where the incremental revenue lands">
            <table>
              <thead><tr><th>Sales channel</th><th className="num">Share of lift</th></tr></thead>
              <tbody>{Object.entries(sel.contribution_share_by_cell).map(([c, v]) => (
                <tr key={c}><td>{c}</td><td className="num">{(v * 100).toFixed(1)}%</td></tr>
              ))}</tbody>
            </table>
            <dl className="kv" style={{ marginTop: 16 }}>
              <dt>Effective margin</dt><dd>{(sel.effective_margin * 100).toFixed(1)}% (marginal {(sel.marginal_effective_margin * 100).toFixed(1)}%)</dd>
              <dt>Incremental revenue</dt><dd>{inr(sel.incremental_revenue.mean)} [{inr(sel.incremental_revenue.p05)} – {inr(sel.incremental_revenue.p95)}]</dd>
              <dt>Marginal profit return</dt><dd>{x2(sel.marginal_profit_return.mean)} on the next rupee</dd>
            </dl>
          </Card>
        </div>
      )}

      {ret.length > 0 && (
        <div style={{ marginTop: 16 }}>
          <Card title="Retail media · sales-channel level" pad={false}>
            <table>
              <thead><tr><th>Brand</th><th>Media</th><th>Channel</th><th className="num">Spend</th><th className="num">ROAS (90% interval)</th><th className="num">Breakeven</th><th className="num">Profit return</th><th>Verdict</th></tr></thead>
              <tbody>{ret.map((r) => (
                <tr key={r.key}><td>{r.brand}</td><td>{r.media}</td><td>{r.cell}</td><td className="num">{inr(r.spend)}</td>
                  <td className="num"><strong>{x2(r.roas.mean)}</strong> <span className="small muted">[{r.roas.p05.toFixed(2)}–{r.roas.p95.toFixed(2)}]</span></td>
                  <td className="num">{r.breakeven_roas ? x2(r.breakeven_roas) : "–"}</td><td className="num">{x2(r.profit_return.mean)}</td><td><Verdict r={r} /></td></tr>
              ))}</tbody>
            </table>
            <div className="small muted" style={{ padding: "10px 12px" }}>Retail media bids often follow demand, which can inflate measured ROAS; treat as an upper bound unless calibrated by an experiment.</div>
          </Card>
        </div>
      )}

      <div style={{ marginTop: 16 }}><DecompositionCard runId={runId} modelId={active.model_id} brand={brand} /></div>

      <AdoptionCards runId={runId} modelId={active.model_id} roi={roi} />

      {recovery && (
        <div style={{ marginTop: 16 }}>
          <Card title="Recovery against the sealed truth" actions={<span className="small muted">{res.data.recovery_mode} mode · human-only view</span>} pad={false}>
            <div className="grid g3" style={{ padding: 16 }}>
              <Kpi label="90% interval coverage" value={cov === null ? "–" : `${Math.round(cov * 100)}%`} note={`${recovery.filter((r) => r.covered).length} of ${recovery.length} channels contain the true ROAS`} />
              <Kpi label="Mean absolute error" value={x2(recovery.reduce((a, r) => a + r.abs_error, 0) / Math.max(recovery.length, 1))} note="ROAS points" />
              <Kpi label="Systematic pattern" value={recovery.filter((r) => r.media === "TV" && r.est_mean < r.true_roas).length + "/" + recovery.filter((r) => r.media === "TV").length} note="TV under-estimated (co-flighted with YouTube)" />
            </div>
            <table>
              <thead><tr><th>Channel</th><th>Evidence</th><th className="num">True ROAS</th><th className="num">Estimated (90% interval)</th><th>Covered</th></tr></thead>
              <tbody>{recovery.filter((r) => brand === "All" || r.brand === brand).map((r) => (
                <tr key={r.key}><td>{r.key}</td><td><Badge tone={LABEL_TONE[r.label] ?? "info"}>{r.label}</Badge></td><td className="num">{x2(r.true_roas)}</td>
                  <td className="num">{x2(r.est_mean)} <span className="small muted">[{r.p05.toFixed(2)}–{r.p95.toFixed(2)}]</span></td>
                  <td>{r.covered ? <Badge tone="ok">yes</Badge> : <Badge tone="bad">no</Badge>}</td></tr>
              ))}</tbody>
            </table>
          </Card>
        </div>
      )}
      </>}
    </>
  );
}


function DriversTab({ runId, modelId, brand }: { runId: string; modelId: string; brand: string }) {
  const fit = useFitSeries(runId, modelId, brand);
  const dq = useDecomposition(runId, modelId);
  const periods = dq.data?.brands[0]?.periods ?? [];
  const years = [...new Set(periods.map((p) => p.slice(0, 4)))];
  const [pa, setPa] = useState<string>("");
  const [pb, setPb] = useState<string>("");
  const a = pa || years[years.length - 2] || "", b = pb || years[years.length - 1] || "";
  const br = useBridge(runId, modelId, a, b, brand);

  const parts: DonutPart[] = useMemo(() => {
    const bs = (dq.data?.brands ?? []).filter((x) => brand === "All" || x.brand === brand);
    const acc: Record<string, number> = { BASE: 0 };
    bs.forEach((x) => { acc.BASE += x.baseline.mean; x.type_rollup.forEach((t) => { acc[t.type] = (acc[t.type] ?? 0) + t.total.mean; }); });
    return Object.entries(acc).map(([k, v]) => ({ label: TYPE_LABEL[k] ?? k, value: v, color: TYPE_COLOR[k] ?? "#999" })).sort((x, y) => y.value - x.value);
  }, [dq.data, brand]);
  const media = parts.filter((p) => ["ATL media", "Digital media", "Retail media", "BTL activation", "Umbrella halo"].includes(p.label)).reduce((s, p) => s + p.value, 0);
  const total = parts.reduce((s, p) => s + p.value, 0);
  const opts = [...years, ...periods];

  return (
    <>
      <div style={{ marginBottom: 16 }}>
        <Card title={`Actual vs predicted weekly revenue · ${brand === "All" ? "all brands" : `brand ${brand}`}`}
          actions={fit.data && <span className="small muted">weekly MAPE {fit.data.weekly_mape_pct?.toFixed(1) ?? "–"}%{fit.data.holdout_mape_pct != null ? ` · held-out weeks ${fit.data.holdout_mape_pct.toFixed(1)}%` : ""} · all media off together: {fit.data.media_share_pct.toFixed(1)}% lower</span>}>
          {fit.isLoading ? <Loading what="Building the weekly series from the saved draws" /> : fit.isError || !fit.data ? <ErrorNotice error={fit.error} /> : <>
            <FitChart s={fit.data} />
            <div className="small muted">{fit.data.definition} Switching all media off at once removes {fit.data.media_share_pct.toFixed(1)}% of revenue; the Shapley share in the headline differs slightly because media effects multiply with the base rather than add. Actual is drawn only for weeks where every sales channel is observed.</div>
          </>}
        </Card>
      </div>
      <div className="grid g2" style={{ marginBottom: 16, gridTemplateColumns: "minmax(0,5fr) minmax(0,7fr)" }}>
        <Card title="Where revenue comes from · full period">
          {dq.isLoading ? <Loading what="Computing grouped Shapley (first time only)" /> : dq.isError ? <ErrorNotice error={dq.error} /> :
            <Donut parts={parts} center={`${total ? ((media / total) * 100).toFixed(1) : "–"}%`} sub="from media" />}
          <div className="small muted" style={{ marginTop: 8 }}>Grouped Shapley contributions on the revenue scale; they add up exactly to predicted revenue, and shares are quoted against it. A driver below its reference level (price above its usual level, distribution below it) shows as a drag.</div>
        </Card>
        <Card title="Revenue bridge" actions={<div className="row">
          <select value={a} onChange={(e) => setPa(e.target.value)}>{opts.map((o) => <option key={o}>{o}</option>)}</select>
          <span className="small muted">to</span>
          <select value={b} onChange={(e) => setPb(e.target.value)}>{opts.map((o) => <option key={o}>{o}</option>)}</select></div>}>
          {a === b ? <Empty>Pick two different periods.</Empty> : br.isLoading ? <Loading what="Building the bridge" /> : br.isError || !br.data ? <ErrorNotice error={br.error} /> : <>
            <BridgeChart start={br.data.start} end={br.data.end} steps={br.data.steps} labelA={a} labelB={b} maxSteps={6} width={640} />
            <div className="small muted">Change {br.data.change >= 0 ? "+" : "−"}{inr(Math.abs(br.data.change))} (90%: {inr(br.data.change_p05)} to {inr(br.data.change_p95)}). Green adds, red subtracts; black whiskers are 90% intervals. {br.data.reconciles ? "Steps reconcile exactly." : "Steps do not reconcile; report this."}</div>
          </>}
        </Card>
      </div>
      <PromoCard runId={runId} modelId={modelId} brand={brand} />
    </>
  );
}


function PromoCard({ runId, modelId, brand }: { runId: string; modelId: string; brand: string }) {
  const q = usePromoRoi(runId, modelId);
  const rows = (q.data?.brands ?? []).filter((r) => r.roi && (brand === "All" || r.brand === brand));
  return (
    <Card title="Promotions · do discounts pay back?" actions={<span className="small muted">90% intervals · breakeven 1.0× on profit return · <Link to="/methodology#promo-roi">method</Link></span>}>
      {q.isLoading ? <Loading what="Computing promo ROI from the decomposition" /> : q.isError || !q.data ? <ErrorNotice error={q.error} /> : !rows.length ? <Empty>No promotions in the data for this selection.</Empty> : <>
        <div style={{ maxWidth: 820 }}><IntervalChart rows={rows.map((r) => ({ label: `Brand ${r.brand}`, mean: r.profit_return!.mean, lo: r.profit_return!.p05, hi: r.profit_return!.p95, ref: 1 }))} refLabel="breakeven 1.0×" /></div>
        <table style={{ marginTop: 8 }}>
          <thead><tr><th>Brand</th><th className="num">Promo weeks</th><th className="num">Avg depth</th><th className="num">Discount cost</th><th className="num">Incremental revenue (90%)</th><th className="num">Promo ROI</th><th className="num">Profit return</th><th>Verdict</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.brand}><td>{r.brand}</td><td className="num">{r.promo_weeks}</td><td className="num">{r.avg_depth_pct.toFixed(1)}%</td><td className="num">{inr(r.discount_cost)}</td>
              <td className="num">{inr(r.incremental_revenue.mean)} <span className="small muted">[{inr(r.incremental_revenue.p05)} – {inr(r.incremental_revenue.p95)}]</span></td>
              <td className="num">{x2(r.roi!.mean)} <span className="small muted">[{r.roi!.p05.toFixed(2)}–{r.roi!.p95.toFixed(2)}]</span></td>
              <td className="num">{x2(r.profit_return!.mean)}</td>
              <td className="small">{(r.p_profitable ?? 0) >= 0.8 ? "Likely pays back" : (r.p_profitable ?? 0) <= 0.2 ? "Likely does not pay back" : "Not distinguishable from breakeven"}</td></tr>
          ))}</tbody>
        </table>
        <div className="small muted" style={{ marginTop: 8 }}>{q.data.method}</div>
      </>}
    </Card>
  );
}

function CalibrationCard({ runId, modelId }: { runId: string; modelId: string }) {
  const q = useCalibrationEffect(runId, modelId);
  if (!q.data || !q.data.rows.length) return null;
  return (
    <div style={{ marginBottom: 16 }}>
      <Card title="Calibration · what the lift study changed" actions={<Link className="small" to="/methodology#calibration">how calibration works</Link>}>
        <CalibrationChart rows={q.data.rows} />
        <div className="small muted">{q.data.note} Other channels can move too (see the change log in Detail tables): media effects are pooled across brands, and co-flighted channels trade credit.</div>
      </Card>
    </div>
  );
}
