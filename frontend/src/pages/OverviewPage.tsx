import { Link, useParams } from "react-router-dom";
import { useAgentRuns, useCalibrations, useDecomposition, useModelResults, useModels, useRun, useSavedScenarios } from "../api/hooks";
import type { Q6, RoiRow } from "../api/types";
import { Badge, Card, ErrorNotice, Loading, StageBadge, inr } from "../components/ui";

const STAGES: [string, string][] = [
  ["ingest", "Ingest"], ["validate", "Validate"], ["repair", "Repair"], ["panel", "Panel"],
  ["model", "Model"], ["results", "Results and ROI"], ["scenarios", "Scenarios"],
];
const MEDIA_TYPES = new Set(["ATL", "DIGITAL", "RETAIL", "BTL", "HALO"]);
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** Engagement summary written the way a client deck opens: the answer first, then how the work was done. */
export function OverviewPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  const models = useModels(runId);
  const agents = useAgentRuns(runId, false);
  const active = models.data?.find((m) => m.is_active);
  const res = useModelResults(runId, active?.model_id);
  const dq = useDecomposition(runId, active?.model_id);
  const saved = useSavedScenarios(runId);
  const cals = useCalibrations(runId);
  if (run.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;
  const r = run.data;
  const base = `/runs/${runId}`;

  // ---- headline numbers (all from API responses; nothing estimated for display)
  const dec = dq.data?.brands ?? [];
  const revenue = dec.reduce((a, b) => a + b.prediction.mean, 0);
  const mediaRev = dec.reduce((a, b) => a + b.type_rollup.filter((t) => MEDIA_TYPES.has(t.type)).reduce((s, t) => s + t.total.mean, 0), 0);
  const roi = (res.data?.roi ?? []) as unknown as RoiRow[];
  const spend = roi.reduce((a, x) => a + x.spend, 0);
  const incr = roi.reduce((a, x) => a + x.incremental_revenue.mean, 0);
  const prof = roi.reduce((a, x) => a + x.profit_return.mean * x.spend, 0);
  const scen = (saved.data ?? []).filter((s) => s.status === "optimal" && s.model_id === active?.model_id && ["reallocate_brand", "portfolio"].includes(s.request.mode));
  const gainOf = (s: (typeof scen)[number]) => (s.outcome.incremental_profit as Q6 | undefined)?.mean ?? 0;
  const bestScen = scen.sort((a, b) => gainOf(b) - gainOf(a))[0];
  const bestGain = bestScen?.outcome.incremental_profit as Q6 | undefined;
  const fails = active?.scorecard.filter((s) => s.status === "fail").length ?? 0;
  const warns = active?.scorecard.filter((s) => s.status === "warn").length ?? 0;
  const winners = roi.filter((x) => x.level === "brand" && x.p_profitable >= 0.8).sort((a, b) => b.profit_return.mean - a.profit_return.mean);
  const losers = roi.filter((x) => x.p_profitable <= 0.2).sort((a, b) => b.spend - a.spend);

  // ---- how the work was done
  const runsOf = (k: string) => (agents.data ?? []).filter((a) => a.agent === k);
  const live = r.recipe.filter((s) => !s.undone);
  const byAgent = live.filter((s) => s.applied_by === "agent").length;
  const approved = live.filter((s) => s.approval_id).length;
  const pending = r.proposals.filter((p) => p.status === "pending").length;
  const exps = (models.data ?? []).filter((m) => m.spec.started_by === "model_agent");
  const calApproved = (cals.data ?? []).filter((c) => c.status === "approved").length;
  const dataAgent = runsOf("data_agent").length > 0;
  const modelAgent = runsOf("model_agent").length > 0;

  const steps = [
    { n: "01", title: "Prepare the data", to: `${base}/agent`,
      text: `${r.files.length} source files profiled and checked; ${plural(live.length, "change")} recorded as a replayable recipe, raw files untouched. ${r.issues.length ? `${plural(r.issues.length, "issue")} still open.` : "No open issues."}`,
      assist: dataAgent ? `Prepared by the Data Agent; ${plural(approved, "change")} approved by an analyst${byAgent ? `, ${byAgent} applied automatically with proof` : ""}.` : `Prepared in manual mode; ${plural(approved, "change")} approved by an analyst.`,
      status: r.stages.panel },
    { n: "02", title: "Build and validate the model", to: `${base}/model`,
      text: active ? `Hierarchical Bayesian model across ${r.profile?.brands.length ?? 0} brands, ${active.spec.mode} fit. Scorecard: ${fails} fail, ${warns} warn${active.certified ? "; certified." : "."}` : "No model fitted yet.",
      assist: modelAgent ? `The Model Agent ran ${plural(exps.length, "experiment")} and recommended the champion; ${plural(calApproved, "lift study", "lift studies")} approved as calibration.` : calApproved ? `${plural(calApproved, "lift study", "lift studies")} approved as calibration.` : "Model refined manually.",
      status: r.stages.model },
    { n: "03", title: "Read the results", to: `${base}/results`,
      text: dec.length ? `Revenue decomposed by driver with grouped Shapley (exact to the rupee). ROI, profit return and the next rupee's return reported per channel with 90% intervals.` : "Results appear once a model is active.",
      assist: "Questions answered by the Insights Agent; every number is checked against the tool output.",
      status: r.stages.results },
    { n: "04", title: "Plan the budget", to: `${base}/scenarios`,
      text: scen.length ? `${plural(scen.length, "plan")} optimised for contribution profit, each with solution checks and a 90% range.` : "No budget plan saved yet.",
      assist: "Goals translated by the Scenario Agent into a deterministic profit optimizer; plans are saved by an analyst.",
      status: r.stages.scenarios },
  ];

  return (
    <>
      <div className="ov-hero">
        <h1>{r.name}</h1>
        <p>{r.kind === "synthetic" ? `Synthetic multi-brand consumer goods company (seed ${r.seed}). ` : "Client data. "}
          {r.profile ? `${r.profile.brands.length} brands, ${r.profile.sales_channels.length} sales channels, ${r.profile.media.length} media, ${r.profile.weeks} weeks. ` : ""}
          The question: which media spend earns its keep, and how should next quarter's budget move to make more profit.</p>
      </div>

      <div className="ov-metrics">
        <Metric k="Revenue, modelled period" v={revenue ? inr(revenue) : "–"} n={revenue ? "Model expectation, all brands and channels" : "Available once a model is active"} />
        <Metric k="Driven by media" v={revenue ? `${((mediaRev / revenue) * 100).toFixed(1)}%` : "–"} n={revenue ? `${inr(mediaRev)} incl. retail media and halo` : ""} />
        <Metric k="Return on media" v={spend ? `${(incr / spend).toFixed(2)}×` : "–"} n={spend ? `ROAS on ${inr(spend)}; ${(prof / spend).toFixed(2)}× in contribution profit` : ""} />
        <Metric k="Profit from a better mix" v={bestGain ? `${bestGain.mean >= 0 ? "+" : ""}${inr(bestGain.mean)}` : "Not planned"}
          n={bestGain ? `Same budget, best saved plan; 90%: ${inr(bestGain.p05)} to ${inr(bestGain.p95)}` : <Link to={`${base}/scenarios`}>Run the scenario planner</Link>} />
        <Metric k="Model status" v={active ? (active.certified ? "Certified" : "Preliminary") : "None"}
          n={active ? `${active.spec.mode} fit · ${fails} fail, ${warns} warn${active.matches_current_data ? "" : " · data changed since"}` : <Link to={`${base}/model`}>Fit a model</Link>} />
      </div>

      {(winners.length > 0 || losers.length > 0) && (
        <div style={{ marginBottom: 18 }}>
          <Card title="What the evidence says">
            <ul className="ov-findings">
              {winners.slice(0, 3).length > 0 && <li><strong>Earning their keep:</strong> {winners.slice(0, 3).map((x) => `${x.brand} ${x.media} (${x.profit_return.mean.toFixed(2)}× profit per rupee)`).join(", ")}. Probability of being profitable 80% or higher.</li>}
              {losers.length > 0 && <li><strong>Not paying back on short-term profit:</strong> {plural(losers.length, "channel")} carrying {inr(losers.reduce((a, x) => a + x.spend, 0))} of spend, largest {losers.slice(0, 2).map((x) => x.key.replace("@", " · ")).join(" and ")}. Candidates for rework or a controlled test before cutting.</li>}
              {bestGain && <li><strong>Reallocation:</strong> the best saved plan adds {inr(bestGain.mean)} of contribution profit at the same budget{bestGain.p05 > 0 ? ", and the gain is positive across the 90% range." : "; the 90% range includes zero, so treat it as directional."}</li>}
            </ul>
            <div className="small muted" style={{ marginTop: 8 }}>Short-term effects only (eight-week carryover). Long-term brand building is not credited. <Link to={`${base}/results`}>Full results</Link></div>
          </Card>
        </div>
      )}

      <div className="ov-section-title">How this work was done</div>
      <div className="ov-steps">
        {steps.map((s) => (
          <div className="ov-step" key={s.n}>
            <div className="row" style={{ justifyContent: "space-between" }}><span className="num">{s.n}</span><StageBadge status={s.status ?? "pending"} /></div>
            <h3>{s.title}</h3>
            <p>{s.text}</p>
            <div className="assist"><span className="agent-mark" />{s.assist}</div>
            <Link className="more" to={s.to}>Open</Link>
          </div>
        ))}
      </div>

      <div style={{ marginBottom: 16 }}>
        <Card title="Pipeline" pad={false}>
          <div className="pipeline">
            {STAGES.map(([k, label], i) => (
              <div className="stage" key={k}>
                <div className="stage-n">{String(i + 1).padStart(2, "0")}</div>
                <div className="stage-name">{label}</div>
                <StageBadge status={r.stages[k] ?? "pending"} />
              </div>
            ))}
          </div>
        </Card>
      </div>
      <div>
        <Card title="Data received">
          <dl className="kv">
            <dt>Files</dt><dd>{r.files.length} · {r.files.reduce((a, f) => a + f.rows, 0).toLocaleString("en-IN")} raw rows</dd>
            <dt>Brands</dt><dd>{r.profile?.brands.join(", ") || "–"}</dd>
            <dt>Sales channels</dt><dd>{r.profile?.sales_channels.join(", ") || "–"}</dd>
            <dt>Media</dt><dd>{r.profile?.media.join(", ") || "–"}</dd>
            <dt>Panel</dt><dd>{r.panel ? (r.panel.model_ready ? <Badge tone="ok">Model-ready</Badge> : <Badge tone="bad">Not ready</Badge>) : <span className="muted">Not built yet</span>}{pending > 0 && <> · <Link to={`${base}/approvals`}>{pending} awaiting approval</Link></>}</dd>
          </dl>
        </Card>
      </div>
    </>
  );
}

function Metric({ k, v, n }: { k: string; v: string; n: React.ReactNode }) {
  return <div className="ov-metric"><div className="k">{k}</div><div className="v">{v}</div><div className="n">{n}</div></div>;
}
