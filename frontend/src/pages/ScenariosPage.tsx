import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { exportUrl, useFrontier, useHealth, useSavedScenarios, useScenarioActions, useScenarioBasis } from "../api/hooks";
import type { Gate, Q6, ScenarioAgentAnswer, ScenarioRequest, ScenarioResult } from "../api/types";
import { Badge, Card, Empty, ErrorNotice, Kpi, Loading, PageHead, SourceBadge, Spinner, inr, useNotifyError } from "../components/ui";
import { useUi } from "../state/ui";
import { AgentStrip, AgentTitle, ChangeBars, RangeBar } from "../components/Charts";
import { FrontierChart, ProfitWaterfall } from "../components/Viz";
import type { WaterfallStep } from "../api/types";

type Mode = ScenarioRequest["mode"];
const MODES: { mode: Mode; title: string; body: string }[] = [
  { mode: "reallocate_brand", title: "Better mix, same budget", body: "Each brand keeps its budget; money moves between that brand's channels. Pots (ATL, digital, retail) stay separate unless you allow moves." },
  { mode: "portfolio", title: "Portfolio (CMO view)", body: "Money can move across brands. Optionally change the total budget, e.g. +₹5 Cr." },
  { mode: "goal_seek", title: "Goal-seek", body: "Minimum spend to grow brand revenue by a target. Expected target, or a probability target (P(hit) ≥ 80%)." },
  { mode: "sizing", title: "Budget sizing", body: "Spend while the next rupee still returns more profit than the hurdle (marginal profit return = 1.0×)." },
  { mode: "cut", title: "Budget cut", body: "The smallest profit loss for an X% cut." },
];

const DEFAULTS: Partial<ScenarioRequest> = {
  lower: 0.7, upper: 1.3, enforce_weekly_cap: true, allow_pot_moves: false, include_weak: false, budget_change_pct: 0, cut_pct: 10,
  target_growth_pct: 1, target_kind: "expected", target_probability: 0.8, hurdle: 1, risk: "neutral", risk_lambda: 0.5, brands: [],
};
const CTONE = { pass: "ok", warn: "warn", fail: "bad", info: "info" } as const;
const pct = (v: number) => `${Math.floor(v * 100 + 0.5)}%`; // same half-up rounding as the backend headline
const isQ = (v: unknown): v is Q6 => typeof v === "object" && v !== null && "mean" in v;

function Gates({ gates }: { gates: Gate[] }) {
  if (!gates.length) return null;
  return <div className="row" style={{ marginTop: 8 }}>{gates.map((g, i) => <Badge key={i} tone={g.passed ? "ok" : "warn"}>{g.name}: {g.passed ? "passed" : "failed"}</Badge>)}</div>;
}

function Result({ r, onSave }: { r: ScenarioResult; onSave?: () => void }) {
  const o = r.outcome;
  const prof = isQ(o.incremental_profit) ? o.incremental_profit : null;
  const net = isQ(o.net_profit_after_spend) ? o.net_profit_after_spend : null;
  const isGoal = r.request.mode === "goal_seek";
  const isSizing = r.request.mode === "sizing";
  const rows = [...r.allocation].sort((a, b) => Math.abs(b.new_spend - b.current_spend) - Math.abs(a.new_spend - a.current_spend));
  return (
    <div className="stack">
      <div className={`notice ${r.status === "infeasible" ? "notice-warn" : "notice-info"}`}>
        <strong>{r.headline}</strong>
        {r.narrative && <div style={{ marginTop: 6 }}>{r.narrative}</div>}
        <div className="small" style={{ marginTop: 6 }}>Solved in {r.runtime_s.toFixed(1)} s on {String(r.allocation.length)} channel(s) · model {r.model_id} · deterministic optimizer</div>
      </div>
      {r.status === "infeasible" ? (
        <Card title="Why it is infeasible">
          <ul style={{ margin: 0, paddingLeft: 18 }}>{r.binding.map((b, i) => <li key={i}>{b}</li>)}</ul>
          <div style={{ marginTop: 10, fontWeight: 600 }}>Relax in this order (nothing was relaxed automatically)</div>
          <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{r.relaxations.map((b, i) => <li key={i}>{b}</li>)}</ul>
          {typeof o.max_growth_pct === "number" && <div className="small muted" style={{ marginTop: 8 }}>Maximum growth reachable within these bounds: {o.max_growth_pct.toFixed(2)}%.</div>}
        </Card>
      ) : (
        <>
          <div className="grid g4">
            <Kpi label="Spend" value={inr(r.totals.new_spend as number)} note={`${(r.totals.spend_change_pct as number) >= 0 ? "+" : ""}${(r.totals.spend_change_pct as number).toFixed(1)}% vs last year's quarter`} />
            {isSizing && net ? <Kpi label="Net profit after spend" value={inr(net.mean)} note={`90%: ${inr(net.p05)} to ${inr(net.p95)}`} />
              : prof && <Kpi label="Contribution profit vs current" value={`${prof.mean >= 0 ? "+" : ""}${inr(prof.mean)}`} note={`90%: ${inr(prof.p05)} to ${inr(prof.p95)}`} />}
            {isGoal ? <Kpi label="P(hit target)" value={pct(o.p_hit_predictive as number)} note={`posterior-predictive · parameter-only ${pct(o.p_hit_posterior as number)}`} />
              : <Kpi label="P(profit gain)" value={pct(o.p_profit_gain as number)} note="share of posterior draws" />}
            {isGoal ? <Kpi label="Target revenue" value={inr(o.target_revenue as number)} note={`expected at plan: ${inr(o.expected_revenue as number)}`} />
              : isQ(o.incremental_revenue) && <Kpi label="Revenue vs current" value={`${o.incremental_revenue.mean >= 0 ? "+" : ""}${inr(o.incremental_revenue.mean)}`} note={`90%: ${inr(o.incremental_revenue.p05)} to ${inr(o.incremental_revenue.p95)}`} />}
          </div>
          <div className="grid g2" style={{ alignItems: "start" }}>
            <Card title="Spend by channel: last year vs plan">
              <ChangeBars fmt={inr} rows={rows.filter((a) => a.optimised).slice(0, 12).map((a) => ({ label: a.key, before: a.current_spend, after: a.new_spend }))} />
            </Card>
            <Card title={isGoal ? "Revenue at plan vs target" : "Is the gain proven?"}>
              {isSizing && net ? <RangeBar label="Net profit after spend, 90% interval" p05={net.p05} mean={net.mean} p95={net.p95} fmt={inr} />
                : prof && <RangeBar label={r.request.mode === "cut" ? "Profit change from the cut, 90% interval" : "Contribution profit vs current plan, 90% interval"} p05={prof.p05} mean={prof.mean} p95={prof.p95} fmt={inr} />}
              {isQ(o.incremental_revenue) && <RangeBar label="Revenue vs current plan, 90% interval" p05={o.incremental_revenue.p05} mean={o.incremental_revenue.mean} p95={o.incremental_revenue.p95} fmt={inr} />}
              {isGoal && <div className="small muted" style={{ marginTop: 6 }}>P(hit) counts parameter uncertainty and week-to-week demand noise (posterior-predictive), verified on independent draws.</div>}
            </Card>
          </div>
          {Array.isArray(o.waterfall) && (o.waterfall as unknown as WaterfallStep[]).length > 0 && prof && (
            <div style={{ marginBottom: 16 }}>
              <Card title="Where the profit comes from · change by channel move">
                <ProfitWaterfall steps={o.waterfall as unknown as WaterfallStep[]} total={prof.mean} />
              </Card>
            </div>
          )}
          <Card title="Recommended allocation" actions={onSave && !r.saved ? <button className="btn btn-primary btn-sm" onClick={onSave}>Save scenario</button> : r.saved ? <Badge tone="ok">saved</Badge> : null} pad={false}>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Channel</th><th>Pot</th><th className="num">Last year</th><th className="num">Plan</th><th className="num">Change</th><th className="num">Bounds</th><th className="num">mROAS at plan</th><th className="num">Marginal profit / ₹</th><th>Flags</th></tr></thead>
                <tbody>{rows.map((a) => (
                  <tr key={a.key}>
                    <td>{a.key}{a.excluded_reason && <div className="small muted">{a.excluded_reason}</div>}</td><td className="small">{a.pot}</td>
                    <td className="num">{inr(a.current_spend)}</td><td className="num"><strong>{inr(a.new_spend)}</strong></td>
                    <td className="num" style={{ color: a.change_pct > 0.5 ? "var(--ok)" : a.change_pct < -0.5 ? "var(--bad)" : undefined }}>{a.change_pct >= 0 ? "+" : ""}{a.change_pct.toFixed(1)}%</td>
                    <td className="num small muted">{a.optimised ? `${a.lower.toFixed(2)}–${a.upper.toFixed(2)}×` : "held"}</td>
                    <td className="num">{a.mroas_new?.toFixed(2) ?? "–"}</td><td className="num">{a.marginal_profit_new?.toFixed(2) ?? "–"}</td>
                    <td>{a.at_bound && <Badge tone="outline">at {a.at_bound}</Badge>} {a.beyond_history && <Badge tone="warn">beyond history</Badge>} {a.weakly_supported && <Badge tone="warn">weakly supported</Badge>}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </Card>
        </>
      )}
      {(r.checks.length > 0 || r.warnings.length > 0) && (
        <div className="grid g2">
          <Card title="Solution checks" pad={false}>
            <table><tbody>{r.checks.map((c, i) => <tr key={i}><td>{c.name}<div className="small muted">{c.detail}</div></td><td><Badge tone={CTONE[c.status]}>{c.status}</Badge></td></tr>)}</tbody></table>
          </Card>
          <Card title="Warnings and assumptions">
            <ul style={{ margin: 0, paddingLeft: 18 }} className="small">
              {r.warnings.map((w, i) => <li key={i}>{w}</li>)}
              {Object.entries(r.basis).map(([k, v]) => <li key={k} className="muted">{k.replace(/_/g, " ")}: {String(v)}</li>)}
            </ul>
          </Card>
        </div>
      )}
    </div>
  );
}

export function ScenariosPage() {
  const { runId = "" } = useParams();
  const basis = useScenarioBasis(runId);
  const saved = useSavedScenarios(runId);
  const health = useHealth();
  const act = useScenarioActions(runId);
  const notify = useUi((s) => s.notify);
  const onError = useNotifyError();
  const [req, setReq] = useState<Partial<ScenarioRequest>>({ ...DEFAULTS, mode: "reallocate_brand" });
  const [result, setResult] = useState<ScenarioResult | null>(null);
  const [goal, setGoal] = useState("");
  const [agentAns, setAgentAns] = useState<ScenarioAgentAnswer | null>(null);
  const set = (p: Partial<ScenarioRequest>) => setReq((r) => ({ ...r, ...p }));
  const quarterSpend = useMemo(() => (basis.data?.channels ?? []).reduce((a, c) => a + c.spend, 0), [basis.data]);

  if (basis.isLoading) return <Loading what="Preparing the plan simulator" />;
  if (basis.isError) return (<><PageHead title="Scenario planner" /><ErrorNotice error={basis.error} />
    <div className="small muted" style={{ marginTop: 8 }}>Scenarios need an active model: <Link to={`/runs/${runId}/model`}>Model page</Link>.</div></>);
  const b = basis.data!;
  const mode = req.mode as Mode;

  const runForm = () => act.run.mutate(req, { onSuccess: (r) => { setResult(r); setAgentAns(null); }, onError });
  const runAgent = () => act.agent.mutate(goal, {
    onSuccess: (a) => { setAgentAns(a); if (a.result) { setResult({ ...a.result, narrative: a.narrative }); if (a.request) setReq({ ...DEFAULTS, ...a.request }); } },
    onError,
  });
  const save = (r: ScenarioResult) => act.save.mutate({ scenarioId: r.scenario_id, name: `${r.request.mode} · ${new Date().toLocaleString()}`, narrative: r.narrative },
    { onSuccess: (s) => { setResult(s); notify("Scenario saved to scenarios.json."); }, onError });

  return (
    <>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
        <AgentTitle name="Scenario Agent" role="Budget questions in plain language, answered by a deterministic profit optimizer." />
        <a className="btn" href={exportUrl(runId, "scenarios")}>Download scenarios.json</a>
      </div>
      <div className="small muted" style={{ marginBottom: 10 }}>Optimizer on the active model's posterior draws; the objective is contribution profit, never revenue. Plan quarter: {String(b.basis.plan_weeks)}.</div>
      <AgentStrip steps={[{ label: "Goal in plain language", kind: "human" }, { label: "LLM fills a typed request", kind: "llm" }, { label: "Pydantic validates", kind: "det" },
        { label: "Optimizer / goal-seek (multi-start)", kind: "det" }, { label: "Constraint and optimality checks", kind: "det" }, { label: "Narrative + grounding gate", kind: "llm" },
        { label: "You save the scenario", kind: "human" }]} />

      <Card title={<div className="row"><h2>Ask the Scenario Agent</h2><Badge tone="outline">same optimizer as the form below</Badge></div>}>
        {!health.data?.llm.available && <div className="notice notice-info" style={{ marginBottom: 10 }}>The LLM is off: use the form below. It runs the same optimizer; only the narrative is missing.</div>}
        <div className="row">
          <input style={{ flex: 1, minWidth: 320 }} placeholder='e.g. "What budget do I need to grow Brand B revenue 1% with 80% confidence?"' value={goal} onChange={(e) => setGoal(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && goal.trim().length > 2 && runAgent()} />
          <button className="btn btn-accent" disabled={act.agent.isPending || goal.trim().length < 3 || !health.data?.llm.available} onClick={runAgent}>{act.agent.isPending ? <><Spinner /> Thinking</> : "Ask"}</button>
        </div>
        <div className="row small muted" style={{ marginTop: 8 }}>Try:
          {["Find a better mix for Brand A with the same budget", "We have an extra 5 Cr across the portfolio. Where should it go?", "What is the minimum spend to grow Brand B revenue by 1%?", "Cut the total budget by 10% with the least damage", "Grow Brand B revenue 10%"].map((t) =>
            <button key={t} className="btn btn-sm" onClick={() => setGoal(t)}>{t}</button>)}
        </div>
        {agentAns && (
          <div style={{ marginTop: 12 }}>
            <div className="row"><SourceBadge source={agentAns.source} /> <span className="small muted">{agentAns.provider}/{agentAns.model} · {agentAns.llm_calls} LLM call(s)</span></div>
            {agentAns.parse_notes.length > 0 && <ul className="small muted" style={{ margin: "6px 0 0", paddingLeft: 18 }}>{agentAns.parse_notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}
            {agentAns.error && <div className="notice notice-warn" style={{ marginTop: 8 }}>{agentAns.narrative}</div>}
            {agentAns.request && <div className="small mono muted" style={{ marginTop: 6 }}>Typed request: {JSON.stringify(Object.fromEntries(Object.entries(agentAns.request).filter(([k, v]) => DEFAULTS[k as keyof ScenarioRequest] !== v && k !== "multipliers" && k !== "starts")))}</div>}
            <Gates gates={agentAns.gates} />
            {agentAns.alternative && (
              <div className="notice notice-warn" style={{ marginTop: 8 }}>
                <div>{agentAns.alternative_note}</div>
                <div className="row" style={{ marginTop: 6 }}>
                  <button className="btn btn-sm" onClick={() => setResult(agentAns.alternative as unknown as ScenarioResult)}>Show the relaxed version</button>
                  {agentAns.result && <button className="btn btn-sm" onClick={() => setResult({ ...(agentAns.result as unknown as ScenarioResult), narrative: agentAns.narrative })}>Show the requested version</button>}
                </div>
              </div>
            )}
          </div>
        )}
      </Card>

      <div style={{ marginTop: 16 }}>
        <Card title="Manual mode: the same optimizer as a form (works with the LLM off)">
          <div className="tabs">{MODES.map((m) => <button key={m.mode} className={`tab ${mode === m.mode ? "active" : ""}`} onClick={() => set({ mode: m.mode, lower: m.mode === "cut" ? 0.5 : 0.7, upper: m.mode === "goal_seek" || m.mode === "sizing" ? 2.0 : 1.3 })}>{m.title}</button>)}</div>
          <div className="small muted" style={{ marginBottom: 12 }}>{MODES.find((m) => m.mode === mode)?.body}</div>
          <div className="grid g4">
            <label className="field">Brands
              <select multiple value={req.brands} onChange={(e) => set({ brands: Array.from(e.target.selectedOptions).map((o) => o.value) })} style={{ height: 84 }}>
                {b.brands.map((x) => <option key={x} value={x}>{x}</option>)}
              </select><span className="small muted">None selected = all</span></label>
            <label className="field">Channel band (× last year)
              <div className="row"><input type="number" step="0.05" min="0" max="1" value={req.lower} onChange={(e) => set({ lower: +e.target.value })} style={{ width: 80 }} />
                <span>to</span><input type="number" step="0.05" min="1" max="3" value={req.upper} onChange={(e) => set({ upper: +e.target.value })} style={{ width: 80 }} /></div></label>
            {mode === "portfolio" && <label className="field">Total budget change (%)<input type="number" step="1" value={req.budget_change_pct} onChange={(e) => set({ budget_change_pct: +e.target.value })} />
              <span className="small muted">Quarter budget {inr(quarterSpend)}; +₹5 Cr = {quarterSpend ? `+${((5e7 / quarterSpend) * 100).toFixed(1)}%` : "–"}</span></label>}
            {mode === "cut" && <label className="field">Cut (%)<input type="number" step="1" min="0" max="60" value={req.cut_pct} onChange={(e) => set({ cut_pct: +e.target.value })} /></label>}
            {mode === "sizing" && <label className="field">Hurdle (marginal profit return)<input type="number" step="0.05" value={req.hurdle} onChange={(e) => set({ hurdle: +e.target.value })} /></label>}
            {mode === "goal_seek" && <>
              <label className="field">Revenue growth target (%)<input type="number" step="0.1" value={req.target_growth_pct} onChange={(e) => set({ target_growth_pct: +e.target.value })} /></label>
              <label className="field">Target type
                <select value={req.target_kind} onChange={(e) => set({ target_kind: e.target.value as "expected" | "probability" })}>
                  <option value="expected">Expected revenue reaches target</option><option value="probability">P(revenue ≥ target) ≥ …</option>
                </select>
                {req.target_kind === "probability" && <input type="number" step="0.05" min="0.5" max="0.99" value={req.target_probability} onChange={(e) => set({ target_probability: +e.target.value })} />}</label>
            </>}
            <div className="field">Constraints
              <label className="small"><input type="checkbox" checked={req.enforce_weekly_cap} onChange={(e) => set({ enforce_weekly_cap: e.target.checked })} /> Weekly cap: ≤ 1.2× historical weekly max</label>
              <label className="small"><input type="checkbox" checked={req.allow_pot_moves} onChange={(e) => set({ allow_pot_moves: e.target.checked })} /> Allow moves between budget pots</label>
              <label className="small"><input type="checkbox" checked={req.include_weak} onChange={(e) => set({ include_weak: e.target.checked })} /> Include weakly measured channels</label>
              <label className="small"><input type="checkbox" checked={req.risk === "cvar"} onChange={(e) => set({ risk: e.target.checked ? "cvar" : "neutral" })} /> Risk-aware (CVaR penalty on worst 10%)</label>
            </div>
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <button className="btn btn-primary" disabled={act.run.isPending} onClick={runForm}>{act.run.isPending ? <><Spinner /> Optimising (multi-start)</> : "Run scenario"}</button>
            <span className="small muted">SLSQP with {req.starts ?? 4} starts; constraints and marginal returns re-checked independently. Typically 1 to 15 seconds.</span>
          </div>
        </Card>
      </div>

      {result && <div style={{ marginTop: 16 }}><Result r={result} onSave={() => save(result)} /></div>}

      <div style={{ marginTop: 16 }}>
        <FrontierCard runId={runId} />
      </div>
      <div style={{ marginTop: 16 }}>
        <Card title="Saved scenarios" pad={false}>
          {saved.isError ? <ErrorNotice error={saved.error} /> : !(saved.data ?? []).length ? <Empty>No saved scenarios yet. Saved scenarios carry their inputs, constraints, assumptions and model version.</Empty> : (
            <table>
              <thead><tr><th>Name</th><th>Mode</th><th>Headline</th><th>Model</th><th></th></tr></thead>
              <tbody>{saved.data!.map((s) => (
                <tr key={s.scenario_id}><td className="small">{s.request.name ?? s.scenario_id}</td><td>{s.request.mode}</td><td className="small">{s.headline}</td><td className="mono small">{s.model_id}</td>
                  <td><button className="btn btn-sm" onClick={() => setResult(s)}>Open</button></td></tr>
              ))}</tbody>
            </table>
          )}
        </Card>
      </div>
    </>
  );
}


function FrontierCard({ runId }: { runId: string }) {
  const [on, setOn] = useState(false);
  const f = useFrontier(runId, on);
  return (
    <Card title="Budget frontier · how much to spend in total" actions={!on && <button className="btn btn-sm" onClick={() => setOn(true)}>Compute frontier</button>}>
      {!on ? <div className="small muted">Re-optimises the allocation at thirteen total budgets, from 0.2× to 1.5× of last year's plan quarter, and plots net profit after media spend. Takes about 15 to 60 seconds the first time, then it is cached with the model.</div>
        : f.isLoading ? <Loading what="Optimising thirteen budgets" /> : f.isError || !f.data ? <ErrorNotice error={f.error} /> : f.data.points.length < 2 ? <Empty>Not enough feasible budgets to draw a frontier.</Empty> : <>
          <FrontierChart points={f.data.points} current={f.data.current} best={f.data.best} />
          <div className="small muted">{f.data.method} {f.data.best && f.data.current && (f.data.best.scale < 1
            ? `On short-term contribution profit, net profit is highest at ${f.data.best.scale}× of last year's budget: most of the marginal rupee earns less than it costs. Media that builds long-term brand equity is not credited here, so read this as the short-term ceiling, not a recommendation to cut.`
            : f.data.best.scale > 1 ? `Net profit keeps rising up to ${f.data.best.scale}× of last year's budget: the marginal rupee still pays back.` : "Last year's total budget is at the profit-maximising level.")}</div>
        </>}
    </Card>
  );
}
