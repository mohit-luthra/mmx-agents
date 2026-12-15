import { Cited } from "../components/Cited";
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useHealth, useInsightActions, useInsightHistory, useInsightMenu } from "../api/hooks";
import type { InsightAnswer, MenuTemplate } from "../api/types";
import { Badge, Card, Empty, ErrorNotice, Loading, PageHead, SourceBadge, Spinner, useNotifyError } from "../components/ui";
import { AgentStrip, AgentTitle, IntervalChart, ShareBar } from "../components/Charts";

const SUGGESTED = [
  "Which brands have the highest profit return from digital?",
  "Is YouTube working for Brand A?",
  "Is B:YOUTUBE better than B:TV?",
  "Why did Brand C revenue change between 2024 and 2025?",
  "Is A:META saturated?",
  "Where should an extra 5 Cr go across the portfolio?",
  "What is the weather in Delhi?",
];

function cell(v: unknown): string {
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(2);
  if (v === null || v === undefined) return "–";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function ToolTable({ rows }: { rows: Record<string, unknown>[] }) {
  if (!rows?.length) return null;
  const cols = Object.keys(rows[0]).filter((c) => !["decision_label", "level", "metric"].includes(c)).slice(0, 9);
  return (
    <div className="table-wrap" style={{ marginTop: 6 }}>
      <table><thead><tr>{cols.map((c) => <th key={c}>{c.replace(/_/g, " ")}</th>)}</tr></thead>
        <tbody>{rows.slice(0, 12).map((r, i) => <tr key={i}>{cols.map((c) => <td key={c} className="small">{cell(r[c])}</td>)}</tr>)}</tbody></table>
    </div>
  );
}

const TYPE_COLORS: Record<string, string> = { ATL: "#051c2c", DIGITAL: "#2251ff", RETAIL: "#00a9f4", BTL: "#7b61ff", HALO: "#8a94a0", PROMO: "#d97706", PRICE: "#b42318", DISTRIBUTION: "#1b7f5a", SEASONALITY: "#9aa5b1" };

/** A chart drawn only from this turn's tool output (same numbers the gates checked). */
function AnswerChart({ a }: { a: InsightAnswer }) {
  const t = a.tool_calls.find((c) => !c.error && ["roi_table", "compare_channels", "profitability"].includes(c.tool));
  if (t?.output.table?.length) {
    const rows = (t.output.table as Record<string, unknown>[]).slice(0, 8).filter((r) => typeof r.mean === "number");
    const isProfit = String(rows[0]?.metric ?? "").startsWith("profit");
    return (
      <div style={{ marginTop: 10, maxWidth: 680 }}>
        <IntervalChart rows={rows.map((r) => ({ label: String(r.key), mean: r.mean as number, lo: r.p05 as number, hi: r.p95 as number,
          ref: isProfit ? 1 : ((r.breakeven_roas as number | null) ?? null) }))} refLabel={isProfit ? "breakeven 1.0×" : "breakeven ROAS"} />
      </div>
    );
  }
  const c = a.tool_calls.find((x) => !x.error && x.tool === "contributions");
  const roll = (c?.output.stats as { type_rollup?: { type: string; share_pct: number }[]; baseline_share_pct?: number } | undefined);
  if (roll?.type_rollup) {
    return <div style={{ marginTop: 10, maxWidth: 680 }}><ShareBar parts={[{ label: "Baseline", value: roll.baseline_share_pct ?? 0, color: "#cfd6de" },
      ...roll.type_rollup.map((t) => ({ label: t.type, value: t.share_pct, color: TYPE_COLORS[t.type] ?? "#999" }))]} /></div>;
  }
  return null;
}

function Answer({ a }: { a: InsightAnswer }) {
  return (
    <>
      <div className="chat-q">{a.question}</div>
      <div className="chat-a">
        <div style={{ whiteSpace: "pre-wrap" }}><Cited text={a.answer} /></div>
        <AnswerChart a={a} />
        <div className="chat-meta">
          <SourceBadge source={a.source} />
          <Badge tone="outline">intent: {a.intent}</Badge>
          {a.gates.map((g, i) => <Badge key={i} tone={g.passed ? "ok" : "warn"}>{g.name}: {g.passed ? "passed" : "failed"}</Badge>)}
          {a.regenerated && <Badge tone="warn">regenerated once</Badge>}
          {a.fell_back_to_table && <Badge tone="warn">replaced by tool table</Badge>}
          <span className="small muted">{a.llm_calls} LLM call(s) · {(a.latency_ms / 1000).toFixed(1)} s{a.provider ? ` · ${a.provider}/${a.model}` : ""}</span>
        </div>
        {a.gates.some((g) => !g.passed) && <div className="small muted" style={{ marginTop: 6 }}>{a.gates.filter((g) => !g.passed).map((g) => `${g.name}: ${g.detail}`).join(" · ")}</div>}
        {a.tool_calls.map((t, i) => (
          <details className="tool" key={i}>
            <summary>Tool: <span className="mono">{t.tool}</span> {Object.keys(t.args).length > 0 && <span className="mono">{JSON.stringify(t.args)}</span>} {t.error ? <Badge tone="bad">error</Badge> : <span>· {t.output.summary}</span>}</summary>
            {t.error ? <div className="small">{t.error}</div> : <>
              {t.output.stats && <div className="small mono muted" style={{ marginTop: 4 }}>{JSON.stringify(t.output.stats).slice(0, 600)}</div>}
              <ToolTable rows={t.output.table ?? []} />
            </>}
          </details>
        ))}
        {a.scenario?.result && <div className="small" style={{ marginTop: 8 }}>Handed to the Scenario Agent: {a.scenario.result.headline} <Link to="../scenarios" relative="path">Open the Scenario planner</Link></div>}
      </div>
    </>
  );
}

function Menu({ templates, onRun, busy }: { templates: MenuTemplate[]; onRun: (id: string, p: Record<string, string>) => void; busy: boolean }) {
  const [sel, setSel] = useState(templates[0]?.template_id ?? "");
  const t = templates.find((x) => x.template_id === sel);
  const [params, setParams] = useState<Record<string, string>>({});
  useEffect(() => {
    if (t) setParams(Object.fromEntries(t.params.map((p, i) => [p.name, p.options[Math.min(i, p.options.length - 1)] ?? ""])));
  }, [sel]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!t) return null;
  return (
    <div className="row">
      <select value={sel} onChange={(e) => setSel(e.target.value)}>{templates.map((x) => <option key={x.template_id} value={x.template_id}>{x.label}</option>)}</select>
      {t.params.map((p) => (
        <label key={p.name} className="row small">{p.label}
          <select value={params[p.name] ?? ""} onChange={(e) => setParams({ ...params, [p.name]: e.target.value })}>{p.options.map((o) => <option key={o}>{o}</option>)}</select>
        </label>
      ))}
      <button className="btn btn-primary" disabled={busy} onClick={() => onRun(sel, params)}>Run</button>
    </div>
  );
}

export function InsightsPage() {
  const { runId = "" } = useParams();
  const health = useHealth();
  const menu = useInsightMenu(runId);
  const hist = useInsightHistory(runId);
  const act = useInsightActions(runId);
  const onError = useNotifyError();
  const [q, setQ] = useState("");
  const [answers, setAnswers] = useState<InsightAnswer[]>([]);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { if (hist.data && !answers.length) setAnswers(hist.data.slice(-6)); }, [hist.data]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [answers.length]);
  const llm = !!health.data?.llm.available;
  const busy = act.ask.isPending || act.template.isPending;

  if (menu.isLoading) return <Loading />;
  if (menu.isError) return (<><PageHead title="Insights" /><ErrorNotice error={menu.error} />
    <div className="small muted" style={{ marginTop: 8 }}>Insights read the active model: <Link to={`/runs/${runId}/model`}>Model page</Link>.</div></>);

  const ask = (text: string) => {
    if (text.trim().length < 2) return;
    act.ask.mutate(text.trim(), { onSuccess: (a) => { setAnswers((x) => [...x, a]); setQ(""); }, onError });
  };

  return (
    <>
      <AgentTitle name="Insights Agent" role="Ask the model in plain language: ROI, contributions, saturation, model quality, budget." />
      <div className="small muted" style={{ marginBottom: 10, maxWidth: 980 }}>The agent only chooses read-only tools. Every number in an answer must appear in that turn's tool output, and every claim needs its statistic:
        P(X &gt; Y) for comparisons, P(profit return &gt; 1) for "makes money", a Shapley contribution change for "why", and an optimizer result for any budget move.
        Concept questions are answered only from the <Link to="/methodology">Methodology</Link> and must cite it; any stated rule or threshold must match it.</div>
      <AgentStrip steps={[{ label: "Classify intent", kind: "llm" }, { label: "Choose read-only tools", kind: "llm" }, { label: "Run tools", kind: "det" },
        { label: "Compose answer", kind: "llm" }, { label: "Numeric grounding gate", kind: "det" }, { label: "Claim, rule and citation checks", kind: "det" },
        { label: "Regenerate once, else tool table", kind: "det" }]} />
      {!llm && <div className="notice notice-info" style={{ marginBottom: 16 }}>The LLM is off, so the chat runs as a question menu: the same tools behind fixed templates. Configure a provider in <Link to="/settings">Settings</Link>.</div>}
      <Card title="Conversation" actions={<span className="small muted">Answers are logged for the audit trail and adoption metrics</span>}>
        <div className="chat" style={{ minHeight: 160 }}>
          {!answers.length ? <Empty>No questions yet. Try one of the suggestions below.</Empty> : answers.map((a, i) => <Answer key={i} a={a} />)}
          {busy && <div className="chat-a"><Spinner /> Choosing tools, running them, checking the answer…</div>}
          <div ref={end} />
        </div>
        <div className="row" style={{ marginTop: 14 }}>
          <input style={{ flex: 1, minWidth: 320 }} placeholder={llm ? "Ask about ROI, contributions, saturation, model quality or budget…" : "LLM off: use the question menu below"}
            value={q} disabled={!llm} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && !busy && ask(q)} />
          <button className="btn btn-accent" disabled={!llm || busy || q.trim().length < 2} onClick={() => ask(q)}>Ask</button>
        </div>
        {llm && <div className="row small muted" style={{ marginTop: 8 }}>Suggestions: {SUGGESTED.map((s) => <button key={s} className="btn btn-sm" disabled={busy} onClick={() => ask(s)}>{s}</button>)}</div>}
      </Card>
      <div style={{ marginTop: 16 }}>
        <Card title="Question menu (works with the LLM off)">
          <Menu templates={menu.data!.templates} busy={busy} onRun={(id, p) => act.template.mutate({ template_id: id, params: p }, { onSuccess: (a) => setAnswers((x) => [...x, a]), onError })} />
        </Card>
      </div>
    </>
  );
}
