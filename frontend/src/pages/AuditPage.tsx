import { useState } from "react";
import { useParams } from "react-router-dom";
import { useActions, useLlmAudit, useRun, useRunAction } from "../api/hooks";
import { Badge, Card, Empty, ErrorNotice, Loading, PageHead, SourceBadge, TierBadge, useNotifyError } from "../components/ui";

export function AuditPage() {
  const { runId = "" } = useParams();
  const [tab, setTab] = useState<"recipe" | "actions" | "llm">("recipe");
  const run = useRun(runId);
  const actions = useActions(runId);
  const llm = useLlmAudit(runId);
  const act = useRunAction(runId);
  const onError = useNotifyError();
  if (run.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;

  return (
    <>
      <PageHead title="Recipe and audit" subtitle="The recipe replays on the immutable raw files to rebuild the working copy. Every action and every LLM call is logged, including the exact payload sent." />
      <div className="tabs">
        {([["recipe", "Recipe"], ["actions", "Action log"], ["llm", "LLM calls"]] as const).map(([k, l]) => (
          <button key={k} className={`tab ${tab === k ? "active" : ""}`} onClick={() => setTab(k)}>{l}</button>
        ))}
      </div>
      {tab === "recipe" && (
        <Card pad={false}>{!run.data.recipe.length ? <Empty>No changes yet.</Empty> : (
          <table>
            <thead><tr><th>#</th><th>Fix</th><th>Tier</th><th>By</th><th>Applied</th><th>Parameters</th><th></th></tr></thead>
            <tbody>{run.data.recipe.map((s, i) => (
              <tr key={s.step_id} className={s.undone ? "excluded" : ""}>
                <td>{i + 1}</td><td className="mono small">{s.fix_code}</td><td><TierBadge tier={s.tier} /></td>
                <td><Badge tone="outline">{s.applied_by}</Badge></td><td className="small">{s.applied_at.replace("T", " ").replace("+00:00", "")}</td>
                <td className="mono small" style={{ maxWidth: 380, wordBreak: "break-all" }}>{JSON.stringify(s.params).slice(0, 220)}</td>
                <td>{s.undone ? <Badge>undone</Badge> : <button className="btn btn-sm" disabled={act.undo.isPending} onClick={() => act.undo.mutate(s.step_id, { onError })}>Undo</button>}</td>
              </tr>
            ))}</tbody>
          </table>
        )}</Card>
      )}
      {tab === "actions" && (
        <Card pad={false}>{actions.isLoading ? <Loading /> : !actions.data?.length ? <Empty>No actions.</Empty> : (
          <table>
            <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Detail</th></tr></thead>
            <tbody>{[...actions.data].reverse().map((a, i) => {
              const { ts, actor, action, ...rest } = a as Record<string, unknown>;
              return <tr key={i}><td className="small">{String(ts).replace("T", " ").replace("+00:00", "")}</td><td><Badge tone="outline">{String(actor)}</Badge></td><td>{String(action)}</td><td className="mono small" style={{ wordBreak: "break-all" }}>{JSON.stringify(rest).slice(0, 260)}</td></tr>;
            })}</tbody>
          </table>
        )}</Card>
      )}
      {tab === "llm" && (
        <div className="stack">{llm.isLoading ? <Loading /> : !llm.data?.length ? <Card><Empty>No LLM calls on this run. With the LLM off, every decision is deterministic.</Empty></Card> : [...llm.data].reverse().map((c, i) => {
          const r = c as Record<string, unknown>;
          return (
            <Card key={i} title={<div className="row"><SourceBadge source={String(r.source)} /><span className="mono small">{String(r.provider)}/{String(r.model)}</span><Badge tone={r.ok ? "ok" : "bad"}>{r.ok ? "ok" : "failed"}</Badge></div>}
              actions={<span className="small muted">{String(r.latency_ms)} ms · {String(r.tokens_in ?? "–")} in / {String(r.tokens_out ?? "–")} out</span>}>
              <div className="grid g2"><div><h3 style={{ marginBottom: 6 }}>Payload sent (sanitised, no data rows)</h3><pre className="json">{JSON.stringify(r.payload, null, 2)}</pre></div>
                <div><h3 style={{ marginBottom: 6 }}>Response</h3><pre className="json">{typeof r.response === "string" ? r.response : JSON.stringify(r.response, null, 2)}</pre>{Boolean(r.error) && <div className="small" style={{ color: "var(--bad)", marginTop: 6 }}>{String(r.error)}</div>}</div></div>
            </Card>
          );
        })}</div>
      )}
    </>
  );
}
