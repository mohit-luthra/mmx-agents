import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { Link, useParams } from "react-router-dom";
import { keys, useAgentRuns, useHealth, useRunAction } from "../api/hooks";
import type { AgentRun } from "../api/types";
import { Badge, Card, Empty, ErrorNotice, Loading, SourceBadge, Spinner, useNotifyError } from "../components/ui";
import { AgentStrip, AgentTitle } from "../components/Charts";

const STATUS_TONE = { running: "info", completed: "ok", escalated: "warn", failed: "bad" } as const;

function Transcript({ run }: { run: AgentRun }) {
  return (
    <div className="transcript">
      {run.events.map((e) => (
        <div className="ev" key={e.seq}>
          <span className="ev-seq">{e.seq}</span>
          <span className="ev-kind">{e.kind}</span>
          <span><SourceBadge source={e.source} /></span>
          <span>
            {e.message}
            {e.kind === "llm" && typeof e.data?.latency_ms === "number" && (
              <span className="small muted"> · {String(e.data.provider)}/{String(e.data.model)} · {String(e.data.tokens_in ?? "–")} in / {String(e.data.tokens_out ?? "–")} out</span>
            )}
          </span>
        </div>
      ))}
    </div>
  );
}

export function AgentPage() {
  const { runId = "" } = useParams();
  const health = useHealth();
  const first = useAgentRuns(runId, false);
  const running = first.data?.some((a) => a.status === "running") ?? false;
  const runs = useAgentRuns(runId, running);
  const act = useRunAction(runId);
  const onError = useNotifyError();
  const list = runs.data ?? first.data ?? [];
  const latest = list[list.length - 1];
  const qc = useQueryClient();
  const prev = useRef<string | undefined>(undefined);
  useEffect(() => {
    // the agent changes run state in the background: refresh everything when it stops
    if (prev.current === "running" && latest && latest.status !== "running") {
      qc.invalidateQueries({ queryKey: keys.run(runId) });
      qc.invalidateQueries({ queryKey: keys.runs });
      qc.invalidateQueries({ queryKey: keys.actions(runId) });
    }
    prev.current = latest?.status;
  }, [latest?.status, latest, qc, runId]);

  return (
    <>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
        <AgentTitle name="Data Agent" role="From messy brand files to a model-ready panel: observe, plan, act, verify." />
        <button className="btn btn-accent" disabled={running || act.startAgent.isPending} onClick={() => act.startAgent.mutate("data_agent", { onError })}>
          {running ? <><Spinner /> Running</> : latest ? "Run again" : "Start Data Agent"}
        </button>
      </div>
      <AgentStrip steps={[{ label: "Profile files", kind: "det" }, { label: "Validators find issues", kind: "det" }, { label: "LLM picks among the fix options", kind: "llm" },
        { label: "Tier 1: apply with proof", kind: "det" }, { label: "Tier 2: you approve", kind: "human" }, { label: "Re-validate", kind: "det" }, { label: "Model-ready panel", kind: "det" }]} />
      <div className="notice notice-info" style={{ marginBottom: 16 }}>
        {health.data?.llm.available
          ? <>Planning uses <strong>{health.data.llm.provider}</strong> live. If it fails, the agent falls back to deterministic defaults and says so in the transcript.</>
          : <>No LLM is configured, so the agent plans with deterministic defaults. Configure a provider in <Link to="/settings">Settings</Link>.</>}
        <div className="legend" style={{ marginTop: 8 }}><span><SourceBadge source="live" /> LLM decision</span><span><SourceBadge source="deterministic" /> deterministic tool or rule</span><span><SourceBadge source="fallback" /> fallback path</span><span><SourceBadge source="replay" /> replayed from cache</span></div>
      </div>
      {runs.isError && <ErrorNotice error={runs.error} />}
      {first.isLoading ? <Loading /> : !latest ? (
        <Card><Empty>The agent has not run on this dataset yet.</Empty></Card>
      ) : (
        <div className="stack">
          <Card title={<div className="row"><h2>Latest run</h2><Badge tone={STATUS_TONE[latest.status as keyof typeof STATUS_TONE] ?? "neutral"}>{latest.status}</Badge></div>}
            actions={<span className="small muted">Iterations {latest.iterations} · LLM calls {latest.llm_calls} · mode {latest.llm_mode}</span>} pad={false}>
            <Transcript run={latest} />
          </Card>
          {latest.brief && (
            <Card title="Diagnostic brief">
              <dl className="kv">
                <dt>Why it stopped</dt><dd>{latest.brief.reason}</dd>
                <dt>Options</dt><dd><ul style={{ margin: 0, paddingLeft: 18 }}>{latest.brief.options.map((o, i) => <li key={i}>{o}</li>)}</ul></dd>
                {latest.brief.remaining_issues.length > 0 && <><dt>Remaining</dt><dd>{latest.brief.remaining_issues.join("; ")}</dd></>}
              </dl>
              <div className="row" style={{ marginTop: 12 }}><Link className="btn btn-primary" to={`/runs/${runId}/approvals`}>Open approvals</Link><Link className="btn" to={`/runs/${runId}/issues`}>Continue manually</Link></div>
            </Card>
          )}
        </div>
      )}
    </>
  );
}
