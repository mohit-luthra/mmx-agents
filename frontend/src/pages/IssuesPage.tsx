import { useState } from "react";
import { useParams } from "react-router-dom";
import { useRun, useRunAction } from "../api/hooks";
import type { Issue } from "../api/types";
import { Badge, Card, Empty, ErrorNotice, Loading, PageHead, SeverityBadge, TierBadge, useNotifyError } from "../components/ui";
import { useUi } from "../state/ui";

function IssueRow({ issue, runId }: { issue: Issue; runId: string }) {
  const [open, setOpen] = useState(false);
  const act = useRunAction(runId);
  const notify = useUi((s) => s.notify);
  const onError = useNotifyError();
  const busy = act.apply.isPending || act.propose.isPending;
  return (
    <>
      <tr onClick={() => setOpen(!open)} style={{ cursor: "pointer" }}>
        <td><SeverityBadge severity={issue.severity} /></td>
        <td><div style={{ fontWeight: 600 }}>{issue.title}</div><div className="small muted">{issue.message}</div></td>
        <td className="mono small">{issue.validator}</td>
        <td className="num">{issue.rows_affected.toLocaleString("en-IN")}</td>
        <td>{issue.candidates.length ? <TierBadge tier={issue.candidates[0].tier} /> : <Badge tone="neutral">Analyst</Badge>}</td>
      </tr>
      {open && (
        <tr><td colSpan={5} style={{ background: "#fbfcfd" }}>
          <div className="grid g2">
            <div>
              <h3 style={{ marginBottom: 8 }}>Evidence</h3>
              <pre className="json">{JSON.stringify(issue.evidence, null, 2)}</pre>
            </div>
            <div className="stack">
              <h3>Fix options</h3>
              {issue.candidates.length === 0 && <div className="muted">No automated option; resolve at source and re-upload.</div>}
              {issue.candidates.map((c, k) => (
                <div key={k} className="card" style={{ padding: 12 }}>
                  <div className="row"><span className="mono small">{c.fix_code}</span><TierBadge tier={c.tier} /></div>
                  <div className="small" style={{ margin: "6px 0 10px" }}>{c.rationale}</div>
                  {c.tier === 2 ? (
                    <button className="btn btn-sm" disabled={busy} onClick={() => act.propose.mutate({ issueId: issue.issue_id, option: k }, { onSuccess: () => notify("Sent to the Approvals inbox."), onError })}>Propose for approval</button>
                  ) : (
                    <button className="btn btn-sm btn-primary" disabled={busy} onClick={() => act.apply.mutate({ issueId: issue.issue_id, option: k }, { onSuccess: () => notify(`Applied ${c.fix_code}.`), onError })}>Apply</button>
                  )}
                </div>
              ))}
            </div>
          </div>
        </td></tr>
      )}
    </>
  );
}

export function IssuesPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  const act = useRunAction(runId);
  const onError = useNotifyError();
  if (run.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;
  const order = { blocker: 0, warn: 1, info: 2 } as Record<string, number>;
  const issues = [...run.data.issues].sort((a, b) => (order[a.severity] ?? 9) - (order[b.severity] ?? 9));
  return (
    <>
      <PageHead title="Data quality" subtitle="Deterministic checks. Each issue carries its evidence and the fix options the platform allows. Tier 1 runs with proof; Tier 2 needs approval of exact parameters. This is Manual mode: the same tools the Data Agent uses."
        actions={<button className="btn" disabled={act.validate.isPending} onClick={() => act.validate.mutate(undefined, { onError })}>Re-run checks</button>} />
      <Card pad={false}>
        {!issues.length ? <Empty>No open issues. Build the model-ready panel next.</Empty> : (
          <div className="table-wrap">
            <table>
              <thead><tr><th style={{ width: 90 }}>Severity</th><th>Issue</th><th>Check</th><th className="num">Rows</th><th>Action</th></tr></thead>
              <tbody>{issues.map((i) => <IssueRow key={i.issue_id} issue={i} runId={runId} />)}</tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
