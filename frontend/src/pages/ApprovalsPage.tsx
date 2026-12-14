import { useState } from "react";
import { useParams } from "react-router-dom";
import { useRun, useRunAction } from "../api/hooks";
import type { Proposal } from "../api/types";
import { Badge, Card, Empty, ErrorNotice, Loading, PageHead, TierBadge, useNotifyError } from "../components/ui";
import { PreviewDiff } from "../components/PreviewDiff";
import { useUi } from "../state/ui";

function ProposalCard({ p, runId }: { p: Proposal; runId: string }) {
  const act = useRunAction(runId);
  const notify = useUi((s) => s.notify);
  const onError = useNotifyError();
  const [note, setNote] = useState("");
  const busy = act.approve.isPending || act.reject.isPending;
  return (
    <Card title={<div className="row"><span className="mono small">{p.fix_code}</span><TierBadge tier={p.tier} /><Badge tone="outline">by {p.proposed_by}</Badge></div>}
      actions={<span className="small muted">{p.created_at.replace("T", " ").replace("+00:00", " UTC")}</span>}>
      <div className="stack">
        <div><h3 style={{ marginBottom: 4 }}>Rationale</h3>{p.rationale}</div>
        {p.preview && <PreviewDiff preview={p.preview} />}
        <details><summary className="small muted" style={{ cursor: "pointer" }}>Exact parameters and evidence</summary>
          <div className="grid g2" style={{ marginTop: 8 }}><pre className="json">{JSON.stringify(p.params, null, 2)}</pre><pre className="json">{JSON.stringify(p.evidence, null, 2)}</pre></div>
        </details>
        <div className="row">
          <input placeholder="Note (optional)" value={note} onChange={(e) => setNote(e.target.value)} style={{ flex: 1 }} />
          <button className="btn btn-danger" disabled={busy} onClick={() => act.reject.mutate({ proposalId: p.proposal_id, note }, { onSuccess: () => notify("Rejected; it will not be proposed again for this dataset."), onError })}>Reject</button>
          <button className="btn btn-primary" disabled={busy} onClick={() => act.approve.mutate({ proposalId: p.proposal_id, note }, { onSuccess: () => notify("Approved and applied with a token bound to these exact parameters."), onError })}>Approve and apply</button>
        </div>
      </div>
    </Card>
  );
}

export function ApprovalsPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  if (run.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;
  const pending = run.data.proposals.filter((p) => p.status === "pending");
  const decided = run.data.proposals.filter((p) => p.status !== "pending");
  return (
    <>
      <PageHead title="Approvals" subtitle="Changes that alter what the model means. Approval is bound to the exact parameters, this dataset version, your user and an expiry; if anything changes, it must be approved again." />
      <div className="stack">
        {!pending.length ? <Card><Empty>Nothing awaiting approval.</Empty></Card> : pending.map((p) => <ProposalCard key={p.proposal_id} p={p} runId={runId} />)}
        {decided.length > 0 && (
          <Card title="Decided" pad={false}>
            <table>
              <thead><tr><th>Fix</th><th>Status</th><th>By</th><th>Note</th></tr></thead>
              <tbody>{decided.map((p) => (
                <tr key={p.proposal_id}><td className="mono small">{p.fix_code}</td><td><Badge tone={p.status === "applied" ? "ok" : p.status === "rejected" ? "bad" : "neutral"}>{p.status}</Badge></td><td>{p.decided_by ?? "–"}</td><td className="small">{p.decision_note ?? ""}</td></tr>
              ))}</tbody>
            </table>
          </Card>
        )}
      </div>
    </>
  );
}
