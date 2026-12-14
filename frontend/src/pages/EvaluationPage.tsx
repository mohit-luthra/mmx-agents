import { useParams } from "react-router-dom";
import { useEvaluation, useRun } from "../api/hooks";
import { Badge, Card, ErrorNotice, Kpi, Loading, PageHead } from "../components/ui";

export function EvaluationPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  const ev = useEvaluation(runId, run.data?.kind === "synthetic");
  if (run.isLoading || ev.isLoading) return <Loading />;
  if (ev.isError || !ev.data) return <ErrorNotice error={ev.error} />;
  const e = ev.data;
  return (
    <>
      <PageHead title="Evaluation" subtitle="Detection of planted problems against the sealed answer key. Visible to people only; no agent tool can read the sealed truth." />
      <div className="grid g3" style={{ marginBottom: 16 }}>
        <Kpi label="Planted problems" value={e.planted} note={`Seed ${e.seed} · ${e.mode} mode`} />
        <Kpi label="Detected" value={e.detected} note={e.note} />
        <Kpi label="Recall" value={e.recall === null ? "–" : `${Math.round(e.recall * 100)}%`} />
      </div>
      <Card pad={false}>
        <table>
          <thead><tr><th>Planted problem</th><th>Description</th><th>Expected check</th><th>Detected</th></tr></thead>
          <tbody>{e.rows.map((r) => (
            <tr key={r.planted}><td className="mono small">{r.planted}</td><td>{r.description}</td><td className="mono small">{r.expected_check}</td><td>{r.detected ? <Badge tone="ok">Yes</Badge> : <Badge tone="bad">Missed</Badge>}</td></tr>
          ))}</tbody>
        </table>
      </Card>
    </>
  );
}
