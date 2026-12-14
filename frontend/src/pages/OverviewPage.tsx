import { Link, useParams } from "react-router-dom";
import { useRun } from "../api/hooks";
import { Badge, Card, ErrorNotice, Kpi, Loading, PageHead, StageBadge } from "../components/ui";

const STAGES: [string, string][] = [
  ["ingest", "Ingest"], ["validate", "Validate"], ["repair", "Repair"], ["panel", "Panel"],
  ["model", "Model"], ["results", "Results and ROI"], ["scenarios", "Scenarios"],
];

export function OverviewPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  if (run.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;
  const r = run.data;
  const sev = (s: string) => r.issues.filter((i) => i.severity === s).length;
  const pending = r.proposals.filter((p) => p.status === "pending").length;

  return (
    <>
      <PageHead title="Overview" subtitle={<>{r.kind === "synthetic" ? `Synthetic company, seed ${r.seed}, ${r.synth_mode} mode.` : "Uploaded client files."} Raw files are immutable; every change below is a replayable recipe step.</>}
        actions={<Link className="btn btn-accent" to={`/runs/${runId}/agent`}>Open Data Agent</Link>} />
      <Card title="MMX pipeline" pad={false}>
        <div className="pipeline">
          {STAGES.map(([k, label], i) => (
            <div className="stage" key={k}>
              <div className="stage-n">{String(i + 1).padStart(2, "0")}</div>
              <div className="stage-name">{label}</div>
              {i >= 4 ? <Badge tone="outline">Next release</Badge> : <StageBadge status={r.stages[k] ?? "pending"} />}
            </div>
          ))}
        </div>
      </Card>
      <div className="grid g4" style={{ margin: "16px 0" }}>
        <Kpi label="Files" value={r.files.length} note={`${r.files.reduce((a, f) => a + f.rows, 0).toLocaleString("en-IN")} raw rows`} />
        <Kpi label="Brands × channels" value={`${r.profile?.brands.length ?? 0} × ${r.profile?.sales_channels.length ?? 0}`} note={`${r.profile?.weeks ?? 0} weeks`} />
        <Kpi label="Open issues" value={r.issues.length} note={`${sev("blocker")} blocker · ${sev("warn")} warn · ${sev("info")} info`} />
        <Kpi label="Recipe steps" value={r.recipe.filter((s) => !s.undone).length} note={`${pending} awaiting approval`} />
      </div>
      <div className="grid g2">
        <Card title="Files received" pad={false}>
          <table>
            <thead><tr><th>File</th><th>Role</th><th className="num">Rows</th><th>Fingerprint</th></tr></thead>
            <tbody>{r.files.map((f) => (
              <tr key={f.filename}><td>{f.filename}</td><td><Badge tone="outline">{f.role.replace("_", " ")}</Badge></td><td className="num">{f.rows.toLocaleString("en-IN")}</td><td className="mono small">{f.sha}</td></tr>
            ))}</tbody>
          </table>
        </Card>
        <Card title="Coverage">
          <dl className="kv">
            <dt>Brands</dt><dd>{r.profile?.brands.join(", ") || "–"}</dd>
            <dt>Sales channels</dt><dd>{r.profile?.sales_channels.join(", ") || "–"}</dd>
            <dt>Media</dt><dd>{r.profile?.media.join(", ") || "–"}</dd>
            <dt>Panel</dt><dd>{r.panel ? (r.panel.model_ready ? <Badge tone="ok">Model-ready</Badge> : <Badge tone="bad">Not ready</Badge>) : <span className="muted">Not built yet</span>}</dd>
          </dl>
        </Card>
      </div>
    </>
  );
}
