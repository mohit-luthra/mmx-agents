import { useParams } from "react-router-dom";
import { useRun, useRunAction } from "../api/hooks";
import { Badge, Card, Empty, ErrorNotice, Kpi, Loading, PageHead, inr, useNotifyError } from "../components/ui";

export function PanelPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  const act = useRunAction(runId);
  const onError = useNotifyError();
  if (run.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;
  const p = run.data.panel;
  return (
    <>
      <PageHead title="Model-ready panel" subtitle="Three fact tables, each at its own grain. National media is never joined onto sales rows, so spend cannot be counted once per sales channel."
        actions={<button className="btn btn-primary" disabled={act.panel.isPending} onClick={() => act.panel.mutate(undefined, { onError })}>{act.panel.isPending ? "Building" : p ? "Rebuild panel" : "Build panel"}</button>} />
      {!p ? <Card><Empty>Not built yet. Resolve blockers, then build.</Empty></Card> : (
        <div className="stack">
          <div className={`notice ${p.model_ready ? "notice-ok" : "notice-bad"}`}>
            <strong>{p.model_ready ? "Model-ready." : "Not model-ready."}</strong>
            {p.blocking_reasons.length > 0 && <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>{p.blocking_reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>}
          </div>
          <div className="grid g3">
            <Kpi label="Spend reconciliation" value={p.spend_reconciles ? "Pass" : "Fail"} note={`Source ${inr(p.spend_source_total)} · panel ${inr(p.spend_panel_total)}`} />
            <Kpi label="Unique keys" value={p.tables.every((t) => t.unique_key_ok) ? "Pass" : "Fail"} note="Among in-model rows, per table grain" />
            <Kpi label="Rows excluded" value={p.tables.reduce((a, t) => a + t.rows_flagged_excluded, 0).toLocaleString("en-IN")} note="Kept and flagged, never deleted" />
          </div>
          <Card title="Fact tables" pad={false}>
            <table>
              <thead><tr><th>Table</th><th>Grain</th><th className="num">Rows</th><th className="num">Excluded</th><th>Key check</th></tr></thead>
              <tbody>{p.tables.map((t) => (
                <tr key={t.name}><td className="mono small">{t.name}</td><td className="small">{t.grain.join(" × ")}</td><td className="num">{t.rows.toLocaleString("en-IN")}</td><td className="num">{t.rows_flagged_excluded.toLocaleString("en-IN")}</td><td>{t.unique_key_ok ? <Badge tone="ok">Unique</Badge> : <Badge tone="bad">Duplicates</Badge>}</td></tr>
              ))}</tbody>
            </table>
          </Card>
        </div>
      )}
    </>
  );
}
