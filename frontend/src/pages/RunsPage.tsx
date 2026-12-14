import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useCreateSynthetic, useRuns, useUpload } from "../api/hooks";
import { Badge, Card, Empty, ErrorNotice, Loading, PageHead, StageBadge, useNotifyError } from "../components/ui";

export function RunsPage() {
  const runs = useRuns();
  const create = useCreateSynthetic();
  const upload = useUpload();
  const nav = useNavigate();
  const onError = useNotifyError();
  const [seed, setSeed] = useState(42);
  const [mode, setMode] = useState<"matched" | "stress">("matched");
  const [files, setFiles] = useState<File[]>([]);

  return (
    <>
      <PageHead title="Runs" subtitle="Each run is one dataset with its own immutable raw files, repair recipe, approvals and audit trail." />
      <div className="grid g2" style={{ marginBottom: 24 }}>
        <Card title="Generate a synthetic company">
          <p className="muted" style={{ marginTop: 0 }}>
            Five FMCG brands, four sales channels, 156 weeks, with planted data problems and a sealed ground truth.
            Any seed produces a different dataset; the same seed reproduces it exactly.
          </p>
          <div className="row" style={{ alignItems: "flex-end" }}>
            <label className="field">Seed<input type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} style={{ width: 120 }} /></label>
            <label className="field">Mode
              <select value={mode} onChange={(e) => setMode(e.target.value as "matched" | "stress")}>
                <option value="matched">Matched (model's functional form)</option>
                <option value="stress">Stress (misspecified, confounded)</option>
              </select>
            </label>
            <button className="btn btn-primary" disabled={create.isPending}
              onClick={() => create.mutate({ seed, mode }, { onSuccess: (r) => nav(`/runs/${r.run_id}`), onError })}>
              {create.isPending ? "Generating" : "Generate dataset"}
            </button>
          </div>
        </Card>
        <Card title="Upload client files">
          <p className="muted" style={{ marginTop: 0 }}>CSV or Excel. Roles (sales, media, trade) are detected from names and columns. Raw files are stored read-only.</p>
          <div className="row">
            <input type="file" multiple accept=".csv,.xlsx,.xls" onChange={(e) => setFiles(Array.from(e.target.files ?? []))} />
            <button className="btn btn-primary" disabled={!files.length || upload.isPending}
              onClick={() => upload.mutate(files, { onSuccess: (r) => nav(`/runs/${r.run_id}`), onError })}>
              {upload.isPending ? "Uploading" : `Upload ${files.length || ""}`}
            </button>
          </div>
        </Card>
      </div>
      <Card title="All runs" pad={false}>
        {runs.isLoading ? <Loading /> : runs.isError ? <div className="card-body"><ErrorNotice error={runs.error} /></div> : !runs.data?.length ? (
          <Empty>No runs yet. Generate a synthetic company or upload files to begin.</Empty>
        ) : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Run</th><th>Type</th><th>Created</th><th className="num">Open issues</th><th className="num">Pending approvals</th><th>Validation</th><th>Panel</th></tr></thead>
              <tbody>
                {runs.data.map((r) => (
                  <tr key={r.run_id}>
                    <td><Link to={`/runs/${r.run_id}`}>{r.name}</Link><div className="small muted mono">{r.run_id}</div></td>
                    <td><Badge tone="outline">{r.kind}</Badge></td>
                    <td className="small">{r.created_at.replace("T", " ").replace("+00:00", " UTC")}</td>
                    <td className="num">{r.open_issues}</td>
                    <td className="num">{r.pending_approvals}</td>
                    <td><StageBadge status={r.stages.validate ?? "pending"} /></td>
                    <td><StageBadge status={r.stages.panel ?? "pending"} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
