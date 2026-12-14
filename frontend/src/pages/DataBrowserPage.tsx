import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { useRun, useTablePage } from "../api/hooks";
import { Card, ErrorNotice, Loading, PageHead } from "../components/ui";

export function DataBrowserPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  const [file, setFile] = useState("");
  const [offset, setOffset] = useState(0);
  const [flagged, setFlagged] = useState(false);
  useEffect(() => { if (!file && run.data?.files.length) setFile(run.data.files[0].filename); }, [run.data, file]);
  const page = useTablePage(runId, file, offset, flagged);
  if (run.isLoading) return <Loading />;
  if (run.isError || !run.data) return <ErrorNotice error={run.error} />;
  const cols = (page.data?.columns ?? []).filter((c) => c !== "_exclude");

  return (
    <>
      <PageHead title="Data browser" subtitle="The working copy: raw rows plus flags. Nothing is deleted; excluded rows are greyed and changed values keep their original in orig_ columns." />
      <Card title={<div className="row">
        <select value={file} onChange={(e) => { setFile(e.target.value); setOffset(0); }}>{run.data.files.map((f) => <option key={f.filename} value={f.filename}>{f.filename}</option>)}</select>
        <label className="row small"><input type="checkbox" checked={flagged} onChange={(e) => { setFlagged(e.target.checked); setOffset(0); }} /> Flagged rows only</label>
      </div>} actions={page.data && <span className="small muted">{offset + 1}–{Math.min(offset + 50, page.data.total)} of {page.data.total.toLocaleString("en-IN")}
        <button className="btn btn-sm" style={{ marginLeft: 8 }} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</button>
        <button className="btn btn-sm" style={{ marginLeft: 4 }} disabled={offset + 50 >= page.data.total} onClick={() => setOffset(offset + 50)}>Next</button></span>} pad={false}>
        {page.isLoading ? <Loading /> : page.isError ? <div className="card-body"><ErrorNotice error={page.error} /></div> : (
          <div className="table-wrap" style={{ maxHeight: 620 }}>
            <table>
              <thead><tr>{cols.map((c) => <th key={c}>{c === "_row" ? "row" : c === "_flags" ? "flags" : c}</th>)}</tr></thead>
              <tbody>{page.data?.rows.map((r, i) => (
                <tr key={i} className={r._exclude ? "excluded" : ""}>{cols.map((c) => <td key={c} className={typeof r[c] === "number" ? "num small" : "small"}>{r[c] === null || r[c] === undefined ? "–" : String(r[c])}</td>)}</tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
