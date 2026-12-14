import type { Preview } from "../api/types";

const ID_COLS = ["file", "row", "week_start", "brand", "sales_channel", "media"];

/** Shows identifiers plus only the columns that differ, so the approver sees exactly what changes. */
export function PreviewDiff({ preview }: { preview: Preview }) {
  const before = preview.before ?? [];
  const after = preview.after ?? [];
  const byRow = new Map(before.map((r) => [String(r.row), r]));
  const allCols = Array.from(new Set([...before, ...after].flatMap((r) => Object.keys(r)))).filter((c) => !c.startsWith("orig_") && c !== "_exclude" && c !== "new");
  const changed = allCols.filter((c) => !ID_COLS.includes(c) && after.some((a) => {
    const b = byRow.get(String(a.row));
    return !b || String(b[c] ?? "") !== String(a[c] ?? "");
  }));
  const ids = ID_COLS.filter((c) => allCols.includes(c));
  const show = (v: unknown) => (v === null || v === undefined || v === "" ? "–" : String(v));

  return (
    <div className="stack">
      <div><strong>{preview.summary}</strong> <span className="muted small">· {preview.rows_affected.toLocaleString("en-IN")} row(s) affected; sample of {after.length}</span></div>
      {after.length === 0 ? <div className="small muted">No row-level change (annotation only).</div> : (
        <div className="table-wrap" style={{ maxHeight: 260 }}>
          <table>
            <thead>
              <tr>{ids.map((c) => <th key={c}>{c}</th>)}{changed.map((c) => <th key={c} colSpan={2} style={{ borderLeft: "1px solid var(--line)" }}>{c === "_flags" ? "flags" : c}</th>)}</tr>
              <tr>{ids.map((c) => <th key={c} />)}{changed.map((c) => [<th key={c + "b"} style={{ borderLeft: "1px solid var(--line)" }}>before</th>, <th key={c + "a"}>after</th>])}</tr>
            </thead>
            <tbody>{after.map((a, i) => {
              const b = byRow.get(String(a.row));
              return (
                <tr key={i}>
                  {ids.map((c) => <td key={c} className="small">{show(a[c])}</td>)}
                  {changed.map((c) => [
                    <td key={c + "b"} className="small muted" style={{ borderLeft: "1px solid var(--line-2)" }}>{b ? show(b[c]) : "new row"}</td>,
                    <td key={c + "a"} className="small" style={{ fontWeight: 600 }}>{show(a[c])}</td>,
                  ])}
                </tr>
              );
            })}</tbody>
          </table>
        </div>
      )}
    </div>
  );
}
