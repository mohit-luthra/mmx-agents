import { NavLink, Outlet, useParams } from "react-router-dom";
import { useHealth, useRun } from "../api/hooks";
import { Badge, ErrorBoundary, Toasts } from "./ui";

let lastRunId: string | undefined; // keeps the run's navigation visible on run-independent pages (Methodology, Settings)

export function Layout() {
  const params = useParams();
  if (params.runId) lastRunId = params.runId;
  const runId = params.runId ?? lastRunId;
  const run = useRun(runId);
  const health = useHealth();
  const r = run.data;
  const issues = r?.issues.length ?? 0;
  const pending = r?.proposals.filter((p) => p.status === "pending").length ?? 0;
  const base = `/runs/${runId}`;

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-name">MMX Agents</div>
          <div className="brand-sub">Media ROI Workbench</div>
        </div>
        <nav className="nav">
          <NavLink to="/" end>Runs</NavLink>
          {runId && (
            <>
              <NavLink to={base} end>Overview</NavLink>
              <div className="nav-label">1 · Prepare the data</div>
              <NavLink to={`${base}/agent`}>Data Agent <Mark /></NavLink>
              <NavLink to={`${base}/issues`}>Data quality {issues > 0 && <span className="count">{issues}</span>}</NavLink>
              <NavLink to={`${base}/approvals`}>Approvals {pending > 0 && <span className="count">{pending}</span>}</NavLink>
              <NavLink to={`${base}/data`}>Data browser</NavLink>
              <NavLink to={`${base}/panel`}>Model-ready panel</NavLink>
              <NavLink to={`${base}/audit`}>Recipe and audit</NavLink>
              {r?.kind === "synthetic" && <NavLink to={`${base}/evaluation`}>Evaluation</NavLink>}
              <div className="nav-label">2 · Build the model</div>
              <NavLink to={`${base}/model`}>Model and Model Agent <Mark /></NavLink>
              <div className="nav-label">3 · Read the results</div>
              <NavLink to={`${base}/results`}>Results and ROI</NavLink>
              <NavLink to={`${base}/insights`}>Insights <Mark /></NavLink>
              <div className="nav-label">4 · Plan the budget</div>
              <NavLink to={`${base}/scenarios`}>Scenario planner <Mark /></NavLink>
            </>
          )}
          <div className="nav-label">Reference and system</div>
          <NavLink to="/methodology">Methodology</NavLink>
          <NavLink to="/settings">Settings</NavLink>
        </nav>
        {runId && <div className="nav-key"><span className="agent-mark" /> agent-assisted step</div>}
        <div className="sidebar-foot">v{health.data?.version ?? "–"} · {health.isError ? "backend offline" : "backend online"}</div>
      </aside>
      <div className="main">
        <header className="topbar">
          <div className="crumbs">{r ? <><span>Run</span> / <strong>{r.name}</strong></> : <strong>Workspace</strong>}</div>
          <div className="row">
            {health.isError ? <Badge tone="bad">Backend offline</Badge> : health.data?.llm.available
              ? <Badge tone="ok">LLM · {health.data.llm.provider}</Badge>
              : <Badge tone="neutral">LLM off · deterministic mode</Badge>}
          </div>
        </header>
        <main className="content">
          <ErrorBoundary label="This page">
            <Outlet />
          </ErrorBoundary>
        </main>
      </div>
      <Toasts />
    </div>
  );
}

/** Quiet marker for steps where an agent assists; the legend sits at the foot of the sidebar. */
function Mark() {
  return <span className="agent-mark" title="Agent-assisted step" aria-label="agent-assisted" />;
}
