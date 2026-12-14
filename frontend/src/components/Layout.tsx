import { NavLink, Outlet, useParams } from "react-router-dom";
import { useHealth, useRun } from "../api/hooks";
import { Badge, ErrorBoundary, Toasts } from "./ui";

export function Layout() {
  const { runId } = useParams();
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
              <div className="nav-label">Data preparation</div>
              <NavLink to={base} end>Overview</NavLink>
              <NavLink to={`${base}/issues`}>Data quality {issues > 0 && <span className="count">{issues}</span>}</NavLink>
              <NavLink to={`${base}/agent`}>Data Agent</NavLink>
              <NavLink to={`${base}/approvals`}>Approvals {pending > 0 && <span className="count">{pending}</span>}</NavLink>
              <NavLink to={`${base}/data`}>Data browser</NavLink>
              <NavLink to={`${base}/panel`}>Model-ready panel</NavLink>
              <NavLink to={`${base}/audit`}>Recipe and audit</NavLink>
              {r?.kind === "synthetic" && <NavLink to={`${base}/evaluation`}>Evaluation</NavLink>}
              <div className="nav-label">Modelling · next release</div>
              <a className="disabled">Model</a>
              <a className="disabled">Results and ROI</a>
              <a className="disabled">Scenarios</a>
            </>
          )}
          <div className="nav-label">System</div>
          <NavLink to="/settings">Settings</NavLink>
        </nav>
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
