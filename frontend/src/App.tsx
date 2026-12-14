import { Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AgentPage } from "./pages/AgentPage";
import { ApprovalsPage } from "./pages/ApprovalsPage";
import { AuditPage } from "./pages/AuditPage";
import { DataBrowserPage } from "./pages/DataBrowserPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { IssuesPage } from "./pages/IssuesPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PanelPage } from "./pages/PanelPage";
import { RunsPage } from "./pages/RunsPage";
import { SettingsPage } from "./pages/SettingsPage";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<RunsPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="runs/:runId" element={<OverviewPage />} />
        <Route path="runs/:runId/issues" element={<IssuesPage />} />
        <Route path="runs/:runId/agent" element={<AgentPage />} />
        <Route path="runs/:runId/approvals" element={<ApprovalsPage />} />
        <Route path="runs/:runId/data" element={<DataBrowserPage />} />
        <Route path="runs/:runId/panel" element={<PanelPage />} />
        <Route path="runs/:runId/audit" element={<AuditPage />} />
        <Route path="runs/:runId/evaluation" element={<EvaluationPage />} />
        <Route path="*" element={<div className="empty">Page not found.</div>} />
      </Route>
    </Routes>
  );
}
