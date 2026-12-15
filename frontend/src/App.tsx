import { Route, Routes } from "react-router-dom";
import { MethodologyPage } from "./pages/MethodologyPage";
import { Layout } from "./components/Layout";
import { AgentPage } from "./pages/AgentPage";
import { ApprovalsPage } from "./pages/ApprovalsPage";
import { AuditPage } from "./pages/AuditPage";
import { DataBrowserPage } from "./pages/DataBrowserPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { IssuesPage } from "./pages/IssuesPage";
import { ModelPage } from "./pages/ModelPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PanelPage } from "./pages/PanelPage";
import { ResultsPage } from "./pages/ResultsPage";
import { InsightsPage } from "./pages/InsightsPage";
import { ScenariosPage } from "./pages/ScenariosPage";
import { RunsPage } from "./pages/RunsPage";
import { SettingsPage } from "./pages/SettingsPage";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<RunsPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="methodology" element={<MethodologyPage />} />
        <Route path="runs/:runId" element={<OverviewPage />} />
        <Route path="runs/:runId/issues" element={<IssuesPage />} />
        <Route path="runs/:runId/agent" element={<AgentPage />} />
        <Route path="runs/:runId/approvals" element={<ApprovalsPage />} />
        <Route path="runs/:runId/data" element={<DataBrowserPage />} />
        <Route path="runs/:runId/panel" element={<PanelPage />} />
        <Route path="runs/:runId/audit" element={<AuditPage />} />
        <Route path="runs/:runId/evaluation" element={<EvaluationPage />} />
        <Route path="runs/:runId/model" element={<ModelPage />} />
        <Route path="runs/:runId/results" element={<ResultsPage />} />
        <Route path="runs/:runId/scenarios" element={<ScenariosPage />} />
        <Route path="runs/:runId/insights" element={<InsightsPage />} />
        <Route path="*" element={<div className="empty">Page not found.</div>} />
      </Route>
    </Routes>
  );
}
