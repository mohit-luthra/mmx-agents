import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { post, request } from "./client";
import type {
  ModelResults, ModelVersion,
  AgentRun, Evaluation, GatewayStatus, LLMResult, Proposal, RecipeStep, Registries, RunState, RunSummary, TablePage,
} from "./types";

const enc = encodeURIComponent;
export const keys = {
  runs: ["runs"] as const,
  run: (id: string) => ["run", id] as const,
  agents: (id: string) => ["agents", id] as const,
  actions: (id: string) => ["actions", id] as const,
  audit: (id: string) => ["audit", id] as const,
  evaluation: (id: string) => ["evaluation", id] as const,
  llm: ["llm"] as const,
  models: (id: string) => ["models", id] as const,
  results: (id: string, m: string) => ["results", id, m] as const,
  meta: ["meta"] as const,
};

export const useHealth = () =>
  useQuery({ queryKey: ["health"], queryFn: () => request<{ status: string; version: string; llm: { provider: string; available: boolean } }>("/api/health"), refetchInterval: 15_000, retry: false });

export const useRuns = () => useQuery({ queryKey: keys.runs, queryFn: () => request<RunSummary[]>("/api/runs") });

export const useRun = (id?: string) =>
  useQuery({ queryKey: keys.run(id ?? ""), queryFn: () => request<RunState>(`/api/runs/${enc(id!)}`), enabled: !!id, refetchOnMount: "always" });

export const useAgentRuns = (id: string, live: boolean) =>
  useQuery({ queryKey: keys.agents(id), queryFn: () => request<AgentRun[]>(`/api/runs/${enc(id)}/agents`), refetchInterval: live ? 1000 : false });

export const useActions = (id: string) => useQuery({ queryKey: keys.actions(id), queryFn: () => request<Record<string, unknown>[]>(`/api/runs/${enc(id)}/actions`) });
export const useLlmAudit = (id: string) => useQuery({ queryKey: keys.audit(id), queryFn: () => request<Record<string, unknown>[]>(`/api/runs/${enc(id)}/llm-audit`) });
export const useEvaluation = (id: string, enabled: boolean) =>
  useQuery({ queryKey: keys.evaluation(id), queryFn: () => request<Evaluation>(`/api/runs/${enc(id)}/evaluation`), enabled, retry: false });
export const useTablePage = (id: string, file: string, offset: number, flagged: boolean) =>
  useQuery({
    queryKey: ["table", id, file, offset, flagged],
    queryFn: () => request<TablePage>(`/api/runs/${enc(id)}/files/${enc(file)}?offset=${offset}&limit=50&flagged=${flagged}`),
    enabled: !!file,
  });
export const useLlmStatus = () => useQuery({ queryKey: keys.llm, queryFn: () => request<GatewayStatus>("/api/llm/status") });
export const useRegistries = () => useQuery({ queryKey: keys.meta, queryFn: () => request<Registries>("/api/meta/registries") });

function useInvalidateRun(id: string) {
  const qc = useQueryClient();
  return () => {
    qc.invalidateQueries({ queryKey: keys.run(id) });
    qc.invalidateQueries({ queryKey: keys.agents(id) });
    qc.invalidateQueries({ queryKey: keys.actions(id) });
    qc.invalidateQueries({ queryKey: keys.runs });
  };
}

export function useCreateSynthetic() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (b: { seed: number; mode: "matched" | "stress"; name?: string }) => post<RunState>("/api/runs/synthetic", b),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.runs }),
  });
}

export function useUpload() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (files: File[]) => {
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));
      return request<RunState>("/api/runs/upload", { method: "POST", body: fd });
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.runs }),
  });
}

export function useRunAction(id: string) {
  const done = useInvalidateRun(id);
  return {
    validate: useMutation({ mutationFn: () => post<RunState>(`/api/runs/${enc(id)}/validate`), onSuccess: done }),
    panel: useMutation({ mutationFn: () => post<RunState>(`/api/runs/${enc(id)}/panel`), onSuccess: done }),
    apply: useMutation({ mutationFn: (v: { issueId: string; option: number }) => post<RecipeStep>(`/api/runs/${enc(id)}/issues/${enc(v.issueId)}/apply`, { option: v.option }), onSuccess: done }),
    propose: useMutation({ mutationFn: (v: { issueId: string; option: number }) => post<Proposal>(`/api/runs/${enc(id)}/issues/${enc(v.issueId)}/propose`, { option: v.option }), onSuccess: done }),
    approve: useMutation({ mutationFn: (v: { proposalId: string; note?: string }) => post(`/api/runs/${enc(id)}/proposals/${enc(v.proposalId)}/approve`, { note: v.note }), onSuccess: done }),
    reject: useMutation({ mutationFn: (v: { proposalId: string; note?: string }) => post<Proposal>(`/api/runs/${enc(id)}/proposals/${enc(v.proposalId)}/reject`, { note: v.note }), onSuccess: done }),
    undo: useMutation({ mutationFn: (stepId: string) => post<RunState>(`/api/runs/${enc(id)}/recipe/${enc(stepId)}/undo`, {}), onSuccess: done }),
    startAgent: useMutation({ mutationFn: (agent: string) => post<AgentRun>(`/api/runs/${enc(id)}/agents/${enc(agent)}/start`), onSuccess: done }),
  };
}

export function useLlmActions() {
  const qc = useQueryClient();
  const done = () => qc.invalidateQueries({ queryKey: keys.llm });
  return {
    configure: useMutation({ mutationFn: (b: { provider?: string; model?: string; egress?: string }) => post<GatewayStatus>("/api/llm/config", b), onSuccess: done }),
    test: useMutation({ mutationFn: () => post<LLMResult>("/api/llm/test"), onSuccess: done }),
    reset: useMutation({ mutationFn: () => post<GatewayStatus>("/api/llm/reset-breaker"), onSuccess: done }),
  };
}

export const useModels = (id: string) =>
  useQuery({
    queryKey: keys.models(id),
    queryFn: () => request<ModelVersion[]>(`/api/runs/${enc(id)}/models`),
    refetchInterval: (q) => ((q.state.data ?? []).some((m) => m.status === "running" || m.status === "queued") ? 3000 : false),
  });

export const useModelResults = (id: string, modelId?: string) =>
  useQuery({ queryKey: keys.results(id, modelId ?? ""), queryFn: () => request<ModelResults>(`/api/runs/${enc(id)}/models/${enc(modelId!)}/results`), enabled: !!modelId, retry: false });

export function useModelActions(id: string) {
  const qc = useQueryClient();
  const done = () => {
    qc.invalidateQueries({ queryKey: keys.models(id) });
    qc.invalidateQueries({ queryKey: keys.run(id) });
  };
  return {
    start: useMutation({ mutationFn: (b: { mode: string; variant: string }) => post<ModelVersion>(`/api/runs/${enc(id)}/models`, b), onSuccess: done }),
    activate: useMutation({ mutationFn: (m: string) => post<ModelVersion>(`/api/runs/${enc(id)}/models/${enc(m)}/activate`), onSuccess: done }),
    stop: useMutation({ mutationFn: (m: string) => post<ModelVersion>(`/api/runs/${enc(id)}/models/${enc(m)}/stop`), onSuccess: done }),
  };
}

// ---------------------------------------------------------------- decisions, insights, calibration
import type {
  Advisory, CalibrationProposal, ChangeLog, Decomposition, InsightAnswer, LiftStudy, MenuTemplate, Reconciliation,
  ScenarioAgentAnswer, ScenarioBasis, ScenarioRequest, ScenarioResult,
} from "./types";

export const useScenarioBasis = (id: string) =>
  useQuery({ queryKey: ["scenario-basis", id], queryFn: () => request<ScenarioBasis>(`/api/runs/${enc(id)}/scenarios/basis`), retry: false });
export const useSavedScenarios = (id: string) =>
  useQuery({ queryKey: ["scenarios", id], queryFn: () => request<ScenarioResult[]>(`/api/runs/${enc(id)}/scenarios`), retry: false });

export function useScenarioActions(id: string) {
  const qc = useQueryClient();
  return {
    run: useMutation({ mutationFn: (r: Partial<ScenarioRequest>) => request<ScenarioResult>(`/api/runs/${enc(id)}/scenarios/run`, { method: "POST", body: JSON.stringify(r) }) }),
    save: useMutation({
      mutationFn: (v: { scenarioId: string; name?: string; narrative?: string | null }) => post<ScenarioResult>(`/api/runs/${enc(id)}/scenarios/${enc(v.scenarioId)}/save`, { name: v.name, narrative: v.narrative }),
      onSuccess: () => qc.invalidateQueries({ queryKey: ["scenarios", id] }),
    }),
    agent: useMutation({ mutationFn: (goal: string) => post<ScenarioAgentAnswer>(`/api/runs/${enc(id)}/scenario-agent`, { goal }) }),
  };
}

export const useInsightMenu = (id: string) =>
  useQuery({ queryKey: ["insight-menu", id], queryFn: () => request<{ llm_available: boolean; templates: MenuTemplate[] }>(`/api/runs/${enc(id)}/insights/menu`), retry: false });
export const useInsightHistory = (id: string) =>
  useQuery({ queryKey: ["insight-history", id], queryFn: () => request<InsightAnswer[]>(`/api/runs/${enc(id)}/insights/history`), retry: false });

export function useInsightActions(id: string) {
  const qc = useQueryClient();
  const done = () => qc.invalidateQueries({ queryKey: ["insight-history", id] });
  return {
    ask: useMutation({ mutationFn: (question: string) => post<InsightAnswer>(`/api/runs/${enc(id)}/insights/ask`, { question }), onSuccess: done }),
    template: useMutation({ mutationFn: (v: { template_id: string; params: Record<string, string> }) => post<InsightAnswer>(`/api/runs/${enc(id)}/insights/template`, v), onSuccess: done }),
    reconcile: useMutation({ mutationFn: (v: { key: string; platform_roas: number }) => post<Reconciliation>(`/api/runs/${enc(id)}/insights/reconcile`, v) }),
  };
}

export const useCalibrations = (id: string) =>
  useQuery({ queryKey: ["calibrations", id], queryFn: () => request<CalibrationProposal[]>(`/api/runs/${enc(id)}/calibrations`) });

export function useCalibrationActions(id: string) {
  const qc = useQueryClient();
  const done = () => qc.invalidateQueries({ queryKey: ["calibrations", id] });
  return {
    check: useMutation({ mutationFn: (s: LiftStudy) => post<CalibrationProposal>(`/api/runs/${enc(id)}/calibrations/check`, s), onSuccess: done }),
    decide: useMutation({
      mutationFn: (v: { proposalId: string; approve: boolean; param_hash: string }) =>
        post<CalibrationProposal>(`/api/runs/${enc(id)}/calibrations/${enc(v.proposalId)}/decide`, { approve: v.approve, param_hash: v.param_hash, user: "analyst" }),
      onSuccess: done,
    }),
    refit: useMutation({
      mutationFn: (v: { ids: string[]; mode: string }) => post<ModelVersion>(`/api/runs/${enc(id)}/models`, { mode: v.mode, variant: "champion", calibration_ids: v.ids }),
      onSuccess: () => { done(); qc.invalidateQueries({ queryKey: keys.models(id) }); },
    }),
  };
}

export const useDecomposition = (id: string, modelId?: string) =>
  useQuery({ queryKey: ["decomposition", id, modelId ?? ""], queryFn: () => request<Decomposition>(`/api/runs/${enc(id)}/decomposition`), enabled: !!modelId, retry: false, staleTime: 60_000 });
export const useChangeLog = (id: string, modelId?: string) =>
  useQuery({ queryKey: ["change-log", id, modelId ?? ""], queryFn: () => request<ChangeLog>(`/api/runs/${enc(id)}/change-log`), enabled: !!modelId, retry: false });
export const useAdvisories = (id: string, modelId?: string) =>
  useQuery({ queryKey: ["advisories", id, modelId ?? ""], queryFn: () => request<{ model_id: string; advisories: Advisory[] }>(`/api/runs/${enc(id)}/advisories`), enabled: !!modelId, retry: false });

export const exportUrl = (id: string, name: string) => `/api/runs/${enc(id)}/export/${enc(name)}`;

// ---------------------------------------------------------------- results charts, promotions, calibration
import type { Bridge, FitSeries, Frontier } from "./types";

export const useFitSeries = (id: string, modelId?: string, brand?: string) =>
  useQuery({
    queryKey: ["fit-series", id, modelId ?? "", brand ?? ""],
    queryFn: () => request<FitSeries>(`/api/runs/${enc(id)}/fit-series${brand && brand !== "All" ? `?brand=${enc(brand)}` : ""}`),
    enabled: !!modelId, retry: false, staleTime: 60_000,
  });
export const useBridge = (id: string, modelId: string | undefined, a: string, b: string, brand?: string) =>
  useQuery({
    queryKey: ["bridge", id, modelId ?? "", a, b, brand ?? ""],
    queryFn: () => request<Bridge>(`/api/runs/${enc(id)}/bridge?period_a=${enc(a)}&period_b=${enc(b)}${brand && brand !== "All" ? `&brand=${enc(brand)}` : ""}`),
    enabled: !!modelId && !!a && !!b && a !== b, retry: false, staleTime: 60_000,
  });
export const useFrontier = (id: string, enabled: boolean) =>
  useQuery({ queryKey: ["frontier", id], queryFn: () => request<Frontier>(`/api/runs/${enc(id)}/scenarios/frontier`), enabled, retry: false, staleTime: 300_000 });

import type { CalibrationEffect, PromoRoi } from "./types";
export const usePromoRoi = (id: string, modelId?: string) =>
  useQuery({ queryKey: ["promo-roi", id, modelId ?? ""], queryFn: () => request<PromoRoi>(`/api/runs/${enc(id)}/promo-roi`), enabled: !!modelId, retry: false, staleTime: 60_000 });
export const useCalibrationEffect = (id: string, modelId?: string) =>
  useQuery({ queryKey: ["calibration-effect", id, modelId ?? ""], queryFn: () => request<CalibrationEffect>(`/api/runs/${enc(id)}/calibration-effect`), enabled: !!modelId, retry: false });
