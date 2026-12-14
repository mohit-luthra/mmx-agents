import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { post, request } from "./client";
import type {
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
