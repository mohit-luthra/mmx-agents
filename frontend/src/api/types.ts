// Friendly aliases over the generated OpenAPI types (schema.d.ts is generated: `npm run gen:types`).
import type { components } from "./schema";

type S = components["schemas"];
export type RunState = S["RunState"];
export type RunSummary = S["RunSummary"];
export type Issue = S["Issue"];
export type FixCandidate = S["FixCandidate"];
export type Proposal = S["Proposal"];
export type Preview = S["Preview"];
export type RecipeStep = S["RecipeStep"];
export type AgentRun = S["AgentRun"];
export type AgentEvent = S["AgentEvent"];
export type PanelSummary = S["PanelSummary"];
export type GatewayStatus = S["GatewayStatus"];
export type LLMResult = S["LLMResult"];
export type StageStatus = S["StageStatus"];
export type Source = S["Source"];

export interface ApiErrorBody {
  code: string;
  message: string;
  fix?: string;
  detail?: Record<string, unknown>;
}

export interface TablePage {
  filename: string;
  total: number;
  offset: number;
  columns: string[];
  rows: Record<string, unknown>[];
}

export interface Evaluation {
  run_id: string;
  seed: number;
  mode: string;
  planted: number;
  detected: number;
  recall: number | null;
  note: string;
  rows: { planted: string; description: string; expected_check: string; detected: boolean }[];
}

export interface Registries {
  validators: string[];
  fix_codes: { key: string; title: string }[];
  llm_providers: string[];
  agents: string[];
  tools: { name: string; stage: string; tier: number; description: string }[];
  synthetic_injectors: { key: string; description: string }[];
}
