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

export type ModelVersion = S["ModelVersion"];
export type ModelResults = S["ModelResults"];
export type ScoreRow = S["ScoreRow"];
export type FitMode = S["FitMode"];
export type Variant = S["Variant"];

export interface Q { mean: number; p05: number; p50: number; p95: number }
export interface RoiRow {
  key: string; brand: string; media: string; media_type: string; level: "brand" | "cell"; cell: string | null;
  spend: number; incremental_revenue: Q; roas: Q; profit_return: Q; mroas: Q; marginal_profit_return: Q;
  effective_margin: number; marginal_effective_margin: number; breakeven_roas: number | null; p_profitable: number;
  contribution_share_by_cell: Record<string, number>; label: string; spend_proxy: boolean;
}
export interface CurvePoint extends Q { multiplier: number; spend: number; beyond_history: boolean }
export interface Curve { key: string; brand: string; media: string; points: CurvePoint[] }
export interface RecoveryRow { key: string; brand: string; media: string; level: string; label: string; true_roas: number; est_mean: number; p05: number; p95: number; covered: boolean; abs_error: number }

// ---------------------------------------------------------------- decisions, insights, calibration
export interface Check { name: string; status: "pass" | "warn" | "fail" | "info"; detail: string }
export interface AllocationRow {
  key: string; brand: string; media: string; pot: string; current_spend: number; new_spend: number; change_pct: number; multiplier: number;
  lower: number; upper: number; at_bound: string | null; optimised: boolean; excluded_reason: string | null; mroas_new: number | null;
  marginal_profit_new: number | null; beyond_history: boolean; weakly_supported: boolean;
}
export interface Q6 { mean: number; p05: number; p10: number; p50: number; p90: number; p95: number }
export interface ScenarioRequest {
  mode: "reallocate_brand" | "portfolio" | "goal_seek" | "sizing" | "cut" | "what_if";
  brands: string[]; lower: number; upper: number; enforce_weekly_cap: boolean; allow_pot_moves: boolean; include_weak: boolean;
  budget_change_pct: number; cut_pct: number; target_growth_pct: number; target_kind: "expected" | "probability"; target_probability: number;
  hurdle: number; risk: "neutral" | "cvar"; risk_lambda: number; multipliers: Record<string, number>; starts: number; name?: string | null;
}
export interface ScenarioResult {
  scenario_id: string; run_id: string; model_id: string; created_at: string; request: ScenarioRequest; status: "optimal" | "infeasible" | "evaluated";
  headline: string; basis: Record<string, unknown>; allocation: AllocationRow[]; totals: Record<string, number | string[]>;
  outcome: Record<string, Q6 | number>; checks: Check[]; warnings: string[]; binding: string[]; relaxations: string[]; runtime_s: number;
  saved: boolean; source: string; narrative: string | null;
}
export interface ScenarioBasis {
  model_id: string; basis: Record<string, string | number>; brands: string[];
  channels: { key: string; brand: string; media: string; pot: string; kind: string; cell: string | null; spend: number; weekly_cap_multiplier: number; label: string }[];
  basis_revenue_by_brand: Record<string, number>;
}
export interface Gate { name: string; passed: boolean; detail: string }
export interface ToolCallRecord { tool: string; args: Record<string, unknown>; output: { summary?: string; table?: Record<string, unknown>[]; stats?: Record<string, unknown> }; error: string | null }
export interface InsightAnswer {
  question: string; intent: string; answer: string; tool_calls: ToolCallRecord[]; gates: Gate[]; claim_types: string[]; source: string;
  provider: string; model: string; llm_calls: number; latency_ms: number; regenerated: boolean; fell_back_to_table: boolean;
  scenario: ScenarioAgentAnswer | null; created_at: string;
}
export interface MenuTemplate { template_id: string; label: string; params: { name: string; label: string; options: string[] }[] }
export interface ScenarioAgentAnswer {
  goal: string; request: ScenarioRequest | null; result: ScenarioResult | null; narrative: string; gates: Gate[]; source: string; provider: string;
  model: string; llm_calls: number; parse_notes: string[]; error: string | null; alternative?: ScenarioResult | null; alternative_note?: string | null;
}
export interface CalibrationStep { step: string; status: "pass" | "warn" | "fail" | "info"; detail: string }
export interface LiftStudy { key: string; estimand: "incremental_roas" | "pct_sales_lift" | "brand_awareness"; estimate: number; ci_low?: number | null; ci_high?: number | null; ci_level: number; start?: string | null; end?: string | null; test_spend_inr?: number | null; source: string }
export interface CalibrationProposal {
  proposal_id: string; study: LiftStudy; status: "needs_info" | "declined" | "pending" | "approved" | "rejected"; steps: CalibrationStep[];
  prior: Record<string, unknown> | null; current_model: Record<string, number | string> | null; param_hash: string; created_at: string;
  decided_by: string | null; decided_at: string | null; used_by_models: string[];
}
export interface Contribution { group: string; type: string; total: { mean: number; p05: number; p95: number }; share_of_prediction: number; by_period: number[] }
export interface BrandDecomp {
  brand: string; periods: string[]; baseline: { mean: number; p05: number; p95: number }; baseline_by_period: number[];
  prediction: { mean: number; p05: number; p95: number }; prediction_by_period: number[]; actual_observed_by_period: number[];
  residual_observed_by_period: number[]; residual_observed_total: number; contributions: Contribution[];
  type_rollup: { type: string; total: { mean: number; p05: number; p95: number }; share_of_prediction: number }[];
  reconciliation_rel_error: number; orderings: number; draws: number;
}
export interface Decomposition { model_id: string; brands: BrandDecomp[]; reference_levels: { group: string; removed_means: string }[]; method: string; scale: string }
export interface Advisory { kind: string; brand: string; channels: string[]; finding: string; remedy: string; correlation?: number }
export interface ChangeLog { active: string; previous: string | null; band_pct?: number; differences?: string; rows: { key: string; old_roas: number; new_roas: number; change_pct: number; flagged: boolean; reason: string }[]; note: string }
export interface Reconciliation { key: string; platform_roas: number; mmm_roas: { mean: number; p05: number; p95: number }; ratio: number | null; verdict: string; reasons: string[]; decision_label: string; next_step: string }

// ---------------------------------------------------------------- results charts, promotions, calibration
export interface FitSeries {
  model_id: string; brand: string; weeks: string[]; actual: (number | null)[]; predicted: number[]; predicted_p05: number[]; predicted_p95: number[];
  base: number[]; media_share_pct: number; weekly_mape_pct: number | null; definition: string; holdout_weeks?: number; holdout_mape_pct?: number | null;
}
export interface BridgeStep { driver: string; type: string; change: number; p05: number; p95: number }
export interface Bridge {
  model_id: string; brand: string; period_a: string; period_b: string; start: number; end: number; change: number; change_p05: number; change_p95: number;
  steps: BridgeStep[]; reconciles: boolean; periods: string[]; note: string;
}
export interface FrontierPoint { scale: number; spend: number; profit: number; net: number; profit_gain_p05: number; profit_gain_p95: number; revenue: number }
export interface Frontier { model_id: string; points: FrontierPoint[]; best: FrontierPoint | null; current: FrontierPoint | null; method: string }
export interface WaterfallStep { key: string; spend_change: number; profit_change: number }

export interface PromoQ { mean: number; p05: number; p95: number }
export interface PromoRow { brand: string; promo_weeks: number; discount_cost: number; incremental_revenue: PromoQ; roi: PromoQ | null; profit_return: PromoQ | null;
  p_profitable: number | null; effective_margin: number | null; avg_depth_pct: number }
export interface PromoRoi { model_id: string; brands: PromoRow[]; total: { discount_cost: number; incremental_revenue: PromoQ; roi: PromoQ; profit_return: PromoQ; p_profitable: number; effective_margin: number } | null; method: string }
export interface CalibrationEffect { model_id: string; note: string; rows: { key: string; study: { estimate: number; low: number | null; high: number | null; level: number; source: string };
  before: { mean: number | null; p05: number | null; p95: number | null; model_id: string | null }; after: { mean: number; p05: number; p95: number; model_id: string }; true_roas: number | null }[] }
