import type {
  ArchetypesResponse,
  BatchSweepResponse,
  CodebookInspectorResponse,
  CounterfactualRecourseRequest,
  CounterfactualRecourseResponse,
  CounterfactualValidationResponse,
  DiscoveriesResponse,
  EdaResponse,
  ExperimentCompareResponse,
  ExperimentsAutopsyResponse,
  FamilyRescueMatrixResponse,
  ForensicsXaiResponse,
  HealthResponse,
  OlapCubeResponse,
  OverviewResponse,
  RobustnessAleResponse,
  SpatialResponse,
  ThresholdSimulationResponse,
  ThresholdsResponse,
  TransactionScoreResponse,
  TransactionSimulationInput,
} from "./types";

import { fetchWithWakeRetry } from "./api/wakeRetry";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetchWithWakeRetry(apiUrl(url), init, {
    timeoutMs: 25_000,
    maxWakeAttempts: 3,
    baseDelayMs: 800,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`API ${res.status}: ${detail || res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  overview: () => requestJson<OverviewResponse>("/api/overview"),
  spatial: () => requestJson<SpatialResponse>("/api/spatial"),
  eda: () => requestJson<EdaResponse>("/api/eda"),
  archetypes: () => requestJson<ArchetypesResponse>("/api/archetypes"),
  forensicsXai: () => requestJson<ForensicsXaiResponse>("/api/forensics-xai"),
  discoveries: (track?: string, epistemic?: string) => {
    const q = new URLSearchParams();
    if (track) q.set("track", track);
    if (epistemic) q.set("epistemic", epistemic);
    const qs = q.toString();
    return requestJson<DiscoveriesResponse>(`/api/discoveries${qs ? `?${qs}` : ""}`);
  },
  researchCube: (params: {
    merchant_category?: string;
    auth_method?: string;
    active_flags_bucket?: string;
    is_velocity_zero?: boolean | null;
  }) => {
    const q = new URLSearchParams();
    if (params.merchant_category) q.set("merchant_category", params.merchant_category);
    if (params.auth_method) q.set("auth_method", params.auth_method);
    if (params.active_flags_bucket) q.set("active_flags_bucket", params.active_flags_bucket);
    if (params.is_velocity_zero !== undefined && params.is_velocity_zero !== null) {
      q.set("is_velocity_zero", String(params.is_velocity_zero));
    }
    const qs = q.toString();
    return requestJson<OlapCubeResponse>(`/api/research/cube${qs ? `?${qs}` : ""}`);
  },
  exportReportUrl: (format: "markdown" | "json" | "csv", ids?: string[]) => {
    const q = new URLSearchParams({ format });
    if (ids && ids.length > 0) q.set("ids", ids.join(","));
    return apiUrl(`/api/export/report?${q.toString()}`);
  },
  thresholds: () => requestJson<ThresholdsResponse>("/api/thresholds"),
  simulateThreshold: (payload: {
    alert_rate_pct: number;
    manual_review_cost_usd: number;
    recovery_rate: number;
  }) =>
    requestJson<ThresholdSimulationResponse>("/api/simulate-threshold", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  scoreTransaction: (payload: TransactionSimulationInput) =>
    requestJson<TransactionScoreResponse>("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  scoreSweep: (items: TransactionSimulationInput[], labels?: string[]) =>
    requestJson<BatchSweepResponse>("/api/score/sweep", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(labels ? { items, labels } : { items }),
    }),
  experiments: (params?: {
    eval_scope?: string;
    decision?: string;
    track_stage?: string;
    search?: string;
  }) => {
    const q = new URLSearchParams();
    if (params?.eval_scope) q.set("eval_scope", params.eval_scope);
    if (params?.decision) q.set("decision", params.decision);
    if (params?.track_stage) q.set("track_stage", params.track_stage);
    if (params?.search) q.set("search", params.search);
    const qs = q.toString();
    return requestJson<ExperimentsAutopsyResponse>(`/api/experiments${qs ? `?${qs}` : ""}`);
  },
  counterfactual: (payload: CounterfactualRecourseRequest) =>
    requestJson<CounterfactualRecourseResponse>("/api/counterfactual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  counterfactualValidation: () =>
    requestJson<CounterfactualValidationResponse>("/api/counterfactual/validation"),
  compareExperiments: (ids: string[]) =>
    requestJson<ExperimentCompareResponse>(`/api/experiments/compare?ids=${encodeURIComponent(ids.join(","))}`),
  robustnessAle: () => requestJson<RobustnessAleResponse>("/api/research/robustness-ale"),
  codebookInspector: (feature?: string) => {
    const q = new URLSearchParams();
    if (feature) q.set("feature", feature);
    const qs = q.toString();
    return requestJson<CodebookInspectorResponse>(`/api/research/codebook${qs ? `?${qs}` : ""}`);
  },
  familyRescueMatrix: (regime?: "top_1_44_pct" | "top_1_00_pct") => {
    const q = new URLSearchParams();
    if (regime) q.set("regime", regime);
    const qs = q.toString();
    return requestJson<FamilyRescueMatrixResponse>(`/api/research/family-rescue${qs ? `?${qs}` : ""}`);
  },
};

export { V2ApiError, v2Api } from "./api/v2Client";
