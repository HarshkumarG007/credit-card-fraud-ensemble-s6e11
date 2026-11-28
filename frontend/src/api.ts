import type {
  ArchetypesResponse,
  DiscoveriesResponse,
  EdaResponse,
  ForensicsXaiResponse,
  HealthResponse,
  OverviewResponse,
  ThresholdSimulationResponse,
  ThresholdsResponse,
  TransactionScoreResponse,
  TransactionSimulationInput,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`API ${res.status}: ${detail || res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  overview: () => requestJson<OverviewResponse>("/api/overview"),
  eda: () => requestJson<EdaResponse>("/api/eda"),
  archetypes: () => requestJson<ArchetypesResponse>("/api/archetypes"),
  forensicsXai: () => requestJson<ForensicsXaiResponse>("/api/forensics-xai"),
  discoveries: (track?: string, status?: string) => {
    const q = new URLSearchParams();
    if (track) q.set("track", track);
    if (status) q.set("status", status);
    const qs = q.toString();
    return requestJson<DiscoveriesResponse>(`/api/discoveries${qs ? `?${qs}` : ""}`);
  },
  thresholds: () => requestJson<ThresholdsResponse>("/api/thresholds"),
  simulateThreshold: (payload: {
    alert_rate_pct: number;
    avg_investigation_cost_usd: number;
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
};
