export interface ApiHealthPayload {
  status: "ok";
  bundle_version: string;
  bundle_hash: string;
  gate_version: string;
  uptime_s: number;
}

export interface ApiSimulatePayload {
  label: "SIMULATION";
  model: string;
  surrogate_oof_auc: number;
  score: number;
  percentile: number;
  contributions: { feature: string; bin: string; logit: number }[];
  notes: string[];
}

export function isApiModeEnabled(): boolean {
  if (typeof window === "undefined") return false;
  const params = new URLSearchParams(window.location.search);
  return params.get("mode") === "api";
}

export async function fetchApiHealth(base = "/api/v1"): Promise<ApiHealthPayload> {
  const res = await fetch(`${base}/health`);
  if (!res.ok) throw new Error(`Health check failed: HTTP ${res.status}`);
  return (await res.json()) as ApiHealthPayload;
}

export async function postApiSimulate(
  features: Record<string, number>,
  base = "/api/v1"
): Promise<ApiSimulatePayload> {
  const res = await fetch(`${base}/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features }),
  });
  if (!res.ok) throw new Error(`Simulation failed: HTTP ${res.status}`);
  return (await res.json()) as ApiSimulatePayload;
}

export async function postApiExportMarkdown(
  discoveryIds: string[],
  base = "/api/v1"
): Promise<string> {
  const res = await fetch(`${base}/report/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ discovery_ids: discoveryIds }),
  });
  if (!res.ok) throw new Error(`Export failed: HTTP ${res.status}`);
  return await res.text();
}
