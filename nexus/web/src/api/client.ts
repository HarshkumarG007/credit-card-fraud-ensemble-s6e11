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

async function parseApiError(res: Response, fallback: string): Promise<string> {
  try {
    const body = (await res.json()) as { error?: { message?: string; code?: string } };
    if (body?.error?.message) return `${fallback} (HTTP ${res.status}: ${body.error.message})`;
  } catch {
    // Non-JSON proxy or network error body
  }
  return `${fallback}: HTTP ${res.status}`;
}

function withTimeout(signal?: AbortSignal, timeoutMs = 10_000): { signal: AbortSignal; cleanup: () => void } {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  const onAbort = () => ctrl.abort();
  if (signal) {
    if (signal.aborted) ctrl.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  return {
    signal: ctrl.signal,
    cleanup: () => {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onAbort);
    },
  };
}

export async function fetchApiHealth(base = "/api/v1", signal?: AbortSignal): Promise<ApiHealthPayload> {
  const t = withTimeout(signal);
  try {
    const res = await fetch(`${base}/health`, { signal: t.signal });
    if (!res.ok) throw new Error(await parseApiError(res, "Health check failed"));
    return (await res.json()) as ApiHealthPayload;
  } finally {
    t.cleanup();
  }
}

export async function postApiSimulate(
  features: Record<string, number>,
  base = "/api/v1",
  signal?: AbortSignal
): Promise<ApiSimulatePayload> {
  const t = withTimeout(signal);
  try {
    const res = await fetch(`${base}/simulate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
      signal: t.signal,
    });
    if (!res.ok) throw new Error(await parseApiError(res, "Simulation failed"));
    return (await res.json()) as ApiSimulatePayload;
  } finally {
    t.cleanup();
  }
}

export async function postApiExportMarkdown(
  discoveryIds: string[],
  base = "/api/v1",
  signal?: AbortSignal
): Promise<string> {
  const t = withTimeout(signal);
  try {
    const res = await fetch(`${base}/report/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ discovery_ids: discoveryIds }),
      signal: t.signal,
    });
    if (!res.ok) throw new Error(await parseApiError(res, "Export failed"));
    return await res.text();
  } finally {
    t.cleanup();
  }
}
