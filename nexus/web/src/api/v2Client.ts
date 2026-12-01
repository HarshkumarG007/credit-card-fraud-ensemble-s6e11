import { fetchWithWakeRetry } from "./wakeRetry";
import type {
  ProvenanceEnvelope,
  V2AuditPredictionsResponse,
  V2CapabilityStatus,
  V2DataQualityResponse,
  V2DataQualityValidateResponse,
  V2DataStatus,
  V2HealthResponse,
  V2InferenceMode,
  V2ModelCardsResponse,
  V2ModelsResponse,
  V2ProvenanceResponse,
  V2ScoreResponse,
  V2TimedResult,
  V2VerificationResponse,
} from "../types/v2";

export interface V2CleanOverviewResponse {
  dataset: Record<string, unknown>;
  headline: Record<string, unknown>;
  progression: Record<string, unknown>[];
  discovery_counts: Record<string, number>;
  available_modes: V2CapabilityStatus[];
  provenance: ProvenanceEnvelope;
}

export interface V2ApiErrorDetail {
  code?: string;
  message?: string;
  detail?: string;
  prediction_id?: string;
}

const VALID_DATA_STATUSES = new Set<V2DataStatus>([
  "REAL",
  "DERIVED",
  "SIMULATED",
  "DEMO",
  "STALE",
  "UNAVAILABLE",
]);

export class V2ApiError extends Error {
  status: number;
  code: string;
  detail: V2ApiErrorDetail | null;
  dataStatusHeader: V2DataStatus | null;
  latencyMs: number;

  constructor(
    message: string,
    opts: {
      status: number;
      code?: string;
      detail?: V2ApiErrorDetail | null;
      dataStatusHeader?: V2DataStatus | null;
      latencyMs: number;
    },
  ) {
    super(message);
    this.name = "V2ApiError";
    this.status = opts.status;
    this.code = opts.code ?? `HTTP_${opts.status}`;
    this.detail = opts.detail ?? null;
    this.dataStatusHeader = opts.dataStatusHeader ?? null;
    this.latencyMs = opts.latencyMs;
  }
}

export function getV2ApiBaseUrl(): string {
  const configured = (import.meta.env.VITE_API_BASE_URL ?? "").trim().replace(/\/+$/, "");
  return configured ? `${configured}/api/v2` : "/api/v2";
}

function parseDataStatusHeader(raw: string | null): V2DataStatus | null {
  if (!raw) return null;
  const upper = raw.trim().toUpperCase() as V2DataStatus;
  return VALID_DATA_STATUSES.has(upper) ? upper : null;
}

function parseBoolHeader(raw: string | null): boolean | null {
  if (raw === null) return null;
  const lower = raw.trim().toLowerCase();
  if (lower === "true") return true;
  if (lower === "false") return false;
  return null;
}

async function requestV2<T>(path: string, init?: RequestInit): Promise<V2TimedResult<T>> {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const url = `${getV2ApiBaseUrl()}${normalizedPath}`;
  const started = typeof performance !== "undefined" ? performance.now() : Date.now();
  const res = await fetchWithWakeRetry(
    url,
    {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.headers ?? {}),
      },
    },
    { timeoutMs: 25_000, maxWakeAttempts: 3, baseDelayMs: 800 },
  );
  const finished = typeof performance !== "undefined" ? performance.now() : Date.now();
  const latencyMs = Math.max(0, Math.round((finished - started) * 100) / 100);
  const dataStatusHeader = parseDataStatusHeader(res.headers.get("x-data-status"));
  const isMockHeader = parseBoolHeader(res.headers.get("x-bundle-is-mock"));

  let payload: unknown = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }

  if (!res.ok) {
    const obj = payload && typeof payload === "object" ? (payload as Record<string, unknown>) : null;
    const rawDetail = obj?.detail;
    let parsedDetail: V2ApiErrorDetail | null = null;
    let msg = `API v2 request failed (${res.status})`;
    let code = `HTTP_${res.status}`;
    if (rawDetail && typeof rawDetail === "object") {
      parsedDetail = rawDetail as V2ApiErrorDetail;
      if (parsedDetail.code) code = String(parsedDetail.code);
      if (parsedDetail.message) msg = String(parsedDetail.message);
    } else if (typeof rawDetail === "string") {
      msg = rawDetail;
    } else if (obj?.error && typeof obj.error === "object") {
      const errObj = obj.error as Record<string, unknown>;
      if (typeof errObj.code === "string") code = errObj.code;
      if (typeof errObj.message === "string") msg = errObj.message;
    }
    throw new V2ApiError(msg, {
      status: res.status,
      code,
      detail: parsedDetail,
      dataStatusHeader,
      latencyMs,
    });
  }

  return {
    data: payload as T,
    latencyMs,
    dataStatusHeader,
    isMockHeader,
  };
}

export async function fetchV2Health(signal?: AbortSignal): Promise<V2TimedResult<V2HealthResponse>> {
  return requestV2<V2HealthResponse>("/health", signal ? { signal } : undefined);
}

export async function fetchV2Overview(signal?: AbortSignal): Promise<V2TimedResult<V2CleanOverviewResponse>> {
  return requestV2<V2CleanOverviewResponse>("/overview", signal ? { signal } : undefined);
}

export async function fetchV2Provenance(signal?: AbortSignal): Promise<V2TimedResult<V2ProvenanceResponse>> {
  return requestV2<V2ProvenanceResponse>("/provenance", signal ? { signal } : undefined);
}

export async function fetchV2Models(
  family?: string,
  limit = 25,
  offset = 0,
  signal?: AbortSignal,
): Promise<V2TimedResult<V2ModelsResponse>> {
  const q = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  if (family && family.trim()) q.set("family", family.trim());
  return requestV2<V2ModelsResponse>(`/models?${q.toString()}`, signal ? { signal } : undefined);
}

export async function fetchV2ModelCards(signal?: AbortSignal): Promise<V2TimedResult<V2ModelCardsResponse>> {
  return requestV2<V2ModelCardsResponse>("/governance/model-cards", signal ? { signal } : undefined);
}

export async function fetchV2Verification(signal?: AbortSignal): Promise<V2TimedResult<V2VerificationResponse>> {
  return requestV2<V2VerificationResponse>("/governance/verification", signal ? { signal } : undefined);
}

export async function fetchV2DataQuality(signal?: AbortSignal): Promise<V2TimedResult<V2DataQualityResponse>> {
  return requestV2<V2DataQualityResponse>("/governance/data-quality", signal ? { signal } : undefined);
}

export async function validateV2Batch(
  records: Record<string, unknown>[],
  signal?: AbortSignal,
): Promise<V2TimedResult<V2DataQualityValidateResponse>> {
  return requestV2<V2DataQualityValidateResponse>("/data-quality/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ records }),
    ...(signal ? { signal } : {}),
  });
}

export async function postV2Score(
  payload: {
    mode: V2InferenceMode;
    features: Record<string, number>;
  },
  signal?: AbortSignal,
): Promise<V2TimedResult<V2ScoreResponse>> {
  return requestV2<V2ScoreResponse>("/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...(signal ? { signal } : {}),
  });
}

export async function fetchV2AuditPredictions(
  limit = 50,
  offset = 0,
  signal?: AbortSignal,
): Promise<V2TimedResult<V2AuditPredictionsResponse>> {
  const q = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  return requestV2<V2AuditPredictionsResponse>(
    `/audit/predictions?${q.toString()}`,
    signal ? { signal } : undefined,
  );
}
