import type {
  ArchetypeRow,
  BundleManifest,
  CalibrationPointRow,
  CodebookRow,
  DataStatus,
  DiscoveryRecord,
  FeatureInteractionEdge,
  FeatureRow,
  HardSegmentRow,
  ModelGraphEdge,
  ModelRow,
  NexusBundleData,
  OperatingTierRow,
  OverviewData,
  PartialNexusBundle,
  RejectedExperimentRow,
  SectionErrorMap,
  SectionStatusMap,
  ShapSummaryRow,
  ShiftRow,
  SimulatorBinRow,
  TerrainCellRow,
  UncertaintyRow,
  ValidityAuditRow,
} from "../types/bundle";

import { fetchWithWakeRetry } from "./wakeRetry";

export interface ApiHealthPayload {
  status: "ok";
  bundle_version: string;
  bundle_hash: string;
  gate_version: string;
  uptime_s: number;
  is_mock: boolean | null;
  data_status: DataStatus;
}

export interface ApiSimulatePayload {
  label: "SIMULATION";
  model: string;
  surrogate_oof_auc: number;
  score: number;
  percentile: number;
  contributions: { feature: string; bin: string; logit: number }[];
  notes: string[];
  data_status: DataStatus;
}

export interface DataModeResolution {
  mode: "api" | "demo";
  demoAllowed: boolean;
  demoRejected: boolean;
}

export interface ApiBundleSnapshotResult {
  bundle: PartialNexusBundle;
  errors: SectionErrorMap;
  statuses: SectionStatusMap;
  failedCount: number;
}

export function getApiBaseUrl(): string {
  const configured = (import.meta.env.VITE_API_BASE_URL ?? "").trim().replace(/\/+$/, "");
  return configured ? `${configured}/api/v1` : "/api/v1";
}

export function isDemoBuildAllowed(): boolean {
  return import.meta.env.VITE_ALLOW_DEMO_MODE === "true";
}

export function resolveDataMode(): DataModeResolution {
  const demoAllowed = isDemoBuildAllowed();
  if (typeof window === "undefined") {
    return { mode: "api", demoAllowed, demoRejected: false };
  }
  const requested = new URLSearchParams(window.location.search).get("mode");
  if (requested === "demo" || requested === "mock") {
    if (demoAllowed) {
      return { mode: "demo", demoAllowed: true, demoRejected: false };
    }
    return { mode: "api", demoAllowed: false, demoRejected: true };
  }
  return { mode: "api", demoAllowed, demoRejected: false };
}

export function isApiModeEnabled(): boolean {
  return resolveDataMode().mode === "api";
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

function withTimeout(signal?: AbortSignal, timeoutMs = 25_000): { signal: AbortSignal; cleanup: () => void } {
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

interface HttpResult<T> {
  data: T;
  isMockHeader: boolean | null;
  dataStatusHeader: DataStatus | null;
}

const VALID_STATUSES = new Set<DataStatus>(["REAL", "DERIVED", "SIMULATED", "DEMO", "UNAVAILABLE", "STALE"]);

function readProvenanceHeaders(res: Response): { isMockHeader: boolean | null; dataStatusHeader: DataStatus | null } {
  const mockRaw = res.headers.get("x-bundle-is-mock");
  const isMockHeader = mockRaw === "true" ? true : mockRaw === "false" ? false : null;
  const statusRaw = res.headers.get("x-data-status") as DataStatus | null;
  const dataStatusHeader = statusRaw && VALID_STATUSES.has(statusRaw) ? statusRaw : null;
  return { isMockHeader, dataStatusHeader };
}

async function fetchJsonWithMeta<T>(url: string, label: string, signal?: AbortSignal): Promise<HttpResult<T>> {
  const res = await fetchWithWakeRetry(
    url,
    signal ? { signal } : undefined,
    { timeoutMs: 25_000, maxWakeAttempts: 3, baseDelayMs: 800 },
  );
  if (!res.ok) throw new Error(await parseApiError(res, label));
  const data = (await res.json()) as T;
  return { data, ...readProvenanceHeaders(res) };
}

export async function fetchApiHealth(base = getApiBaseUrl(), signal?: AbortSignal): Promise<ApiHealthPayload> {
  const { data, isMockHeader, dataStatusHeader } = await fetchJsonWithMeta<
    Omit<ApiHealthPayload, "is_mock" | "data_status">
  >(`${base}/health`, "Health check failed", signal);
  const resolvedMock = isMockHeader ?? false;
  return {
    ...data,
    is_mock: isMockHeader,
    data_status: dataStatusHeader ?? (resolvedMock ? "DEMO" : "DERIVED"),
  };
}

export async function postApiSimulate(
  features: Record<string, number>,
  base = getApiBaseUrl(),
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
    const body = (await res.json()) as Omit<ApiSimulatePayload, "data_status">;
    const { isMockHeader, dataStatusHeader } = readProvenanceHeaders(res);
    return {
      ...body,
      data_status: dataStatusHeader ?? (isMockHeader ? "DEMO" : "SIMULATED"),
    };
  } finally {
    t.cleanup();
  }
}

export async function postApiExportMarkdown(
  discoveryIds: string[],
  base = getApiBaseUrl(),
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

interface ApiFeatureDetail {
  name: string;
  bins: { bin_index: number; bin_low: number; bin_high: number; logit: number; n: number }[];
  codebook: { unique_count: number; collision_rate: number; orig_overlap: number; n: number } | null;
  shift?: ShiftRow[];
  shap_summary?: ShapSummaryRow[];
}

function emptyPartialBundle(manifest: BundleManifest | null): PartialNexusBundle {
  return {
    manifest,
    overview: null,
    uncertainty: null,
    discoveries: null,
    features: null,
    interactions: null,
    codebooks: null,
    models: null,
    modelGraph: null,
    corrMatrix: null,
    ensemble: null,
    archetypes: null,
    terrain: null,
    hardSegments: null,
    calibration: null,
    scoreHist: null,
    operating: null,
    validity: null,
    rejected: null,
    shift: null,
    shapSummary: null,
    simulator: null,
  };
}

function buildManifest(health: ApiHealthPayload | null | undefined, isMock: boolean): BundleManifest | null {
  if (!health) return null;
  return {
    bundle_version: health.bundle_version,
    is_mock: isMock,
    generated_at: "",
    git_commit: "",
    input_hashes: { train_csv: "", test_csv: "", external_csv: "" },
    tables: [],
    discoveries: [],
    gate: { passed: true, version: health.gate_version, checks: [] },
  };
}

export async function fetchCoreBundleSnapshot(
  base = getApiBaseUrl(),
  signal?: AbortSignal,
  health?: ApiHealthPayload | null
): Promise<ApiBundleSnapshotResult> {
  // Phase 2E/3B cold-start reduction: fetch /api/v2/overview + core v1 analytical slices at boot (= 5 calls total).
  const v2Base = base.replace(/\/api\/v1$/, "/api/v2");
  const settled = await Promise.allSettled([
    fetchJsonWithMeta<OverviewData>(`${v2Base}/overview`, "Overview fetch failed", signal),
    fetchJsonWithMeta<{ candidates: UncertaintyRow[] }>(`${base}/uncertainty`, "Uncertainty fetch failed", signal),
    fetchJsonWithMeta<{ items: DiscoveryRecord[] }>(`${base}/discoveries?limit=100`, "Discoveries fetch failed", signal),
    fetchJsonWithMeta<NexusBundleData["ensemble"]>(`${base}/ensemble`, "Ensemble fetch failed", signal),
  ]);

  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");

  const failedCount = settled.filter((r) => r.status === "rejected").length;
  const pick = <T,>(idx: number): HttpResult<T> | null =>
    settled[idx].status === "fulfilled" ? (settled[idx] as PromiseFulfilledResult<HttpResult<T>>).value : null;
  const errOf = (idx: number): string | undefined => {
    const r = settled[idx];
    if (r.status === "fulfilled") return undefined;
    return r.reason instanceof Error ? r.reason.message : "Endpoint request failed";
  };

  const ov = pick<OverviewData>(0);
  const unc = pick<{ candidates: UncertaintyRow[] }>(1);
  const disc = pick<{ items: DiscoveryRecord[] }>(2);
  const ens = pick<NexusBundleData["ensemble"]>(3);

  const headerIsMock = [ov, unc, disc, ens].find((x) => x?.isMockHeader !== null)?.isMockHeader ?? null;
  const resolvedIsMock = health?.is_mock ?? headerIsMock ?? false;
  const okStatus: DataStatus = resolvedIsMock ? "DEMO" : "DERIVED";
  const manifest = buildManifest(health, resolvedIsMock);

  const errors: SectionErrorMap = {};
  const statuses: SectionStatusMap = {};
  const recordStatus = (key: keyof SectionErrorMap, ok: boolean, errMsg?: string) => {
    if (ok) {
      statuses[key] = okStatus;
    } else {
      statuses[key] = "UNAVAILABLE";
      errors[key] = errMsg ?? "Verified API data unavailable.";
    }
  };

  recordStatus("manifest", manifest !== null, "Bundle health metadata unavailable.");
  recordStatus("overview", ov !== null, errOf(0));
  recordStatus("uncertainty", unc !== null, errOf(1));
  recordStatus("discoveries", disc !== null, errOf(2));
  recordStatus("ensemble", ens !== null, errOf(3));

  const bundle = emptyPartialBundle(manifest);
  bundle.overview = ov ? ov.data : null;
  bundle.uncertainty = unc ? { rows: unc.data.candidates } : null;
  bundle.discoveries = disc
    ? disc.data.items.map((rec) => ({
        ...rec,
        discovery_id: rec.id ?? rec.discovery_id,
      }))
    : null;
  bundle.ensemble = ens ? ens.data : null;

  return { failedCount, errors, statuses, bundle };
}

export function routeNeedsHydration(
  route: string,
  bundle: PartialNexusBundle | null,
  errors: SectionErrorMap = {}
): boolean {
  if (!bundle) return false;
  const need = (k: keyof PartialNexusBundle) => !bundle[k] && !errors[k];
  switch (route) {
    case "/lab/models":
      return need("models") || need("modelGraph") || need("corrMatrix");
    case "/lab/features":
      return need("features") || need("interactions") || need("codebooks") || need("shapSummary");
    case "/lab/archetypes":
      return need("archetypes") || need("terrain");
    case "/lab/errors":
      return need("hardSegments");
    case "/lab/calibration":
      return need("calibration");
    case "/lab/operating":
      return need("operating") || need("scoreHist");
    case "/lab/validity":
      return need("validity") || need("rejected") || need("shift");
    case "/sim":
      return need("simulator");
    default:
      return false;
  }
}

export interface RouteBundlePatch {
  bundlePatch: Partial<PartialNexusBundle>;
  errorsPatch: SectionErrorMap;
  statusesPatch: SectionStatusMap;
  failedCount: number;
}

export async function fetchRouteBundlePatch(
  route: string,
  base = getApiBaseUrl(),
  signal?: AbortSignal,
  health?: ApiHealthPayload | null
): Promise<RouteBundlePatch> {
  const isMock = Boolean(health?.is_mock);
  const okStatus: DataStatus = isMock ? "DEMO" : "DERIVED";
  const bundlePatch: Partial<PartialNexusBundle> = {};
  const errorsPatch: SectionErrorMap = {};
  const statusesPatch: SectionStatusMap = {};
  let failedCount = 0;

  const mark = <K extends keyof PartialNexusBundle>(
    key: K,
    settled: PromiseSettledResult<unknown>,
    extract: (val: any) => PartialNexusBundle[K]
  ) => {
    if (settled.status === "fulfilled") {
      bundlePatch[key] = extract(settled.value);
      statusesPatch[key] = okStatus;
    } else {
      failedCount += 1;
      bundlePatch[key] = null as PartialNexusBundle[K];
      statusesPatch[key] = "UNAVAILABLE";
      errorsPatch[key] = settled.reason instanceof Error ? settled.reason.message : "Endpoint request failed";
    }
  };

  if (route === "/lab/models") {
    const [m, g, c] = await Promise.allSettled([
      fetchJsonWithMeta<{ models: ModelRow[] }>(`${base}/models`, "Models fetch failed", signal),
      fetchJsonWithMeta<{ nodes: ModelRow[]; edges: ModelGraphEdge[] }>(`${base}/models/graph`, "Model graph failed", signal),
      fetchJsonWithMeta<{ model_names: string[]; matrix: number[][] }>(`${base}/models/correlations`, "Correlations failed", signal),
    ]);
    mark("models", m, (r) => ({ rows: r.data.models }));
    mark("modelGraph", g, (r) => r.data);
    mark("corrMatrix", c, (r) => r.data);
  } else if (route === "/lab/features" || route === "/sim" || route === "/lab/validity") {
    const reqs: Promise<HttpResult<unknown>>[] = [
      fetchJsonWithMeta<{ features: FeatureRow[] }>(`${base}/features`, "Features fetch failed", signal),
    ];
    if (route === "/lab/features") {
      reqs.push(fetchJsonWithMeta<{ edges: FeatureInteractionEdge[] }>(`${base}/features/graph`, "Feature graph failed", signal));
    } else if (route === "/lab/validity") {
      reqs.push(
        fetchJsonWithMeta<{ leakage_audits: ValidityAuditRow[]; rejected: RejectedExperimentRow[] }>(
          `${base}/validity`,
          "Validity fetch failed",
          signal
        )
      );
    }
    const settled = await Promise.allSettled(reqs);
    const featRes = settled[0];
    if (route === "/lab/features") {
      mark("features", featRes, (r) => ({ rows: r.data.features }));
      mark("interactions", settled[1], (r) => ({ rows: r.data.edges }));
    } else if (route === "/lab/validity") {
      mark("validity", settled[1], (r) => ({ rows: r.data.leakage_audits }));
      mark("rejected", settled[1], (r) => ({ rows: r.data.rejected }));
    }

    const featureList =
      featRes.status === "fulfilled"
        ? ((featRes.value as HttpResult<{ features: FeatureRow[] }>).data.features ?? [])
        : [];
    const numericNames = featureList
      .filter((f) => f.type === "numeric" || f.type_ === "numeric")
      .map((f) => f.name);
    const detailNames =
      route === "/lab/validity"
        ? featureList.slice(0, 1).map((f) => f.name)
        : (numericNames.length >= 6 ? numericNames : featureList.map((f) => f.name)).slice(0, route === "/sim" ? 6 : 10);

    if (detailNames.length > 0) {
      const details = await Promise.allSettled(
        detailNames.map((fn) =>
          fetchJsonWithMeta<ApiFeatureDetail>(`${base}/features/${encodeURIComponent(fn)}`, `Feature ${fn}`, signal)
        )
      );
      const simRows: SimulatorBinRow[] = [];
      const cbRows: CodebookRow[] = [];
      const shapRows: ShapSummaryRow[] = [];
      let shiftRows: ShiftRow[] | null = null;
      for (let i = 0; i < details.length; i += 1) {
        const res = details[i];
        if (res.status === "fulfilled") {
          const detail = res.value.data;
          if (i < 6) {
            for (const b of detail.bins) simRows.push({ ...b, feature: detail.name });
          }
          if (detail.codebook) cbRows.push({ feature: detail.name, ...detail.codebook });
          if (detail.shap_summary?.length) shapRows.push(...detail.shap_summary);
          if (!shiftRows && detail.shift?.length) shiftRows = detail.shift;
        } else {
          failedCount += 1;
        }
      }
      shapRows.sort((a, b) => a.rank - b.rank);
      if (route === "/lab/features") {
        bundlePatch.codebooks = cbRows.length > 0 ? { rows: cbRows } : null;
        statusesPatch.codebooks = cbRows.length > 0 ? okStatus : "UNAVAILABLE";
        bundlePatch.shapSummary = shapRows.length > 0 ? { rows: shapRows } : null;
        statusesPatch.shapSummary = shapRows.length > 0 ? okStatus : "UNAVAILABLE";
      }
      if (route === "/lab/validity") {
        bundlePatch.shift = shiftRows && shiftRows.length > 0 ? { rows: shiftRows } : null;
        statusesPatch.shift = bundlePatch.shift ? okStatus : "UNAVAILABLE";
      }
      if (route === "/sim") {
        bundlePatch.simulator =
          simRows.length > 0
            ? {
                model: "transparent additive surrogate (not the 45-model stack)",
                surrogate_oof_auc: Number.NaN,
                intercept: 0,
                rows: simRows,
              }
            : null;
        statusesPatch.simulator = bundlePatch.simulator ? okStatus : "UNAVAILABLE";
        if (!bundlePatch.simulator) {
          errorsPatch.simulator = "Simulator feature bin ranges unavailable from API.";
        }
      }
    } else if (route === "/sim") {
      failedCount += 1;
      bundlePatch.simulator = null;
      statusesPatch.simulator = "UNAVAILABLE";
      errorsPatch.simulator = "Features catalog unavailable for simulator.";
    }
  } else if (route === "/lab/archetypes") {
    const [a, t] = await Promise.allSettled([
      fetchJsonWithMeta<{ clusters: ArchetypeRow[] }>(`${base}/archetypes`, "Archetypes failed", signal),
      fetchJsonWithMeta<{ grid: TerrainCellRow[] }>(`${base}/archetypes/terrain`, "Terrain failed", signal),
    ]);
    mark("archetypes", a, (r) => ({ rows: r.data.clusters }));
    mark("terrain", t, (r) => ({ rows: r.data.grid }));
  } else if (route === "/lab/errors") {
    const [h] = await Promise.allSettled([
      fetchJsonWithMeta<{ segments: HardSegmentRow[] }>(`${base}/errors/segments`, "Hard segments failed", signal),
    ]);
    mark("hardSegments", h, (r) => ({ rows: r.data.segments }));
  } else if (route === "/lab/calibration") {
    const [c] = await Promise.allSettled([
      fetchJsonWithMeta<{ curves: CalibrationPointRow[] }>(`${base}/calibration`, "Calibration failed", signal),
    ]);
    mark("calibration", c, (r) => ({ rows: r.data.curves }));
  } else if (route === "/lab/operating") {
    const [hist, tiers] = await Promise.allSettled([
      fetchJsonWithMeta<{
        fraud: { bin_low: number; bin_high: number; count: number }[];
        non_fraud: { bin_low: number; bin_high: number; count: number }[];
      }>(`${base}/operating/histograms`, "Histograms failed", signal),
      fetchJsonWithMeta<{ tiers: OperatingTierRow[] }>(`${base}/operating/tiers`, "Tiers failed", signal),
    ]);
    mark("scoreHist", hist, (r) => ({
      rows: [
        ...r.data.fraud.map((x: { bin_low: number; bin_high: number; count: number }) => ({ ...x, class: "fraud" })),
        ...r.data.non_fraud.map((x: { bin_low: number; bin_high: number; count: number }) => ({ ...x, class: "non_fraud" })),
      ],
    }));
    mark("operating", tiers, (r) => ({ rows: r.data.tiers }));
  }

  return { bundlePatch, errorsPatch, statusesPatch, failedCount };
}

export async function fetchApiBundleSnapshot(
  base = getApiBaseUrl(),
  signal?: AbortSignal,
  health?: ApiHealthPayload | null
): Promise<ApiBundleSnapshotResult> {
  return fetchCoreBundleSnapshot(base, signal, health);
}
