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
  const t = withTimeout(signal);
  try {
    const res = await fetch(url, { signal: t.signal });
    if (!res.ok) throw new Error(await parseApiError(res, label));
    const data = (await res.json()) as T;
    return { data, ...readProvenanceHeaders(res) };
  } finally {
    t.cleanup();
  }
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

export async function fetchApiBundleSnapshot(
  base = getApiBaseUrl(),
  signal?: AbortSignal,
  health?: ApiHealthPayload | null
): Promise<ApiBundleSnapshotResult> {
  const settled = await Promise.allSettled([
    fetchJsonWithMeta<OverviewData>(`${base}/overview`, "Overview fetch failed", signal),
    fetchJsonWithMeta<{ candidates: UncertaintyRow[] }>(`${base}/uncertainty`, "Uncertainty fetch failed", signal),
    fetchJsonWithMeta<{ items: DiscoveryRecord[] }>(`${base}/discoveries?limit=100`, "Discoveries fetch failed", signal),
    fetchJsonWithMeta<{ features: FeatureRow[] }>(`${base}/features`, "Features fetch failed", signal),
    fetchJsonWithMeta<{ edges: FeatureInteractionEdge[] }>(`${base}/features/graph`, "Feature graph fetch failed", signal),
    fetchJsonWithMeta<{ models: ModelRow[] }>(`${base}/models`, "Models fetch failed", signal),
    fetchJsonWithMeta<{ nodes: ModelRow[]; edges: ModelGraphEdge[] }>(`${base}/models/graph`, "Model graph fetch failed", signal),
    fetchJsonWithMeta<{ model_names: string[]; matrix: number[][] }>(`${base}/models/correlations`, "Correlations fetch failed", signal),
    fetchJsonWithMeta<NexusBundleData["ensemble"]>(`${base}/ensemble`, "Ensemble fetch failed", signal),
    fetchJsonWithMeta<{ clusters: ArchetypeRow[] }>(`${base}/archetypes`, "Archetypes fetch failed", signal),
    fetchJsonWithMeta<{ grid: TerrainCellRow[] }>(`${base}/archetypes/terrain`, "Terrain fetch failed", signal),
    fetchJsonWithMeta<{ segments: HardSegmentRow[] }>(`${base}/errors/segments`, "Hard segments fetch failed", signal),
    fetchJsonWithMeta<{ curves: CalibrationPointRow[] }>(`${base}/calibration`, "Calibration fetch failed", signal),
    fetchJsonWithMeta<{
      fraud: { bin_low: number; bin_high: number; count: number }[];
      non_fraud: { bin_low: number; bin_high: number; count: number }[];
    }>(`${base}/operating/histograms`, "Histograms fetch failed", signal),
    fetchJsonWithMeta<{ tiers: OperatingTierRow[] }>(`${base}/operating/tiers`, "Tiers fetch failed", signal),
    fetchJsonWithMeta<{
      leakage_audits: ValidityAuditRow[];
      rejected: RejectedExperimentRow[];
    }>(`${base}/validity`, "Validity fetch failed", signal),
  ]);

  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");

  let failedCount = settled.filter((r) => r.status === "rejected").length;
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
  const feats = pick<{ features: FeatureRow[] }>(3);
  const fgraph = pick<{ edges: FeatureInteractionEdge[] }>(4);
  const mods = pick<{ models: ModelRow[] }>(5);
  const mgraph = pick<{ nodes: ModelRow[]; edges: ModelGraphEdge[] }>(6);
  const corr = pick<{ model_names: string[]; matrix: number[][] }>(7);
  const ens = pick<NexusBundleData["ensemble"]>(8);
  const arch = pick<{ clusters: ArchetypeRow[] }>(9);
  const terr = pick<{ grid: TerrainCellRow[] }>(10);
  const hseg = pick<{ segments: HardSegmentRow[] }>(11);
  const cal = pick<{ curves: CalibrationPointRow[] }>(12);
  const hist = pick<{
    fraud: { bin_low: number; bin_high: number; count: number }[];
    non_fraud: { bin_low: number; bin_high: number; count: number }[];
  }>(13);
  const tiers = pick<{ tiers: OperatingTierRow[] }>(14);
  const val = pick<{
    leakage_audits: ValidityAuditRow[];
    rejected: RejectedExperimentRow[];
  }>(15);

  const headerIsMock =
    [ov, unc, disc, feats, mods, ens, arch, cal].find((x) => x?.isMockHeader !== null)?.isMockHeader ?? null;
  const resolvedIsMock = health?.is_mock ?? headerIsMock ?? false;
  const okStatus: DataStatus = resolvedIsMock ? "DEMO" : "DERIVED";

  const featureList = feats?.data.features ?? [];
  const numericNames = featureList
    .filter((f) => f.type === "numeric" || f.type_ === "numeric")
    .map((f) => f.name);
  const topDetailNames = (numericNames.length >= 6 ? numericNames : featureList.map((f) => f.name)).slice(0, 10);

  let featSettled: PromiseSettledResult<HttpResult<ApiFeatureDetail>>[] = [];
  if (topDetailNames.length > 0) {
    featSettled = await Promise.allSettled(
      topDetailNames.map((fn) =>
        fetchJsonWithMeta<ApiFeatureDetail>(`${base}/features/${encodeURIComponent(fn)}`, `Feature ${fn}`, signal)
      )
    );
    failedCount += featSettled.filter((r) => r.status === "rejected").length;
  }

  const simRows: SimulatorBinRow[] = [];
  const cbRows: CodebookRow[] = [];
  const shapRows: ShapSummaryRow[] = [];
  let shiftRows: ShiftRow[] | null = null;
  for (let i = 0; i < topDetailNames.length; i += 1) {
    const res = featSettled[i];
    if (res.status === "fulfilled") {
      const detail = res.value.data;
      if (i < 6) {
        for (const b of detail.bins) {
          simRows.push({ ...b, feature: detail.name });
        }
      }
      if (detail.codebook) {
        cbRows.push({ feature: detail.name, ...detail.codebook });
      }
      if (detail.shap_summary && detail.shap_summary.length > 0) {
        shapRows.push(...detail.shap_summary);
      }
      if (!shiftRows && detail.shift && detail.shift.length > 0) {
        shiftRows = detail.shift;
      }
    }
  }
  shapRows.sort((a, b) => a.rank - b.rank);

  const manifest: BundleManifest | null = health
    ? {
        bundle_version: health.bundle_version,
        is_mock: resolvedIsMock,
        generated_at: "",
        git_commit: "",
        input_hashes: { train_csv: "", test_csv: "", external_csv: "" },
        tables: [],
        discoveries: [],
        gate: { passed: true, version: health.gate_version, checks: [] },
      }
    : null;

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
  recordStatus("features", feats !== null, errOf(3));
  recordStatus("interactions", fgraph !== null, errOf(4));
  recordStatus("models", mods !== null, errOf(5));
  recordStatus("modelGraph", mgraph !== null, errOf(6));
  recordStatus("corrMatrix", corr !== null, errOf(7));
  recordStatus("ensemble", ens !== null, errOf(8));
  recordStatus("archetypes", arch !== null, errOf(9));
  recordStatus("terrain", terr !== null, errOf(10));
  recordStatus("hardSegments", hseg !== null, errOf(11));
  recordStatus("calibration", cal !== null, errOf(12));
  recordStatus("scoreHist", hist !== null, errOf(13));
  recordStatus("operating", tiers !== null, errOf(14));
  recordStatus("validity", val !== null, errOf(15));
  recordStatus("rejected", val !== null, errOf(15));
  const detailErr = errOf(3) ?? "Feature detail endpoint failed.";
  recordStatus("codebooks", cbRows.length > 0, detailErr);
  recordStatus("shapSummary", shapRows.length > 0, detailErr);
  recordStatus("shift", shiftRows !== null && shiftRows.length > 0, detailErr);
  recordStatus("simulator", simRows.length > 0, detailErr);

  const normalizedDiscoveries: DiscoveryRecord[] | null = disc
    ? disc.data.items.map((rec) => ({
        ...rec,
        discovery_id: rec.id ?? rec.discovery_id,
      }))
    : null;

  const normalizedHistRows = hist
    ? {
        rows: [
          ...hist.data.fraud.map((r) => ({ ...r, class: "fraud" })),
          ...hist.data.non_fraud.map((r) => ({ ...r, class: "non_fraud" })),
        ],
      }
    : null;

  return {
    failedCount,
    errors,
    statuses,
    bundle: {
      manifest,
      overview: ov ? ov.data : null,
      uncertainty: unc ? { rows: unc.data.candidates } : null,
      discoveries: normalizedDiscoveries,
      features: feats ? { rows: feats.data.features } : null,
      interactions: fgraph ? { rows: fgraph.data.edges } : null,
      codebooks: cbRows.length > 0 ? { rows: cbRows } : null,
      models: mods ? { rows: mods.data.models } : null,
      modelGraph: mgraph ? mgraph.data : null,
      corrMatrix: corr ? corr.data : null,
      ensemble: ens ? ens.data : null,
      archetypes: arch ? { rows: arch.data.clusters } : null,
      terrain: terr ? { rows: terr.data.grid } : null,
      hardSegments: hseg ? { rows: hseg.data.segments } : null,
      calibration: cal ? { rows: cal.data.curves } : null,
      scoreHist: normalizedHistRows,
      operating: tiers ? { rows: tiers.data.tiers } : null,
      validity: val ? { rows: val.data.leakage_audits } : null,
      rejected: val ? { rows: val.data.rejected } : null,
      shift: shiftRows ? { rows: shiftRows } : null,
      shapSummary: shapRows.length > 0 ? { rows: shapRows } : null,
      simulator:
        simRows.length > 0
          ? {
              model: "transparent additive surrogate (not the 45-model stack)",
              surrogate_oof_auc: Number.NaN,
              intercept: 0,
              rows: simRows,
            }
          : null,
    },
  };
}
