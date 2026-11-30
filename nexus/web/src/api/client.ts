import { MOCK_BUNDLE, type MockDiscoveryRecord, type NexusBundleData } from "../mock/bundleLoader";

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

async function fetchJson<T>(url: string, label: string, signal?: AbortSignal): Promise<T> {
  const t = withTimeout(signal);
  try {
    const res = await fetch(url, { signal: t.signal });
    if (!res.ok) throw new Error(await parseApiError(res, label));
    return (await res.json()) as T;
  } finally {
    t.cleanup();
  }
}

export async function fetchApiHealth(base = "/api/v1", signal?: AbortSignal): Promise<ApiHealthPayload> {
  return fetchJson<ApiHealthPayload>(`${base}/health`, "Health check failed", signal);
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

interface ApiFeatureDetail {
  name: string;
  bins: { bin_index: number; bin_low: number; bin_high: number; logit: number; n: number }[];
  codebook: { unique_count: number; collision_rate: number; orig_overlap: number; n: number } | null;
  shift?: NexusBundleData["shift"]["rows"];
  shap_summary?: { feature: string; mean_abs_shap: number; rank: number; n: number }[];
}

export async function fetchApiBundleSnapshot(
  base = "/api/v1",
  signal?: AbortSignal,
  health?: ApiHealthPayload | null
): Promise<{ bundle: NexusBundleData; failedCount: number }> {
  const settled = await Promise.allSettled([
    fetchJson<NexusBundleData["overview"]>(`${base}/overview`, "Overview fetch failed", signal),
    fetchJson<{ candidates: NexusBundleData["uncertainty"]["rows"] }>(`${base}/uncertainty`, "Uncertainty fetch failed", signal),
    fetchJson<{ items: MockDiscoveryRecord[] }>(`${base}/discoveries?limit=100`, "Discoveries fetch failed", signal),
    fetchJson<{ features: NexusBundleData["features"]["rows"] }>(`${base}/features`, "Features fetch failed", signal),
    fetchJson<{ edges: NexusBundleData["interactions"]["rows"] }>(`${base}/features/graph`, "Feature graph fetch failed", signal),
    fetchJson<{ models: NexusBundleData["models"]["rows"] }>(`${base}/models`, "Models fetch failed", signal),
    fetchJson<NexusBundleData["modelGraph"]>(`${base}/models/graph`, "Model graph fetch failed", signal),
    fetchJson<NexusBundleData["corrMatrix"]>(`${base}/models/correlations`, "Correlations fetch failed", signal),
    fetchJson<NexusBundleData["ensemble"]>(`${base}/ensemble`, "Ensemble fetch failed", signal),
    fetchJson<{ clusters: NexusBundleData["archetypes"]["rows"] }>(`${base}/archetypes`, "Archetypes fetch failed", signal),
    fetchJson<{ grid: NexusBundleData["terrain"]["rows"] }>(`${base}/archetypes/terrain`, "Terrain fetch failed", signal),
    fetchJson<{ segments: NexusBundleData["hardSegments"]["rows"] }>(`${base}/errors/segments`, "Hard segments fetch failed", signal),
    fetchJson<{ curves: NexusBundleData["calibration"]["rows"] }>(`${base}/calibration`, "Calibration fetch failed", signal),
    fetchJson<{
      fraud: { bin_low: number; bin_high: number; count: number }[];
      non_fraud: { bin_low: number; bin_high: number; count: number }[];
    }>(`${base}/operating/histograms`, "Histograms fetch failed", signal),
    fetchJson<{ tiers: NexusBundleData["operating"]["rows"] }>(`${base}/operating/tiers`, "Tiers fetch failed", signal),
    fetchJson<{
      leakage_audits: NexusBundleData["validity"]["rows"];
      rejected: NexusBundleData["rejected"]["rows"];
    }>(`${base}/validity`, "Validity fetch failed", signal),
  ]);

  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");

  let failedCount = settled.filter((r) => r.status === "rejected").length;
  const pick = <T,>(idx: number): T | null =>
    settled[idx].status === "fulfilled" ? (settled[idx] as PromiseFulfilledResult<T>).value : null;

  const ov = pick<NexusBundleData["overview"]>(0);
  const unc = pick<{ candidates: NexusBundleData["uncertainty"]["rows"] }>(1);
  const disc = pick<{ items: MockDiscoveryRecord[] }>(2);
  const feats = pick<{ features: NexusBundleData["features"]["rows"] }>(3);
  const fgraph = pick<{ edges: NexusBundleData["interactions"]["rows"] }>(4);
  const mods = pick<{ models: NexusBundleData["models"]["rows"] }>(5);
  const mgraph = pick<NexusBundleData["modelGraph"]>(6);
  const corr = pick<NexusBundleData["corrMatrix"]>(7);
  const ens = pick<NexusBundleData["ensemble"]>(8);
  const arch = pick<{ clusters: NexusBundleData["archetypes"]["rows"] }>(9);
  const terr = pick<{ grid: NexusBundleData["terrain"]["rows"] }>(10);
  const hseg = pick<{ segments: NexusBundleData["hardSegments"]["rows"] }>(11);
  const cal = pick<{ curves: NexusBundleData["calibration"]["rows"] }>(12);
  const hist = pick<{
    fraud: { bin_low: number; bin_high: number; count: number }[];
    non_fraud: { bin_low: number; bin_high: number; count: number }[];
  }>(13);
  const tiers = pick<{ tiers: NexusBundleData["operating"]["rows"] }>(14);
  const val = pick<{
    leakage_audits: NexusBundleData["validity"]["rows"];
    rejected: NexusBundleData["rejected"]["rows"];
  }>(15);

  // Hydrate feature detail bins, codebooks, shift, and TreeSHAP attributions for top 10 features
  const featureList = feats?.features ?? MOCK_BUNDLE.features.rows;
  const numericNames = featureList
    .filter((f) => (f as { type?: string; type_?: string }).type === "numeric" || (f as { type_?: string }).type_ === "numeric")
    .map((f) => f.name);
  const topDetailNames = (numericNames.length >= 6 ? numericNames : featureList.map((f) => f.name)).slice(0, 10);
  const featSettled = await Promise.allSettled(
    topDetailNames.map((fn) => fetchJson<ApiFeatureDetail>(`${base}/features/${encodeURIComponent(fn)}`, `Feature ${fn}`, signal))
  );
  failedCount += featSettled.filter((r) => r.status === "rejected").length;

  const simRows: NexusBundleData["simulator"]["rows"] = [];
  const cbRows: NexusBundleData["codebooks"]["rows"] = [];
  const shapRows: NexusBundleData["shapSummary"]["rows"] = [];
  let shiftRows: NexusBundleData["shift"]["rows"] | null = null;
  for (let i = 0; i < topDetailNames.length; i += 1) {
    const res = featSettled[i];
    if (res.status === "fulfilled") {
      if (i < 6) {
        for (const b of res.value.bins) {
          simRows.push({ ...b, feature: res.value.name });
        }
      }
      if (res.value.codebook) {
        cbRows.push({ feature: res.value.name, ...res.value.codebook });
      }
      if (res.value.shap_summary && res.value.shap_summary.length > 0) {
        shapRows.push(...res.value.shap_summary);
      }
      if (!shiftRows && res.value.shift && res.value.shift.length > 0) {
        shiftRows = res.value.shift;
      }
    }
  }
  shapRows.sort((a, b) => a.rank - b.rank);

  const normalizedDiscoveries: MockDiscoveryRecord[] = disc
    ? disc.items.map((rec) => ({
        ...rec,
        discovery_id: rec.id ?? rec.discovery_id,
      }))
    : MOCK_BUNDLE.discoveries;

  const normalizedHistRows: NexusBundleData["scoreHist"]["rows"] = hist
    ? [
        ...hist.fraud.map((r) => ({ ...r, class: "fraud" })),
        ...hist.non_fraud.map((r) => ({ ...r, class: "non_fraud" })),
      ]
    : MOCK_BUNDLE.scoreHist.rows;

  const resolvedVersion = health?.bundle_version ?? MOCK_BUNDLE.manifest.bundle_version;
  const resolvedIsMock = health ? health.bundle_version.startsWith("0.") : MOCK_BUNDLE.manifest.is_mock;

  return {
    failedCount,
    bundle: {
      ...MOCK_BUNDLE,
      manifest: {
        ...MOCK_BUNDLE.manifest,
        bundle_version: resolvedVersion,
        is_mock: resolvedIsMock,
        gate: {
          ...MOCK_BUNDLE.manifest.gate,
          version: health?.gate_version ?? MOCK_BUNDLE.manifest.gate.version,
        },
      },
      overview: ov ?? MOCK_BUNDLE.overview,
      uncertainty: unc ? { rows: unc.candidates } : MOCK_BUNDLE.uncertainty,
      discoveries: normalizedDiscoveries,
      features: feats ? { rows: feats.features } : MOCK_BUNDLE.features,
      interactions: fgraph ? { rows: fgraph.edges } : MOCK_BUNDLE.interactions,
      codebooks: cbRows.length > 0 ? { rows: cbRows } : MOCK_BUNDLE.codebooks,
      models: mods ? { rows: mods.models } : MOCK_BUNDLE.models,
      modelGraph: mgraph ?? MOCK_BUNDLE.modelGraph,
      corrMatrix: corr ?? MOCK_BUNDLE.corrMatrix,
      ensemble: ens ?? MOCK_BUNDLE.ensemble,
      archetypes: arch ? { rows: arch.clusters } : MOCK_BUNDLE.archetypes,
      terrain: terr ? { rows: terr.grid } : MOCK_BUNDLE.terrain,
      hardSegments: hseg ? { rows: hseg.segments } : MOCK_BUNDLE.hardSegments,
      calibration: cal ? { rows: cal.curves } : MOCK_BUNDLE.calibration,
      scoreHist: { rows: normalizedHistRows },
      operating: tiers ? { rows: tiers.tiers } : MOCK_BUNDLE.operating,
      validity: val ? { rows: val.leakage_audits } : MOCK_BUNDLE.validity,
      rejected: val ? { rows: val.rejected } : MOCK_BUNDLE.rejected,
      shift: shiftRows ? { rows: shiftRows } : MOCK_BUNDLE.shift,
      shapSummary: shapRows.length > 0 ? { rows: shapRows } : MOCK_BUNDLE.shapSummary,
      simulator: simRows.length > 0 ? { ...MOCK_BUNDLE.simulator, rows: simRows } : MOCK_BUNDLE.simulator,
    },
  };
}
