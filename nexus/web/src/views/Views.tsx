import { useEffect, useMemo, useState } from "react";
import { DESIGN_TOKENS, type DiscoveryStatus } from "../design/tokens";
import {
  CandidateIntervalPlot,
  CorrelationHeatmapSvg,
  FeatureNetwork2DSvg,
  LogitContributionBars,
  PruningCurveSvg,
  ReliabilityCurveSvg,
  ShapRankingBars,
  TerrainDensityHeatmapSvg,
} from "../design/Charts2D";
import { DataTableToggle, SimulationBanner, StatusChip, WidgetCard } from "../design/Primitives";
import { MOCK_BUNDLE, type MockDiscoveryRecord, type NexusBundleData } from "../mock/bundleLoader";
import { postApiSimulate, type ApiHealthPayload, type ApiSimulatePayload } from "../api/client";
import {
  LazySpatialHero3D,
  LazySpatialNetwork3D,
  LazySpatialTerrain3D,
  SpatialSwitch,
} from "../spatial/SpatialFrame";

export function DesignGalleryView({
  motionMode,
  onToggleMotion,
}: {
  motionMode: "full" | "reduced";
  onToggleMotion: () => void;
}) {
  const statuses: DiscoveryStatus[] = ["Validated", "Exploratory", "Rejected", "Inconclusive"];

  return (
    <div className="space-y-6">
      <WidgetCard
        title="Design Tokens & Accessible Colour Palette"
        question="Do semantic colours and surfaces satisfy WCAG AA >= 4.5:1 contrast?"
        source="nexus/web/src/design/tokens.ts"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs" style={{ color: "var(--nx-text-2)" }}>
            Current motion mode: <strong className="nx-mono">{motionMode}</strong>
          </span>
          <button
            type="button"
            onClick={onToggleMotion}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs font-medium"
            style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}
          >
            Switch Motion Mode ({motionMode === "full" ? "Enable Reduced" : "Enable Full"})
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {DESIGN_TOKENS.map((t) => (
            <div
              key={t.token}
              className="flex items-center gap-3 rounded-lg p-3"
              style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}
            >
              <div
                className="h-10 w-10 shrink-0 rounded-md"
                style={{ backgroundColor: `var(${t.cssVar})`, border: "1px solid var(--nx-line)" }}
                aria-hidden="true"
              />
              <div className="min-w-0 text-xs">
                <div className="font-semibold nx-mono">{t.token}</div>
                <div style={{ color: "var(--nx-text-2)" }}>
                  Dark {t.hexDark} · Light {t.hexLight}
                </div>
                <div className="text-[11px]" style={{ color: "var(--nx-cyan)" }}>
                  Contrast: {t.contrastOnBg1}
                </div>
              </div>
            </div>
          ))}
        </div>
      </WidgetCard>

      <WidgetCard
        title="Epistemic Status Chips & Structural Primitives"
        question="Does every discovery state pair icon, border, and accessible text?"
        source="nexus/web/src/design/Primitives.tsx"
      >
        <div className="flex flex-wrap gap-3">
          {statuses.map((s) => (
            <StatusChip key={s} status={s} />
          ))}
        </div>
        <div className="mt-4">
          <SimulationBanner />
        </div>
      </WidgetCard>
    </div>
  );
}

export function LandingView({
  onNavigate,
  bundle = MOCK_BUNDLE,
  apiHealth = null,
  webglSafe = false,
  theme = "dark",
  motionMode = "reduced",
}: {
  onNavigate: (route: string) => void;
  bundle?: NexusBundleData;
  apiHealth?: ApiHealthPayload | null;
  webglSafe?: boolean;
  theme?: "dark" | "light";
  motionMode?: "full" | "reduced";
}) {
  const familySummary = ["LightGBM", "CatBoost", "XGBoost", "Spline-GAM", "TabM", "NeuralNet"];
  const trainRowsText = bundle.overview.dataset.train_rows.toLocaleString("en-US");
  const slot1AucText = bundle.overview.headline.slot1_oof_auc.toFixed(6);
  const bundleVer = apiHealth?.bundle_version ?? bundle.manifest.bundle_version;
  return (
    <div className="space-y-6">
      <WidgetCard
        title="NEXUS // Read-Only Research Portal"
        question="What is NEXUS, and what evidence sits inside the verified bundle?"
        source={apiHealth ? "/api/v1/overview + /api/v1/health" : "nexus/mock/bundle/manifest.json"}
        evidenceNote="Reads strictly aggregate tables validated at startup (K_MIN=50, zero row identifiers)."
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="space-y-3">
            <h1 className="text-xl font-semibold" style={{ fontFamily: "var(--nx-font-display)" }}>
              Explore the evidence from {trainRowsText} synthetic credit card transactions
            </h1>
            <p className="text-sm leading-relaxed" style={{ color: "var(--nx-text-2)" }}>
              NEXUS is a read-only scientific companion over the {bundle.models.rows.length}-model, six-family S6E11 ensemble
              ({slot1AucText} nested OOF ROC-AUC). Raw rows remain offline; only gate-verified aggregate
              tables with minimum support n &gt;= 50 reach the interface.
            </p>
            <div className="flex flex-wrap gap-2 pt-2">
              <button
                type="button"
                onClick={() => onNavigate("/command")}
                className="nx-focus min-h-[44px] rounded-lg px-4 py-2 text-sm font-medium"
                style={{ backgroundColor: "var(--nx-cyan)", color: "var(--nx-on-accent)" }}
              >
                Open Command Center
              </button>
              <button
                type="button"
                onClick={() => onNavigate("/design")}
                className="nx-focus min-h-[44px] rounded-lg px-4 py-2 text-sm font-medium"
                style={{ border: "1px solid var(--nx-line)" }}
              >
                Inspect Design Gallery
              </button>
            </div>
          </div>

          <div
            className="flex flex-col items-center justify-center rounded-xl p-4"
            style={{ backgroundColor: "var(--nx-glass)", border: "1px solid var(--nx-line)" }}
          >
            <div className="w-full">
              <SpatialSwitch
                webglSafe={webglSafe}
                title="Hero Spatial Topology"
                fallback2d={
                  <svg viewBox="0 0 280 200" className="mx-auto w-full max-w-xs" role="img" aria-label="2D SVG radial diagram of the six model families">
                    <circle cx="140" cy="100" r="26" fill="none" stroke="var(--nx-cyan)" strokeWidth="2" />
                    <text x="140" y="104" textAnchor="middle" fill="var(--nx-text-1)" fontSize="10" fontFamily="monospace">
                      {bundle.models.rows.length} Models
                    </text>
                    {familySummary.map((fam, idx) => {
                      const ang = (idx / familySummary.length) * Math.PI * 2 - Math.PI / 2;
                      const x = 140 + Math.cos(ang) * 76;
                      const y = 100 + Math.sin(ang) * 66;
                      return (
                        <g key={fam}>
                          <line x1="140" y1="100" x2={x} y2={y} stroke="var(--nx-line)" strokeWidth="1.5" />
                          <circle cx={x} cy={y} r="14" fill="var(--nx-bg-1)" stroke="var(--nx-violet-400)" strokeWidth="1.5" />
                          <text x={x} y={y + 26} textAnchor="middle" fill="var(--nx-text-2)" fontSize="9">
                            {fam}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                }
              >
                <LazySpatialHero3D theme={theme} motionMode={motionMode} />
              </SpatialSwitch>
            </div>
            <p className="mt-2 text-[11px]" style={{ color: "var(--nx-text-2)" }}>
              WebGL2 spatial manifold with automatic 2D SVG safe fallback · Bundle {bundleVer}
            </p>
          </div>
        </div>
      </WidgetCard>
    </div>
  );
}

export function CommandCenterView({
  onSelectDiscovery,
  bundle = MOCK_BUNDLE,
  apiHealth = null,
}: {
  onSelectDiscovery: (id: string) => void;
  bundle?: NexusBundleData;
  apiHealth?: ApiHealthPayload | null;
}) {
  const candidates = bundle.uncertainty.rows;
  const counts = bundle.discoveries.reduce<Record<DiscoveryStatus, number>>(
    (acc, d) => ({ ...acc, [d.status]: acc[d.status] + 1 }),
    { Validated: 0, Exploratory: 0, Rejected: 0, Inconclusive: 0 }
  );
  const gateVersion = apiHealth?.gate_version ?? bundle.manifest.gate.version;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {candidates.map((c) => (
          <WidgetCard
            key={c.name}
            title={c.name}
            question="What is this candidate's measured OOF ROC-AUC and uncertainty?"
            source={apiHealth ? "/api/v1/uncertainty" : "uncertainty.json"}
          >
            <div className="text-2xl font-bold nx-mono" style={{ color: "var(--nx-cyan)" }}>
              {c.oof_auc.toFixed(6)}
            </div>
            <div className="mt-1 text-xs nx-mono" style={{ color: "var(--nx-text-2)" }}>
              95% CI [{c.ci_low.toFixed(6)}, {c.ci_high.toFixed(6)}] · SE {c.se.toFixed(6)}
            </div>
          </WidgetCard>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <WidgetCard
          title="Candidate Uncertainty Comparison (95% CI Whiskers)"
          question="Do Slot 1 and Slot 2 confidence intervals overlap relative to the single-model ceiling?"
          source={apiHealth ? "/api/v1/uncertainty" : "uncertainty.json"}
        >
          <CandidateIntervalPlot candidates={candidates} />
        </WidgetCard>

        <WidgetCard
          title="Ensemble Clone-Pruning Trajectory"
          question="How does ensemble OOF ROC-AUC respond as redundant clones are pruned?"
          source={apiHealth ? "/api/v1/ensemble" : "ensemble.json"}
        >
          <PruningCurveSvg points={bundle.ensemble.pruning_curve} />
        </WidgetCard>
      </div>

      <WidgetCard
        title="Bundle Integrity & Gate Attestation"
        question="Did the served aggregate tables pass schema and privacy verification?"
        source={apiHealth ? "/api/v1/health" : "manifest.json"}
      >
        <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Bundle Mode</div>
            <div className="font-semibold nx-mono">{bundle.manifest.is_mock ? "MOCK SYNTHETIC" : "VERIFIED"}</div>
          </div>
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Gate Status</div>
            <div className="font-semibold nx-mono" style={{ color: "var(--nx-emerald)" }}>
              {bundle.manifest.gate.passed ? `PASS v${gateVersion}` : "FAIL"}
            </div>
          </div>
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Tables Verified</div>
            <div className="font-semibold nx-mono">{bundle.manifest.tables.length}</div>
          </div>
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Minimum Cell Support</div>
            <div className="font-semibold nx-mono">n &gt;= 50</div>
          </div>
        </div>
      </WidgetCard>

      <WidgetCard
        title="Discovery Registry Snapshot"
        question="How many findings sit in each epistemic tier?"
        source={apiHealth ? "/api/v1/discoveries" : "discoveries.json"}
      >
        <div className="mb-3 flex flex-wrap gap-2">
          {(Object.keys(counts) as DiscoveryStatus[]).map((st) => (
            <span key={st} className="inline-flex items-center gap-1.5 text-xs">
              <StatusChip status={st} />
              <strong className="nx-mono">{counts[st]}</strong>
            </span>
          ))}
        </div>

        <ul className="space-y-2">
          {bundle.discoveries.map((d) => (
            <li key={d.discovery_id}>
              <button
                type="button"
                onClick={() => onSelectDiscovery(d.discovery_id)}
                className="nx-focus flex min-h-[44px] w-full flex-wrap items-center justify-between gap-2 rounded-lg p-3 text-left text-xs"
                style={{ backgroundColor: "var(--nx-glass)", border: "1px solid var(--nx-line)" }}
              >
                <div>
                  <span className="font-bold nx-mono" style={{ color: "var(--nx-cyan)" }}>
                    {d.discovery_id} ({d.track})
                  </span>{" "}
                  <span className="font-medium">{d.title}</span>
                </div>
                <StatusChip status={d.status} />
              </button>
            </li>
          ))}
        </ul>
      </WidgetCard>
    </div>
  );
}

export function DiscoveriesView({
  selectedId,
  bookmarks,
  onSelectId,
  onToggleBookmark,
  bundle = MOCK_BUNDLE,
}: {
  selectedId: string | null;
  bookmarks: string[];
  onSelectId: (id: string) => void;
  onToggleBookmark: (id: string) => void;
  bundle?: NexusBundleData;
}) {
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [compareIds, setCompareIds] = useState<[string, string]>(["D001", "D003"]);
  const filtered = bundle.discoveries.filter(
    (d) => statusFilter === "ALL" || d.status === statusFilter
  );
  const matchedInFilter = selectedId ? filtered.find((d) => d.discovery_id === selectedId) : undefined;
  const matchedAny = selectedId ? bundle.discoveries.find((d) => d.discovery_id === selectedId) : undefined;
  const active: MockDiscoveryRecord | undefined = matchedInFilter ?? filtered[0] ?? matchedAny;
  const missingRequestedId = statusFilter === "ALL" && selectedId && !matchedAny ? selectedId : null;

  const cmpA = bundle.discoveries.find((d) => d.discovery_id === compareIds[0]);
  const cmpB = bundle.discoveries.find((d) => d.discovery_id === compareIds[1]);

  return (
    <div className="space-y-4">
      {missingRequestedId && (
        <div
          role="status"
          className="rounded-xl px-4 py-2.5 text-xs"
          style={{
            backgroundColor: "var(--nx-glass)",
            border: "1px solid var(--nx-amber)",
            color: "var(--nx-amber)",
          }}
        >
          Discovery <span className="font-bold nx-mono">{missingRequestedId}</span> was not found in the verified
          bundle — showing {active?.discovery_id ?? "available findings"}.
        </div>
      )}
      <WidgetCard
        title="Discovery Feed & Epistemic Evidence Trail"
        question="What was found, and how well does replication support each claim?"
        source="discoveries.json"
      >
        <div className="mb-3 flex flex-wrap gap-2">
          {["ALL", "Validated", "Exploratory", "Rejected", "Inconclusive"].map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setStatusFilter(f)}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs"
              style={{
                border: "1px solid var(--nx-line)",
                backgroundColor: statusFilter === f ? "var(--nx-glass)" : "transparent",
                color: statusFilter === f ? "var(--nx-cyan)" : "var(--nx-text-2)",
              }}
            >
              {f}
            </button>
          ))}
        </div>

        <div className="mb-3 flex flex-wrap gap-2">
          {filtered.map((item) => (
            <button
              key={item.discovery_id}
              type="button"
              onClick={() => onSelectId(item.discovery_id)}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs nx-mono"
              style={{
                border: "1px solid var(--nx-line)",
                backgroundColor: active?.discovery_id === item.discovery_id ? "var(--nx-glass)" : "transparent",
                color: active?.discovery_id === item.discovery_id ? "var(--nx-cyan)" : "var(--nx-text-1)",
              }}
            >
              Inspect {item.discovery_id}
            </button>
          ))}
        </div>

        <DataTableToggle
          caption="Discovery records"
          columns={[
            { key: "discovery_id", label: "ID" },
            { key: "track", label: "Track" },
            { key: "status", label: "Status" },
            { key: "title", label: "Finding" },
            { key: "n", label: "Support n" },
          ]}
          rows={filtered.map((r) => ({ ...r }))}
        />
      </WidgetCard>

      {active && (
        <WidgetCard
          title={`${active.discovery_id} — ${active.title}`}
          question={active.question}
          source={`discoveries.json#${active.discovery_id}`}
          evidenceNote={active.caveat}
        >
          <div className="space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <StatusChip status={active.status} />
              <button
                type="button"
                onClick={() => onToggleBookmark(active.discovery_id)}
                className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5"
                style={{ border: "1px solid var(--nx-line)", color: "var(--nx-cyan)" }}
              >
                {bookmarks.includes(active.discovery_id) ? "Bookmarked" : "Bookmark Discovery"}
              </button>
            </div>
            <p><strong>Method:</strong> {active.method}</p>
            <p className="nx-mono">
              <strong>Effect:</strong> {active.effect.value} [{active.effect.ci_low}, {active.effect.ci_high}] {active.effect.unit} ·{" "}
              <strong>BH-FDR q:</strong> {active.test.q} · <strong>Folds:</strong> {active.stability.folds_passing}/{active.stability.folds_total}
            </p>
            <p><strong>Rationale:</strong> {active.status_rationale}</p>
            <p className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)", color: "var(--nx-amber)" }}>
              <strong>Caveat:</strong> {active.caveat}
            </p>
          </div>
        </WidgetCard>
      )}

      <WidgetCard
        title="Side-by-Side Discovery Comparison"
        question="How do effect size, FDR q-value, and fold stability compare across two discoveries?"
        source="discoveries.json"
      >
        <div className="mb-3 flex flex-wrap gap-3 text-xs">
          <label className="flex items-center gap-2">
            <span>Left:</span>
            <select
              aria-label="Compare left discovery"
              value={compareIds[0]}
              onChange={(e) => setCompareIds([e.target.value, compareIds[1]])}
              className="nx-focus min-h-[44px] rounded-lg px-2.5 py-1 nx-mono"
              style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-bg-1)" }}
            >
              {bundle.discoveries.map((d) => (
                <option key={d.discovery_id} value={d.discovery_id}>
                  {d.discovery_id} ({d.status})
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-2">
            <span>Right:</span>
            <select
              aria-label="Compare right discovery"
              value={compareIds[1]}
              onChange={(e) => setCompareIds([compareIds[0], e.target.value])}
              className="nx-focus min-h-[44px] rounded-lg px-2.5 py-1 nx-mono"
              style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-bg-1)" }}
            >
              {bundle.discoveries.map((d) => (
                <option key={d.discovery_id} value={d.discovery_id}>
                  {d.discovery_id} ({d.status})
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 text-xs">
          {[cmpA, cmpB].map((rec, i) =>
            rec ? (
              <div key={i} className="rounded-lg p-3 space-y-1.5" style={{ backgroundColor: "var(--nx-glass)", border: "1px solid var(--nx-line)" }}>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-bold nx-mono">{rec.discovery_id} ({rec.track})</span>
                  <StatusChip status={rec.status} />
                </div>
                <p>{rec.title}</p>
                <p className="nx-mono" style={{ color: "var(--nx-text-2)" }}>
                  Effect: {rec.effect.value} ({rec.effect.unit}) · q={rec.test.q} · folds={rec.stability.folds_passing}/5 · n={rec.n}
                </p>
              </div>
            ) : null
          )}
        </div>
      </WidgetCard>
    </div>
  );
}

export function SimulatorView({
  apiMode = false,
  bundle = MOCK_BUNDLE,
}: {
  apiMode?: boolean;
  bundle?: NexusBundleData;
}) {
  const controlFeatures = useMemo(
    () => Array.from(new Set(bundle.simulator.rows.map((r) => r.feature))).slice(0, 6),
    [bundle.simulator.rows]
  );
  const maxBinByFeature = useMemo(() => {
    const out: Record<string, number> = {};
    for (const f of controlFeatures) {
      const fRows = bundle.simulator.rows.filter((r) => r.feature === f);
      out[f] = Math.max(1, ...fRows.map((r) => r.bin_index));
    }
    return out;
  }, [bundle.simulator.rows, controlFeatures]);
  const [bins, setBins] = useState<Record<string, number>>(() =>
    Object.fromEntries(controlFeatures.map((f, idx) => [f, Math.min(maxBinByFeature[f] ?? 9, (idx + 3) % 10)]))
  );
  const [apiResult, setApiResult] = useState<ApiSimulatePayload | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const contributions = controlFeatures.map((feat, idx) => {
    const maxB = maxBinByFeature[feat] ?? 9;
    const rawBin = bins[feat] ?? (idx + 3) % (maxB + 1);
    const binIdx = Math.min(maxB, rawBin);
    const match = bundle.simulator.rows.find((r) => r.feature === feat && r.bin_index === binIdx);
    return { feature: feat, logit: match?.logit ?? 0, midVal: match ? (match.bin_low + match.bin_high) / 2 : 0.5 };
  });

  const totalLogit =
    bundle.simulator.intercept + contributions.reduce((acc, c) => acc + c.logit, 0);
  const clientProb = 1 / (1 + Math.exp(-totalLogit));
  const payloadKey = JSON.stringify(
    Object.fromEntries(contributions.map((c) => [c.feature, Number(c.midVal.toFixed(4))]))
  );

  useEffect(() => {
    if (!apiMode) {
      setApiResult(null);
      setApiError(null);
      return;
    }
    setApiResult(null);
    const ctrl = new AbortController();
    postApiSimulate(JSON.parse(payloadKey) as Record<string, number>, "/api/v1", ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted) {
          setApiResult(res);
          setApiError(null);
        }
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setApiResult(null);
          setApiError(err instanceof Error ? err.message : "API simulation unavailable");
        }
      });
    return () => {
      ctrl.abort();
    };
  }, [apiMode, payloadKey]);

  const shownProb = apiMode && apiResult !== null ? apiResult.score : clientProb;
  const shownPercentile = apiMode && apiResult !== null ? apiResult.percentile : null;
  const shownAuc =
    apiMode && apiResult !== null ? apiResult.surrogate_oof_auc : bundle.simulator.surrogate_oof_auc;
  const shownContributions =
    apiMode && apiResult !== null ? apiResult.contributions : contributions;

  return (
    <div className="space-y-4">
      <SimulationBanner surrogateAuc={shownAuc} />

      {apiMode && apiError && (
        <div
          role="alert"
          className="rounded-xl px-4 py-2.5 text-xs"
          style={{
            backgroundColor: "var(--nx-glass)",
            border: "1px solid var(--nx-amber)",
            color: "var(--nx-amber)",
          }}
        >
          API simulation unavailable ({apiError}); displaying local Spline-GAM surrogate fallback.
        </div>
      )}

      <WidgetCard
        title="Transparent Additive Surrogate Playground"
        question="What does an additive bin-score table output for hypothetical user inputs?"
        source={apiMode && apiResult !== null ? "/api/v1/simulate (API Connected)" : "simulator.json"}
        evidenceNote="Raw-feature Spline-GAM only; excludes the 45-model ensemble and excludes competition rows."
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {controlFeatures.map((feat) => {
            const maxBin = maxBinByFeature[feat] ?? 9;
            const curBin = Math.min(maxBin, bins[feat] ?? 0);
            return (
              <label key={feat} className="block text-xs">
                <span className="font-medium nx-mono">
                  {feat} (bin {curBin}/{maxBin})
                </span>
                <input
                  type="range"
                  min={0}
                  max={maxBin}
                  value={curBin}
                  onChange={(e) => setBins((prev) => ({ ...prev, [feat]: Number(e.target.value) }))}
                  className="nx-focus mt-2 block min-h-[44px] w-full"
                />
              </label>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>
              Simulated Score {shownPercentile !== null ? `(p${shownPercentile})` : ""}
            </div>
            <div className="text-xl font-bold nx-mono" style={{ color: "var(--nx-amber)" }}>
              {shownProb.toFixed(6)}
            </div>
          </div>
          <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Surrogate OOF AUC</div>
            <div className="text-xl font-bold nx-mono">{shownAuc.toFixed(6)}</div>
          </div>
          <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Required Label</div>
            <div className="text-xl font-bold nx-mono" style={{ color: "var(--nx-amber)" }}>SIMULATION</div>
          </div>
        </div>

        <div className="mt-4 rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
          <h3 className="mb-2 text-xs font-semibold">Feature Log-Odds Contributions</h3>
          <LogitContributionBars items={shownContributions} />
        </div>
      </WidgetCard>
    </div>
  );
}

export function LabSummaryView({
  route,
  bundle = MOCK_BUNDLE,
  webglSafe = false,
  theme = "dark",
  motionMode = "reduced",
}: {
  route: string;
  bookmarks: string[];
  bundle?: NexusBundleData;
  webglSafe?: boolean;
  theme?: "dark" | "light";
  motionMode?: "full" | "reduced";
}) {
  const [familyFilter, setFamilyFilter] = useState<string>("ALL");
  const [corrCutoff, setCorrCutoff] = useState<number>(0.95);
  const [modelPair, setModelPair] = useState<[string, string]>(["M01", "M02"]);
  const [calModel, setCalModel] = useState<string>("Slot1");
  const [calSubgroup, setCalSubgroup] = useState<string>("overall");
  const [costRatio, setCostRatio] = useState<number>(20);
  const [threshold, setThreshold] = useState<number>(0.25);

  if (route === "/lab/models") {
    const families = ["ALL", "LightGBM", "CatBoost", "XGBoost", "Spline-GAM", "TabM", "NeuralNet"];
    const filteredModels = bundle.models.rows.filter(
      (m) => familyFilter === "ALL" || m.family === familyFilter
    );
    const familyIds = new Set(filteredModels.map((m) => m.model_id));
    const filteredEdges = bundle.modelGraph.edges.filter(
      (e) =>
        e.correlation >= corrCutoff &&
        (familyFilter === "ALL" || familyIds.has(e.source) || familyIds.has(e.target))
    );
    const activeEdges = filteredEdges.length;
    const modA = bundle.models.rows.find((m) => m.model_id === modelPair[0]);
    const modB = bundle.models.rows.find((m) => m.model_id === modelPair[1]);

    return (
      <div className="space-y-4">
        <WidgetCard
          title="Models Lab — Diversity, Correlations & Comparison"
          question="How do the 45 Level-1 models cluster across families and correlation cutoffs?"
          source="models.json + corr_matrix.json + model_graph.json"
        >
          <div className="mb-3 flex flex-wrap gap-1.5">
            {families.map((fam) => (
              <button
                key={fam}
                type="button"
                onClick={() => setFamilyFilter(fam)}
                className="nx-focus min-h-[44px] rounded-lg px-3 py-1 text-xs"
                style={{
                  border: "1px solid var(--nx-line)",
                  backgroundColor: familyFilter === fam ? "var(--nx-glass)" : "transparent",
                  color: familyFilter === fam ? "var(--nx-cyan)" : "var(--nx-text-2)",
                }}
              >
                {fam}
              </button>
            ))}
          </div>

          <div className="mb-4 grid grid-cols-1 gap-4 md:grid-cols-2 text-xs">
            <label className="block">
              <span className="nx-mono">
                Correlation edge threshold r &gt;= {corrCutoff.toFixed(2)} ({activeEdges} edges shown)
              </span>
              <input
                type="range"
                min={0.85}
                max={0.99}
                step={0.01}
                value={corrCutoff}
                onChange={(e) => setCorrCutoff(Number(e.target.value))}
                className="nx-focus mt-1 block min-h-[44px] w-full"
              />
            </label>

            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Compare model A"
                value={modelPair[0]}
                onChange={(e) => setModelPair([e.target.value, modelPair[1]])}
                className="nx-focus min-h-[44px] rounded-lg px-2 py-1 nx-mono"
                style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-bg-1)" }}
              >
                {bundle.models.rows.map((m) => (
                  <option key={m.model_id} value={m.model_id}>{m.model_id} ({m.family})</option>
                ))}
              </select>
              <select
                aria-label="Compare model B"
                value={modelPair[1]}
                onChange={(e) => setModelPair([modelPair[0], e.target.value])}
                className="nx-focus min-h-[44px] rounded-lg px-2 py-1 nx-mono"
                style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-bg-1)" }}
              >
                {bundle.models.rows.map((m) => (
                  <option key={m.model_id} value={m.model_id}>{m.model_id} ({m.family})</option>
                ))}
              </select>
              {modA && modB && (
                <span className="nx-mono" style={{ color: "var(--nx-cyan)" }}>
                  Delta: {(modA.oof_auc - modB.oof_auc >= 0 ? "+" : "")}{(modA.oof_auc - modB.oof_auc).toFixed(6)}
                </span>
              )}
            </div>
          </div>

          <div className="mb-3 grid grid-cols-1 gap-4 md:grid-cols-2">
            <CorrelationHeatmapSvg
              names={bundle.corrMatrix.model_names}
              matrix={bundle.corrMatrix.matrix}
            />
            <div className="rounded-lg p-3 text-xs" style={{ backgroundColor: "var(--nx-glass)", border: "1px solid var(--nx-line)" }}>
              <div className="mb-2 font-semibold">
                Strong Collinearity Pairs (r &gt;= {corrCutoff.toFixed(2)})
              </div>
              {filteredEdges.length === 0 ? (
                <p style={{ color: "var(--nx-text-2)" }}>No model edges exceed r = {corrCutoff.toFixed(2)}.</p>
              ) : (
                <ul className="max-h-52 space-y-1 overflow-y-auto nx-mono">
                  {filteredEdges.slice(0, 12).map((e) => (
                    <li key={`${e.source}-${e.target}`} className="flex justify-between gap-2">
                      <span>{e.source} &lt;-&gt; {e.target}</span>
                      <span style={{ color: "var(--nx-cyan)" }}>r={e.correlation.toFixed(4)}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          <DataTableToggle
            caption="Filtered model library summary"
            columns={[
              { key: "model_id", label: "ID" },
              { key: "name", label: "Name" },
              { key: "family", label: "Family" },
              { key: "view", label: "View" },
              { key: "oof_auc", label: "OOF AUC" },
              { key: "n", label: "Support n" },
            ]}
            rows={filteredModels}
          />
        </WidgetCard>
      </div>
    );
  }

  if (route === "/lab/features") {
    return (
      <div className="space-y-4">
        <WidgetCard
          title="Feature Interactions & Discrete Codebooks"
          question="Which features carry strongest signal, and how do validated vs exploratory pairs connect?"
          source="features.json + interactions.json + codebooks.json"
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <SpatialSwitch
                webglSafe={webglSafe}
                title="Feature Network"
                fallback2d={
                  <FeatureNetwork2DSvg
                    nodes={bundle.features.rows}
                    edges={bundle.interactions.rows}
                  />
                }
              >
                <LazySpatialNetwork3D
                  nodes={bundle.features.rows}
                  edges={bundle.interactions.rows}
                  theme={theme}
                  motionMode={motionMode}
                />
              </SpatialSwitch>
              <p className="mt-1 text-[11px]" style={{ color: "var(--nx-text-2)" }}>
                Green links: Validated pairs · Cyan links: Exploratory pairs (toggle 2D: WebGL Safe for SVG).
              </p>
            </div>
            <DataTableToggle
              caption="Feature codebook repetition"
              columns={[
                { key: "feature", label: "Feature" },
                { key: "unique_count", label: "Unique" },
                { key: "collision_rate", label: "Collision" },
                { key: "orig_overlap", label: "Orig Overlap" },
                { key: "n", label: "Support n" },
              ]}
              rows={bundle.codebooks.rows}
            />
          </div>
          <div className="mt-4 rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
            <h3 className="mb-2 text-xs font-semibold">Out-of-Fold TreeSHAP Attribution Ranking (T03)</h3>
            <ShapRankingBars items={bundle.shapSummary.rows} />
          </div>
        </WidgetCard>
      </div>
    );
  }

  if (route === "/lab/operating") {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    for (const r of bundle.scoreHist.rows) {
      const predictedPos = r.bin_low >= threshold;
      if (r.class === "fraud") {
        if (predictedPos) tp += r.count;
        else fn += r.count;
      } else if (predictedPos) {
        fp += r.count;
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const relativeCost = fp + costRatio * fn;

    return (
      <div className="space-y-4">
        <WidgetCard
          title="Operating Points & Client-Side Cost-Ratio Simulator"
          question="How do Top-K alert tiers trade false positives against missed fraud at different cost ratios?"
          source="score_hist.json + operating.json"
        >
          <div className="mb-4 grid grid-cols-1 gap-4 md:grid-cols-2 text-xs">
            <label className="block">
              <span className="nx-mono">Score threshold: {threshold.toFixed(2)}</span>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="nx-focus mt-1 block min-h-[44px] w-full"
              />
            </label>
            <label className="block">
              <span className="nx-mono">Missed-fraud / false-alarm cost ratio: {costRatio}x</span>
              <input
                type="range"
                min={5}
                max={50}
                step={5}
                value={costRatio}
                onChange={(e) => setCostRatio(Number(e.target.value))}
                className="nx-focus mt-1 block min-h-[44px] w-full"
              />
            </label>
          </div>

          <div className="mb-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
            <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div style={{ color: "var(--nx-text-2)" }}>Simulated Precision / Recall</div>
              <div className="text-lg font-bold nx-mono" style={{ color: "var(--nx-cyan)" }}>
                {(precision * 100).toFixed(1)}% / {(recall * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div style={{ color: "var(--nx-text-2)" }}>Histogram Flagged Volume</div>
              <div className="text-lg font-bold nx-mono">{(tp + fp).toLocaleString("en-US")}</div>
            </div>
            <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div style={{ color: "var(--nx-text-2)" }}>Relative Cost Index</div>
              <div className="text-lg font-bold nx-mono" style={{ color: "var(--nx-amber)" }}>
                {relativeCost.toLocaleString("en-US")}
              </div>
            </div>
          </div>

          <DataTableToggle
            caption="Operating alert tiers"
            columns={[
              { key: "tier", label: "Tier" },
              { key: "threshold", label: "Threshold" },
              { key: "precision", label: "Precision" },
              { key: "recall", label: "Recall" },
              { key: "f1", label: "F1" },
              { key: "n", label: "Support n" },
            ]}
            rows={bundle.operating.rows}
          />
        </WidgetCard>
      </div>
    );
  }

  if (route === "/lab/validity") {
    return (
      <div className="space-y-4">
        <WidgetCard
          title="Leakage Audits, Rejected Hypotheses & Covariate Shift"
          question="What failed testing cleanly, verified zero validation leakage, or measured shift?"
          source="validity.json + rejected.json + shift.json"
        >
          <DataTableToggle
            caption="Leakage audit checks"
            columns={[
              { key: "check", label: "Audit Check" },
              { key: "value", label: "Metric" },
              { key: "status", label: "Status" },
              { key: "note", label: "Note" },
              { key: "n", label: "Support n" },
            ]}
            rows={bundle.validity.rows}
          />
          <DataTableToggle
            caption="Rejected experiments"
            columns={[
              { key: "experiment", label: "Experiment" },
              { key: "delta", label: "AUC Delta" },
              { key: "root_cause", label: "Reason" },
              { key: "n", label: "Support n" },
            ]}
            rows={bundle.rejected.rows}
          />
          <DataTableToggle
            caption="Covariate shift controls"
            columns={[
              { key: "comparison", label: "Comparison" },
              { key: "adversarial_auc", label: "Adversarial AUC" },
              { key: "label", label: "Classification" },
              { key: "n", label: "Support n" },
            ]}
            rows={bundle.shift.rows}
          />
        </WidgetCard>
      </div>
    );
  }

  if (route === "/lab/archetypes") {
    return (
      <WidgetCard
        title="Behavioural Clusters & Fraud Risk Terrain"
        question="How stable are fraud behavioural clusters, and where does aggregate density concentrate?"
        source="archetypes.json + terrain.json"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <SpatialSwitch
              webglSafe={webglSafe}
              title="Archetype Risk Terrain"
              fallback2d={<TerrainDensityHeatmapSvg cells={bundle.terrain.rows} />}
            >
              <LazySpatialTerrain3D
                cells={bundle.terrain.rows}
                theme={theme}
                motionMode={motionMode}
              />
            </SpatialSwitch>
            <p className="mt-1 text-[11px]" style={{ color: "var(--nx-text-2)" }}>
              Aggregated 10x10 risk terrain (every cell enforces n &gt;= 50; zero raw rows).
            </p>
          </div>
          <DataTableToggle
            caption="Fraud cluster aggregates"
            columns={[
              { key: "cluster", label: "Cluster" },
              { key: "n", label: "Support n" },
              { key: "fraud_rate", label: "Fraud Rate" },
              { key: "stability_ari", label: "ARI" },
            ]}
            rows={bundle.archetypes.rows}
          />
        </div>
      </WidgetCard>
    );
  }

  if (route === "/lab/errors") {
    return (
      <WidgetCard
        title="Hard-Miss Segments"
        question="Where do false negatives concentrate across subgroups?"
        source="hard_segments.json"
      >
        <DataTableToggle
          caption="Hard-miss segments"
          columns={[
            { key: "segment", label: "Segment" },
            { key: "fn_rate", label: "FN Rate" },
            { key: "ci_low", label: "CI Low" },
            { key: "ci_high", label: "CI High" },
            { key: "n", label: "Support n" },
          ]}
          rows={bundle.hardSegments.rows}
        />
      </WidgetCard>
    );
  }

  if (route === "/lab/calibration") {
    const models = Array.from(new Set(bundle.calibration.rows.map((r) => r.model)));
    const subgroups = Array.from(new Set(bundle.calibration.rows.map((r) => r.subgroup)));
    const activeModel = models.includes(calModel) ? calModel : (models[0] ?? calModel);
    const activeSubgroup = subgroups.includes(calSubgroup) ? calSubgroup : (subgroups[0] ?? calSubgroup);
    const filteredRows = bundle.calibration.rows.filter(
      (r) => r.model === activeModel && r.subgroup === activeSubgroup
    );
    return (
      <WidgetCard
        title="Calibration Reliability Curves"
        question="How closely do predicted probabilities align with observed rates across models and subgroups?"
        source="calibration.json"
      >
        <div className="mb-3 flex flex-wrap gap-3 text-xs">
          <label className="flex items-center gap-2">
            <span>Model:</span>
            <select
              aria-label="Calibration model selector"
              value={activeModel}
              onChange={(e) => setCalModel(e.target.value)}
              className="nx-focus min-h-[44px] rounded-lg px-2.5 py-1 nx-mono"
              style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-bg-1)" }}
            >
              {models.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-2">
            <span>Subgroup:</span>
            <select
              aria-label="Calibration subgroup selector"
              value={activeSubgroup}
              onChange={(e) => setCalSubgroup(e.target.value)}
              className="nx-focus min-h-[44px] rounded-lg px-2.5 py-1 nx-mono"
              style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-bg-1)" }}
            >
              {subgroups.map((sg) => (
                <option key={sg} value={sg}>{sg}</option>
              ))}
            </select>
          </label>
        </div>

        <div className="mb-3">
          <ReliabilityCurveSvg points={filteredRows} />
        </div>
        <DataTableToggle
          caption="Calibration bins"
          columns={[
            { key: "model", label: "Model" },
            { key: "subgroup", label: "Subgroup" },
            { key: "bin_mid", label: "Bin" },
            { key: "mean_pred", label: "Predicted" },
            { key: "observed_rate", label: "Observed" },
            { key: "n", label: "Support n" },
          ]}
          rows={filteredRows}
        />
      </WidgetCard>
    );
  }

  const isMock = bundle.manifest.is_mock;
  const kMin = bundle.manifest.tables[0]?.k_min ?? 50;
  return (
    <WidgetCard
      title="About NEXUS Boundaries & Attributions"
      question="What is verified data, what is synthetic mock data, and what constraints hold?"
      source={isMock ? "nexus/mock/bundle/manifest.json" : "/api/v1/health + manifest.json"}
    >
      <div className="space-y-2 text-xs leading-relaxed" style={{ color: "var(--nx-text-2)" }}>
        <p>
          Competition benchmark: Kaggle Playground Series S6E11 (CC BY 4.0) paired with external reference features (CC0).{" "}
          {isMock
            ? `Currently rendering gated synthetic mock aggregates (K_MIN = ${kMin}, ${bundle.manifest.tables.length} tables).`
            : `Currently rendering verified clean-room aggregate bundle v${bundle.manifest.bundle_version} (gate v${bundle.manifest.gate.version}, ${bundle.manifest.tables.length} SHA-256 verified tables, K_MIN = ${kMin}).`}
        </p>
        <p>
          Raw competition rows never cross into API responses or browser memory. Every empirical claim reflects
          observational patterns inside gated synthetic-data aggregates — association, not causation.
        </p>
      </div>
    </WidgetCard>
  );
}
