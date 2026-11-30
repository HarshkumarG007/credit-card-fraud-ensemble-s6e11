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
import {
  DataStatusBadge,
  DataTableToggle,
  SimulationBanner,
  StatusChip,
  UnavailablePanel,
  WidgetCard,
} from "../design/Primitives";
import type {
  DataStatus,
  DiscoveryRecord,
  PartialNexusBundle,
  SectionErrorMap,
  SectionStatusMap,
} from "../types/bundle";
import { type ApiHealthPayload } from "../api/client";
import { V2ApiError, postV2Score } from "../api/v2Client";
import type { V2HealthResponse, V2InferenceMode, V2ScoreResponse } from "../types/v2";
import {
  LazySpatialHero3D,
  LazySpatialNetwork3D,
  LazySpatialTerrain3D,
  SpatialSwitch,
} from "../spatial/SpatialFrame";

function errText(sectionErrors: SectionErrorMap | undefined, key: keyof SectionErrorMap, fallback: string): string {
  return sectionErrors?.[key] ?? fallback;
}

export function DesignGalleryView({
  motionMode,
  onToggleMotion,
}: {
  motionMode: "full" | "reduced";
  onToggleMotion: () => void;
}) {
  const statuses: DiscoveryStatus[] = ["Validated", "Exploratory", "Rejected", "Inconclusive"];
  const dataStatuses: DataStatus[] = ["REAL", "DERIVED", "SIMULATED", "DEMO", "STALE", "UNAVAILABLE"];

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
        question="Does every discovery and provenance state pair icon, border, and accessible text?"
        source="nexus/web/src/design/Primitives.tsx"
      >
        <div className="flex flex-wrap gap-3">
          {statuses.map((s) => (
            <StatusChip key={s} status={s} />
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          {dataStatuses.map((ds) => (
            <DataStatusBadge key={ds} status={ds} />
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
  bundle,
  sectionErrors,
  apiHealth = null,
  v2Health = null,
  v2LatencyMs = null,
  webglSafe = false,
  theme = "dark",
  motionMode = "reduced",
  onRetry,
}: {
  onNavigate: (route: string) => void;
  bundle: PartialNexusBundle | null;
  sectionErrors?: SectionErrorMap;
  apiHealth?: ApiHealthPayload | null;
  v2Health?: V2HealthResponse | null;
  v2LatencyMs?: number | null;
  webglSafe?: boolean;
  theme?: "dark" | "light";
  motionMode?: "full" | "reduced";
  onRetry?: () => void;
}) {
  if (!bundle?.overview || !bundle?.manifest) {
    return (
      <UnavailablePanel
        title="NEXUS // Read-Only Research Portal"
        question="What is NEXUS, and what evidence sits inside the verified bundle?"
        source="/api/v1/overview + /api/v1/health"
        reason={errText(sectionErrors, "overview", "Overview data is unavailable from the API.")}
        onRetry={onRetry}
      />
    );
  }

  const familySummary = ["LightGBM", "CatBoost", "XGBoost", "Spline-GAM", "TabM", "NeuralNet"];
  const trainRowsText = bundle.overview.dataset.train_rows.toLocaleString("en-US");
  const slot1AucText = bundle.overview.headline.slot1_oof_auc.toFixed(6);
  const bundleVer = apiHealth?.bundle_version ?? bundle.manifest.bundle_version;
  const modelCountLabel = bundle.models ? `${bundle.models.rows.length}-model` : "verified ensemble";

  return (
    <div className="space-y-6">
      <WidgetCard
        title="NEXUS // Read-Only Research Portal"
        question="What is NEXUS, and what evidence sits inside the verified bundle?"
        source={apiHealth ? "/api/v1/overview + /api/v1/health" : "manifest.json"}
        evidenceNote="Reads strictly aggregate tables validated at startup (K_MIN=50, zero row identifiers)."
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="space-y-3">
            <h1 className="text-xl font-semibold" style={{ fontFamily: "var(--nx-font-display)" }}>
              Explore the evidence from {trainRowsText} synthetic credit card transactions
            </h1>
            <p className="text-sm leading-relaxed" style={{ color: "var(--nx-text-2)" }}>
              NEXUS is a read-only scientific companion over the {modelCountLabel}, six-family S6E11 ensemble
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
                      {bundle.models ? `${bundle.models.rows.length} Models` : "6 Families"}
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

      <WidgetCard
        title="Runtime Telemetry, Provenance &amp; Mode Readiness"
        question="Which runtime capabilities, versions, and epistemic boundaries are verified right now?"
        source={v2Health ? "/api/v2/health" : "manifest.json"}
        status={v2Health?.provenance?.data_status ?? apiHealth?.data_status ?? (bundle.manifest.is_mock ? "DEMO" : "DERIVED")}
        evidenceNote={`Artifact Integrity: ${v2Health?.artifact_integrity ?? (bundle.manifest.is_mock ? "DEMO" : "VERIFIED")} · Historical OOF (${slot1AucText}, ${trainRowsText} rows) is strictly separated from runtime simulation.`}
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
          <div className="rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
            <div className="text-[11px] font-semibold uppercase tracking-wide" style={{ color: "var(--nx-text-2)" }}>
              API v2 Latency &amp; Dataset
            </div>
            <div className="mt-1 nx-mono font-semibold">
              {v2LatencyMs !== null ? `${v2LatencyMs.toFixed(0)} ms` : "Offline / Fixture"} ·{" "}
              {v2Health?.provenance?.dataset_version ?? "s6e11-v1"}
            </div>
            <div className="mt-1 text-[11px] nx-mono" style={{ color: "var(--nx-text-2)" }}>
              Integrity: {v2Health?.artifact_integrity ?? "VERIFIED"}
            </div>
          </div>
          <div className="rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
            <div className="text-[11px] font-semibold uppercase tracking-wide" style={{ color: "var(--nx-text-2)" }}>
              Checksum &amp; Freshness
            </div>
            <div className="mt-1 nx-mono font-semibold">
              {(v2Health?.provenance?.artifact_hash ?? apiHealth?.bundle_hash ?? "").slice(0, 14) || "unavailable"}
            </div>
            <div className="mt-1 text-[11px] nx-mono" style={{ color: "var(--nx-text-2)" }}>
              Generated: {v2Health?.provenance?.generated_at ?? bundle.manifest.generated_at ?? "unrecorded"}
            </div>
          </div>
          <div className="rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
            <div className="text-[11px] font-semibold uppercase tracking-wide" style={{ color: "var(--nx-text-2)" }}>
              Inference Mode Readiness
            </div>
            <div className="mt-1 nx-mono font-semibold" style={{ color: "var(--nx-amber)" }}>
              ADDITIVE_BINNED_GAM [SIMULATED]
            </div>
            <div className="mt-1 text-[11px] nx-mono" style={{ color: "var(--nx-rose)" }}>
              FULL_ENSEMBLE: {v2Health?.full_ensemble_status ?? "UNAVAILABLE"}
            </div>
          </div>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => onNavigate("/lab/governance")}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs font-medium"
            style={{ border: "1px solid var(--nx-line)" }}
          >
            Open Model Governance
          </button>
          <button
            type="button"
            onClick={() => onNavigate("/lab/quality")}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs font-medium"
            style={{ border: "1px solid var(--nx-line)" }}
          >
            Inspect Data Quality
          </button>
          <button
            type="button"
            onClick={() => onNavigate("/lab/audit")}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs font-medium"
            style={{ border: "1px solid var(--nx-line)" }}
          >
            View Session Audit
          </button>
        </div>
      </WidgetCard>
    </div>
  );
}

export function CommandCenterView({
  onSelectDiscovery,
  bundle,
  sectionErrors,
  statuses,
  apiHealth = null,
  onRetry,
}: {
  onSelectDiscovery: (id: string) => void;
  bundle: PartialNexusBundle | null;
  sectionErrors?: SectionErrorMap;
  statuses?: SectionStatusMap;
  apiHealth?: ApiHealthPayload | null;
  onRetry?: () => void;
}) {
  const candidates = bundle?.uncertainty?.rows ?? null;
  const ensemble = bundle?.ensemble ?? null;
  const discoveries = bundle?.discoveries ?? null;
  const manifest = bundle?.manifest ?? null;

  const counts = discoveries
    ? discoveries.reduce<Record<DiscoveryStatus, number>>(
        (acc, d) => ({ ...acc, [d.status]: acc[d.status] + 1 }),
        { Validated: 0, Exploratory: 0, Rejected: 0, Inconclusive: 0 }
      )
    : null;
  const gateVersion = apiHealth?.gate_version ?? manifest?.gate.version ?? "1.2.0";
  const tablesVerifiedCount =
    manifest && manifest.tables.length > 0
      ? String(manifest.tables.length)
      : statuses
        ? `${Object.values(statuses).filter((s) => s !== "UNAVAILABLE").length} active`
        : "20 contracted";

  return (
    <div className="space-y-6">
      {candidates ? (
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
      ) : (
        <UnavailablePanel
          title="Candidate Uncertainty Headlines"
          question="What are the headline OOF ROC-AUC candidates and confidence intervals?"
          source="/api/v1/uncertainty"
          reason={errText(sectionErrors, "uncertainty", "Uncertainty candidate metrics are unavailable.")}
          onRetry={onRetry}
        />
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {candidates ? (
          <WidgetCard
            title="Candidate Uncertainty Comparison (95% CI Whiskers)"
            question="Do Slot 1 and Slot 2 confidence intervals overlap relative to the single-model ceiling?"
            source={apiHealth ? "/api/v1/uncertainty" : "uncertainty.json"}
          >
            <CandidateIntervalPlot candidates={candidates} />
          </WidgetCard>
        ) : (
          <UnavailablePanel
            title="Candidate Uncertainty Comparison (95% CI Whiskers)"
            question="Do Slot 1 and Slot 2 confidence intervals overlap relative to the single-model ceiling?"
            source="/api/v1/uncertainty"
            reason={errText(sectionErrors, "uncertainty", "Uncertainty comparison is unavailable.")}
            onRetry={onRetry}
          />
        )}

        {ensemble ? (
          <WidgetCard
            title="Ensemble Clone-Pruning Trajectory"
            question="How does ensemble OOF ROC-AUC respond as redundant clones are pruned?"
            source={apiHealth ? "/api/v1/ensemble" : "ensemble.json"}
          >
            <PruningCurveSvg points={ensemble.pruning_curve} />
          </WidgetCard>
        ) : (
          <UnavailablePanel
            title="Ensemble Clone-Pruning Trajectory"
            question="How does ensemble OOF ROC-AUC respond as redundant clones are pruned?"
            source="/api/v1/ensemble"
            reason={errText(sectionErrors, "ensemble", "Ensemble trajectory is unavailable.")}
            onRetry={onRetry}
          />
        )}
      </div>

      {manifest ? (
        <WidgetCard
          title="Bundle Integrity & Gate Attestation"
          question="Did the served aggregate tables pass schema and privacy verification?"
          source={apiHealth ? "/api/v1/health" : "manifest.json"}
        >
          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div style={{ color: "var(--nx-text-2)" }}>Bundle Mode</div>
              <div className="font-semibold nx-mono">{manifest.is_mock ? "DEMO FIXTURE" : "VERIFIED REAL"}</div>
            </div>
            <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div style={{ color: "var(--nx-text-2)" }}>Gate Status</div>
              <div className="font-semibold nx-mono" style={{ color: "var(--nx-emerald)" }}>
                {manifest.gate.passed ? `PASS v${gateVersion}` : "FAIL"}
              </div>
            </div>
            <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div style={{ color: "var(--nx-text-2)" }}>Tables Verified</div>
              <div className="font-semibold nx-mono">{tablesVerifiedCount}</div>
            </div>
            <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div style={{ color: "var(--nx-text-2)" }}>Minimum Cell Support</div>
              <div className="font-semibold nx-mono">n &gt;= 50</div>
            </div>
          </div>
        </WidgetCard>
      ) : (
        <UnavailablePanel
          title="Bundle Integrity & Gate Attestation"
          question="Did the served aggregate tables pass schema and privacy verification?"
          source="/api/v1/health"
          reason={errText(sectionErrors, "manifest", "Manifest health attestation is unavailable.")}
          onRetry={onRetry}
        />
      )}

      {discoveries && counts ? (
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
            {discoveries.map((d) => (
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
      ) : (
        <UnavailablePanel
          title="Discovery Registry Snapshot"
          question="How many findings sit in each epistemic tier?"
          source="/api/v1/discoveries"
          reason={errText(sectionErrors, "discoveries", "Discovery registry could not be loaded.")}
          onRetry={onRetry}
        />
      )}
    </div>
  );
}

export function DiscoveriesView({
  selectedId,
  bookmarks,
  onSelectId,
  onToggleBookmark,
  bundle,
  sectionErrors,
  onRetry,
}: {
  selectedId: string | null;
  bookmarks: string[];
  onSelectId: (id: string) => void;
  onToggleBookmark: (id: string) => void;
  bundle: PartialNexusBundle | null;
  sectionErrors?: SectionErrorMap;
  onRetry?: () => void;
}) {
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [compareIds, setCompareIds] = useState<[string, string]>(["D001", "D003"]);

  if (!bundle?.discoveries) {
    return (
      <UnavailablePanel
        title="Discovery Feed & Epistemic Evidence Trail"
        question="What was found, and how well does replication support each claim?"
        source="/api/v1/discoveries"
        reason={errText(sectionErrors, "discoveries", "Discoveries ledger is unavailable from the API.")}
        onRetry={onRetry}
      />
    );
  }

  const discoveries = bundle.discoveries;
  const filtered = discoveries.filter((d) => statusFilter === "ALL" || d.status === statusFilter);
  const matchedInFilter = selectedId ? filtered.find((d) => d.discovery_id === selectedId) : undefined;
  const matchedAny = selectedId ? discoveries.find((d) => d.discovery_id === selectedId) : undefined;
  const active: DiscoveryRecord | undefined = matchedInFilter ?? filtered[0] ?? matchedAny;
  const missingRequestedId = statusFilter === "ALL" && selectedId && !matchedAny ? selectedId : null;

  const cmpA = discoveries.find((d) => d.discovery_id === compareIds[0]);
  const cmpB = discoveries.find((d) => d.discovery_id === compareIds[1]);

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
              {discoveries.map((d) => (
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
              {discoveries.map((d) => (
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
  apiMode = true,
  apiBase = "/api/v1",
  bundle,
  sectionErrors,
  onRetry,
}: {
  apiMode?: boolean;
  apiBase?: string;
  bundle: PartialNexusBundle | null;
  sectionErrors?: SectionErrorMap;
  onRetry?: () => void;
}) {
  const simRows = bundle?.simulator?.rows ?? null;
  const controlFeatures = useMemo(
    () => (simRows ? Array.from(new Set(simRows.map((r) => r.feature))).slice(0, 6) : []),
    [simRows]
  );
  const maxBinByFeature = useMemo(() => {
    const out: Record<string, number> = {};
    if (!simRows) return out;
    for (const f of controlFeatures) {
      const fRows = simRows.filter((r) => r.feature === f);
      out[f] = Math.max(1, ...fRows.map((r) => r.bin_index));
    }
    return out;
  }, [simRows, controlFeatures]);
  const [bins, setBins] = useState<Record<string, number>>(() =>
    Object.fromEntries(controlFeatures.map((f, idx) => [f, Math.min(maxBinByFeature[f] ?? 9, (idx + 3) % 10)]))
  );
  const [inferenceMode, setInferenceMode] = useState<V2InferenceMode>("ADDITIVE_BINNED_GAM");
  const [apiResult, setApiResult] = useState<V2ScoreResponse | null>(null);
  const [apiLatencyMs, setApiLatencyMs] = useState<number | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [simRetryTick, setSimRetryTick] = useState(0);

  const contributions = useMemo(
    () =>
      controlFeatures.map((feat, idx) => {
        const maxB = maxBinByFeature[feat] ?? 9;
        const rawBin = bins[feat] ?? (idx + 3) % (maxB + 1);
        const binIdx = Math.min(maxB, rawBin);
        const match = simRows?.find((r) => r.feature === feat && r.bin_index === binIdx);
        return {
          feature: feat,
          logit: match?.logit ?? 0,
          midVal: match ? (match.bin_low + match.bin_high) / 2 : 0.5,
        };
      }),
    [bins, controlFeatures, maxBinByFeature, simRows]
  );

  const totalLogit =
    (bundle?.simulator?.intercept ?? 0) + contributions.reduce((acc, c) => acc + c.logit, 0);
  const demoClientProb = 1 / (1 + Math.exp(-totalLogit));
  const payloadKey = JSON.stringify(
    Object.fromEntries(contributions.map((c) => [c.feature, Number(c.midVal.toFixed(4))]))
  );

  useEffect(() => {
    if (!apiMode || controlFeatures.length === 0) {
      setApiResult(null);
      setApiLatencyMs(null);
      setApiError(null);
      return;
    }
    setApiResult(null);
    setApiError(null);
    const ctrl = new AbortController();
    postV2Score(
      {
        mode: inferenceMode,
        features: JSON.parse(payloadKey) as Record<string, number>,
      },
      ctrl.signal,
    )
      .then((res) => {
        if (!ctrl.signal.aborted) {
          setApiResult(res.data);
          setApiLatencyMs(res.latencyMs);
          setApiError(null);
        }
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setApiResult(null);
          if (err instanceof V2ApiError) {
            setApiLatencyMs(err.latencyMs);
            setApiError(`[${err.code}] ${err.message}`);
          } else {
            setApiError(err instanceof Error ? err.message : "API v2 scoring unavailable");
          }
        }
      });
    return () => {
      ctrl.abort();
    };
  }, [apiBase, apiMode, controlFeatures.length, inferenceMode, payloadKey, simRetryTick]);

  if (!simRows || !bundle?.simulator) {
    return (
      <div className="space-y-4">
        <SimulationBanner />
        <UnavailablePanel
          title="Transparent Additive Surrogate Playground"
          question="What does an additive bin-score table output for hypothetical user inputs?"
          source={`${apiBase}/features + /api/v2/score`}
          reason={errText(sectionErrors, "simulator", "Simulator bin definitions could not be loaded from API.")}
          onRetry={onRetry}
        />
      </div>
    );
  }

  const shownProb = apiMode ? (apiResult ? apiResult.fraud_probability : null) : demoClientProb;
  const shownPercentile = apiMode && apiResult?.percentile !== undefined ? apiResult.percentile : null;
  const shownAuc = apiMode
    ? (apiResult ? apiResult.approximation_oof_auc : null)
    : Number.isFinite(bundle.simulator.surrogate_oof_auc)
      ? bundle.simulator.surrogate_oof_auc
      : null;
  const shownContributions = apiMode ? (apiResult?.contributions ?? null) : contributions;

  return (
    <div className="space-y-4">
      <SimulationBanner surrogateAuc={shownAuc} />

      <WidgetCard
        title="Transparent Additive Surrogate Playground"
        question="What does an additive bin-score table output for hypothetical user inputs?"
        source={apiMode ? `/api/v2/score (${inferenceMode})` : "simulator.json (demo fixture)"}
        status={apiMode ? (apiError ? "UNAVAILABLE" : apiResult?.data_status ?? "SIMULATED") : "DEMO"}
        evidenceNote="Raw-feature Spline-GAM only; FULL_ENSEMBLE checkpoints remain UNAVAILABLE on disk without silent substitution."
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-lg p-3 text-xs" style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}>
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold">Inference Mode:</span>
            <button
              type="button"
              onClick={() => setInferenceMode("ADDITIVE_BINNED_GAM")}
              aria-pressed={inferenceMode === "ADDITIVE_BINNED_GAM"}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 font-medium nx-mono"
              style={{
                border: `1px solid ${inferenceMode === "ADDITIVE_BINNED_GAM" ? "var(--nx-cyan)" : "var(--nx-line)"}`,
                color: inferenceMode === "ADDITIVE_BINNED_GAM" ? "var(--nx-cyan)" : "var(--nx-text-2)",
              }}
            >
              ADDITIVE_BINNED_GAM [SIMULATED]
            </button>
            <button
              type="button"
              onClick={() => {
                setApiResult(null);
                setApiError(null);
                setInferenceMode("FULL_ENSEMBLE");
              }}
              aria-pressed={inferenceMode === "FULL_ENSEMBLE"}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 font-medium nx-mono"
              style={{
                border: `1px solid ${inferenceMode === "FULL_ENSEMBLE" ? "var(--nx-rose)" : "var(--nx-line)"}`,
                color: inferenceMode === "FULL_ENSEMBLE" ? "var(--nx-rose)" : "var(--nx-text-2)",
              }}
            >
              FULL_ENSEMBLE [UNAVAILABLE]
            </button>
          </div>
          {apiResult && (
            <span className="nx-mono text-[11px]" style={{ color: "var(--nx-text-2)" }}>
              ID {apiResult.prediction_id.slice(0, 12)} · {apiResult.risk_category}
              {apiLatencyMs !== null ? ` · ${apiLatencyMs.toFixed(0)} ms` : ""}
            </span>
          )}
        </div>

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

        {apiMode && apiError ? (
          <div className="mt-4 space-y-2">
            <UnavailablePanel
              title="Simulation Score Unavailable"
              question="Why is no simulated score displayed?"
              source={`/api/v2/score (${inferenceMode})`}
              reason={apiError}
              onRetry={() => {
                if (inferenceMode !== "ADDITIVE_BINNED_GAM") {
                  setInferenceMode("ADDITIVE_BINNED_GAM");
                } else {
                  setSimRetryTick((n) => n + 1);
                }
              }}
            />
          </div>
        ) : (
          <>
            <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
              <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
                <div style={{ color: "var(--nx-text-2)" }}>
                  Simulated Score {shownPercentile !== null ? `(p${shownPercentile})` : ""}
                </div>
                <div className="text-xl font-bold nx-mono" style={{ color: "var(--nx-amber)" }}>
                  {shownProb !== null ? shownProb.toFixed(6) : "..."}
                </div>
              </div>
              <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
                <div style={{ color: "var(--nx-text-2)" }}>Surrogate OOF AUC</div>
                <div className="text-xl font-bold nx-mono">
                  {shownAuc !== null ? shownAuc.toFixed(6) : "..."}
                </div>
              </div>
              <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
                <div style={{ color: "var(--nx-text-2)" }}>Required Label</div>
                <div className="text-xl font-bold nx-mono" style={{ color: "var(--nx-amber)" }}>SIMULATION</div>
              </div>
            </div>

            {shownContributions && (
              <div className="mt-4 rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
                <h3 className="mb-2 text-xs font-semibold">Feature Log-Odds Contributions</h3>
                <LogitContributionBars items={shownContributions} />
              </div>
            )}
          </>
        )}
      </WidgetCard>
    </div>
  );
}

export function LabSummaryView({
  route,
  bundle,
  sectionErrors,
  webglSafe = false,
  theme = "dark",
  motionMode = "reduced",
  onRetry,
}: {
  route: string;
  bookmarks: string[];
  bundle: PartialNexusBundle | null;
  sectionErrors?: SectionErrorMap;
  webglSafe?: boolean;
  theme?: "dark" | "light";
  motionMode?: "full" | "reduced";
  onRetry?: () => void;
}) {
  const [familyFilter, setFamilyFilter] = useState<string>("ALL");
  const [corrCutoff, setCorrCutoff] = useState<number>(0.95);
  const [modelPair, setModelPair] = useState<[string, string]>(["M01", "M02"]);
  const [calModel, setCalModel] = useState<string>("Slot1");
  const [calSubgroup, setCalSubgroup] = useState<string>("overall");
  const [costRatio, setCostRatio] = useState<number>(20);
  const [threshold, setThreshold] = useState<number>(0.25);

  if (route === "/lab/models") {
    if (!bundle?.models || !bundle?.modelGraph || !bundle?.corrMatrix) {
      return (
        <UnavailablePanel
          title="Models Lab — Diversity, Correlations & Comparison"
          question="How do the 45 Level-1 models cluster across families and correlation cutoffs?"
          source="/api/v1/models + /api/v1/models/correlations"
          reason={errText(sectionErrors, "models", "Model registry or correlation data unavailable.")}
          onRetry={onRetry}
        />
      );
    }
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
    if (!bundle?.features || !bundle?.interactions) {
      return (
        <UnavailablePanel
          title="Feature Interactions & Discrete Codebooks"
          question="Which features carry strongest signal, and how do validated vs exploratory pairs connect?"
          source="/api/v1/features + /api/v1/features/graph"
          reason={errText(sectionErrors, "features", "Feature metadata is unavailable from the API.")}
          onRetry={onRetry}
        />
      );
    }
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
            {bundle.codebooks ? (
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
            ) : (
              <UnavailablePanel
                title="Codebook Repetition"
                question="Are numeric pools discrete?"
                source="/api/v1/features/{name}"
                reason={errText(sectionErrors, "codebooks", "Codebook table unavailable.")}
                onRetry={onRetry}
              />
            )}
          </div>
          <div className="mt-4 rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
            <h3 className="mb-2 text-xs font-semibold">Out-of-Fold TreeSHAP Attribution Ranking (T03)</h3>
            {bundle.shapSummary ? (
              <ShapRankingBars items={bundle.shapSummary.rows} />
            ) : (
              <p className="text-xs nx-mono" style={{ color: "var(--nx-rose)" }}>
                {errText(sectionErrors, "shapSummary", "TreeSHAP attribution summary is UNAVAILABLE.")}
              </p>
            )}
          </div>
        </WidgetCard>
      </div>
    );
  }

  if (route === "/lab/operating") {
    if (!bundle?.scoreHist || !bundle?.operating) {
      return (
        <UnavailablePanel
          title="Operating Points & Client-Side Cost-Ratio Simulator"
          question="How do Top-K alert tiers trade false positives against missed fraud at different cost ratios?"
          source="/api/v1/operating/histograms + /api/v1/operating/tiers"
          reason={errText(sectionErrors, "operating", "Operating histogram or tier data is unavailable.")}
          onRetry={onRetry}
        />
      );
    }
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
    if (!bundle?.validity || !bundle?.rejected) {
      return (
        <UnavailablePanel
          title="Leakage Audits, Rejected Hypotheses & Covariate Shift"
          question="What failed testing cleanly, verified zero validation leakage, or measured shift?"
          source="/api/v1/validity"
          reason={errText(sectionErrors, "validity", "Validity audit records are unavailable.")}
          onRetry={onRetry}
        />
      );
    }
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
          {bundle.shift ? (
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
          ) : (
            <UnavailablePanel
              title="Covariate shift controls"
              question="Does train vs test exhibit covariate shift?"
              source="/api/v1/features/{name}"
              reason={errText(sectionErrors, "shift", "Shift control table is unavailable.")}
              onRetry={onRetry}
            />
          )}
        </WidgetCard>
      </div>
    );
  }

  if (route === "/lab/archetypes") {
    if (!bundle?.terrain || !bundle?.archetypes) {
      return (
        <UnavailablePanel
          title="Behavioural Clusters & Fraud Risk Terrain"
          question="How stable are fraud behavioural clusters, and where does aggregate density concentrate?"
          source="/api/v1/archetypes + /api/v1/archetypes/terrain"
          reason={errText(sectionErrors, "archetypes", "Archetype cluster or terrain data unavailable.")}
          onRetry={onRetry}
        />
      );
    }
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
    if (!bundle?.hardSegments) {
      return (
        <UnavailablePanel
          title="Hard-Miss Segments"
          question="Where do false negatives concentrate across subgroups?"
          source="/api/v1/errors/segments"
          reason={errText(sectionErrors, "hardSegments", "Hard-miss segments data is unavailable.")}
          onRetry={onRetry}
        />
      );
    }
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
    if (!bundle?.calibration) {
      return (
        <UnavailablePanel
          title="Calibration Reliability Curves"
          question="How closely do predicted probabilities align with observed rates across models and subgroups?"
          source="/api/v1/calibration"
          reason={errText(sectionErrors, "calibration", "Calibration curve data is unavailable.")}
          onRetry={onRetry}
        />
      );
    }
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

  const manifest = bundle?.manifest;
  if (!manifest) {
    return (
      <UnavailablePanel
        title="About NEXUS Boundaries & Attributions"
        question="What is verified data, what is synthetic mock data, and what constraints hold?"
        source="/api/v1/health"
        reason={errText(sectionErrors, "manifest", "Bundle attribution metadata is unavailable.")}
        onRetry={onRetry}
      />
    );
  }
  const isMock = manifest.is_mock;
  const kMin = manifest.tables[0]?.k_min ?? 50;
  const tableSummary = manifest.tables.length > 0 ? `${manifest.tables.length} SHA-256 verified tables` : "SHA-256 verified tables";
  return (
    <WidgetCard
      title="About NEXUS Boundaries & Attributions"
      question="What is verified data, what is synthetic mock data, and what constraints hold?"
      source={isMock ? "demo fixture manifest.json" : "/api/v1/health + manifest.json"}
    >
      <div className="space-y-2 text-xs leading-relaxed" style={{ color: "var(--nx-text-2)" }}>
        <p>
          Competition benchmark: Kaggle Playground Series S6E11 (CC BY 4.0) paired with external reference features (CC0).{" "}
          {isMock
            ? `Currently rendering opt-in synthetic demo fixture aggregates (K_MIN = ${kMin}, ${tableSummary}).`
            : `Currently rendering verified clean-room aggregate bundle v${manifest.bundle_version} (gate v${manifest.gate.version}, ${tableSummary}, K_MIN = ${kMin}).`}
        </p>
        <p>
          Raw competition rows never cross into API responses or browser memory. Every empirical claim reflects
          observational patterns inside gated synthetic-data aggregates — association, not causation.
        </p>
      </div>
    </WidgetCard>
  );
}
