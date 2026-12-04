import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fetchV2AuditPredictions,
  fetchV2DataQuality,
  fetchV2ModelCards,
  fetchV2Provenance,
  fetchV2Verification,
  validateV2Batch,
} from "../api/v2Client";
import { Phase4VerificationPanel } from "../components/Phase4VerificationPanel";
import { DataStatusBadge, UnavailablePanel, WidgetCard } from "../design/Primitives";
import type {
  V2AuditPredictionsResponse,
  V2DataQualityResponse,
  V2DataQualityValidateResponse,
  V2ModelCard,
  V2ModelCardsResponse,
  V2ProvenanceResponse,
  V2VerificationResponse,
} from "../types/v2";

function formatMetric(value: number | null, digits = 6): string {
  return value === null ? "unrecorded" : value.toFixed(digits);
}

export function GovernanceView({
  apiMode,
}: {
  apiMode: boolean;
}) {
  const [subTab, setSubTab] = useState<"cards" | "verification">("cards");
  const [cardsData, setCardsData] = useState<V2ModelCardsResponse | null>(null);
  const [provData, setProvData] = useState<V2ProvenanceResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const [verData, setVerData] = useState<V2VerificationResponse | null>(null);
  const [verLatencyMs, setVerLatencyMs] = useState<number | null>(null);
  const [verLoading, setVerLoading] = useState(false);
  const [verError, setVerError] = useState<string | null>(null);

  const loadGovernance = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const [cardsRes, provRes] = await Promise.all([
        fetchV2ModelCards(signal),
        fetchV2Provenance(signal),
      ]);
      if (signal?.aborted) return;
      setCardsData(cardsRes.data);
      setProvData(provRes.data);
      setLatencyMs(Math.round(Math.max(cardsRes.latencyMs, provRes.latencyMs) * 100) / 100);
      if (cardsRes.data.cards.length > 0) {
        setSelectedId((prev) => prev ?? cardsRes.data.cards[0].model_id);
      }
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : "Failed to load model governance cards.");
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  const loadVerification = useCallback(async (signal?: AbortSignal) => {
    setVerLoading(true);
    setVerError(null);
    try {
      const res = await fetchV2Verification(signal);
      if (signal?.aborted) return;
      setVerData(res.data);
      setVerLatencyMs(res.latencyMs);
    } catch (err) {
      if (signal?.aborted) return;
      setVerError(err instanceof Error ? err.message : "Failed to load Phase 4 verification report.");
    } finally {
      if (!signal?.aborted) setVerLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!apiMode) return;
    const ctrl = new AbortController();
    void loadGovernance(ctrl.signal);
    return () => ctrl.abort();
  }, [apiMode, loadGovernance]);

  useEffect(() => {
    if (!apiMode || subTab !== "verification" || verData) return;
    const ctrl = new AbortController();
    void loadVerification(ctrl.signal);
    return () => ctrl.abort();
  }, [apiMode, subTab, verData, loadVerification]);

  const activeCard: V2ModelCard | null = useMemo(() => {
    if (!cardsData?.cards.length) return null;
    return cardsData.cards.find((c) => c.model_id === selectedId) ?? cardsData.cards[0];
  }, [cardsData, selectedId]);

  if (!apiMode) {
    return (
      <UnavailablePanel
        title="Model Governance Center Unavailable in Fixture Mode"
        question="Why are runtime model governance cards unavailable?"
        source="/api/v2/governance/model-cards"
        reason="Governance registry telemetry requires an active API server connection."
      />
    );
  }

  const subTabBar = (
    <div className="flex flex-wrap gap-2">
      <button
        type="button"
        onClick={() => setSubTab("cards")}
        aria-pressed={subTab === "cards"}
        className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs font-semibold transition"
        style={{
          border: `1px solid ${subTab === "cards" ? "var(--nx-cyan)" : "var(--nx-line)"}`,
          backgroundColor: subTab === "cards" ? "var(--nx-glass)" : "transparent",
          color: subTab === "cards" ? "var(--nx-cyan)" : "var(--nx-text-2)",
        }}
      >
        Model Cards
      </button>
      <button
        type="button"
        onClick={() => setSubTab("verification")}
        aria-pressed={subTab === "verification"}
        className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs font-semibold transition"
        style={{
          border: `1px solid ${subTab === "verification" ? "var(--nx-cyan)" : "var(--nx-line)"}`,
          backgroundColor: subTab === "verification" ? "var(--nx-glass)" : "transparent",
          color: subTab === "verification" ? "var(--nx-cyan)" : "var(--nx-text-2)",
        }}
      >
        Phase 4 Audit &amp; Benchmarks
      </button>
    </div>
  );

  if (subTab === "verification") {
    return (
      <div className="space-y-4">
        {subTabBar}
        <Phase4VerificationPanel
          data={verData}
          loading={verLoading}
          error={verError}
          latencyMs={verLatencyMs}
          onReload={() => void loadVerification()}
        />
      </div>
    );
  }

  if (error) {
    return (
      <div className="space-y-4">
        {subTabBar}
        <UnavailablePanel
          title="Model Governance Cards Unavailable"
          question="Which model lineage, fold metrics, and runtime checkpoint capabilities are verified?"
          source="/api/v2/governance/model-cards"
          reason={error}
          onRetry={() => void loadGovernance()}
        />
      </div>
    );
  }

  if (loading && !cardsData) {
    return (
      <div className="space-y-4">
        {subTabBar}
        <WidgetCard
          title="Model Governance Center"
          question="Loading verified model cards and runtime capability readiness..."
          source="/api/v2/governance/model-cards"
        >
          <p className="text-xs nx-mono" style={{ color: "var(--nx-text-2)" }}>
            Fetching model cards and artifact registry provenance...
          </p>
        </WidgetCard>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {subTabBar}
      <WidgetCard
        title="Model Governance Center"
        question="Which models are historical OOF benchmarks versus executable runtime modes, and what are their limitations?"
        source="/api/v2/governance/model-cards + /api/v2/provenance"
        status={cardsData?.provenance?.data_status ?? "DERIVED"}
        evidenceNote={`Cards: ${cardsData?.total_cards ?? 0} · Historical-only: ${cardsData?.historical_only_models ?? 0} · Executable modes: ${cardsData?.live_executable_modes.join(", ") || "none"} · Integrity: ${provData?.artifact_integrity ?? "UNKNOWN"}`}
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            {provData && <DataStatusBadge status={provData.provenance.data_status} />}
            <span className="nx-mono" style={{ color: "var(--nx-text-2)" }}>
              Dataset {cardsData?.provenance?.dataset_version ?? "s6e11-v1"} ·{" "}
              {latencyMs !== null ? `${latencyMs.toFixed(0)} ms` : "pending"}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void loadGovernance()}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 font-medium"
            style={{ border: "1px solid var(--nx-line)" }}
          >
            Refresh Model Cards
          </button>
        </div>

        {cardsData && (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="min-w-0 space-y-2 lg:col-span-5">
              {cardsData.cards.map((card) => {
                const selected = activeCard?.model_id === card.model_id;
                return (
                  <button
                    key={card.model_id}
                    type="button"
                    onClick={() => setSelectedId(card.model_id)}
                    className="nx-focus min-h-[44px] w-full rounded-xl p-3 text-left transition"
                    style={{
                      border: `1px solid ${selected ? "var(--nx-cyan)" : "var(--nx-line)"}`,
                      backgroundColor: selected ? "var(--nx-glass)" : "transparent",
                    }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="min-w-0 text-xs font-semibold break-words [overflow-wrap:anywhere]">{card.display_name}</span>
                      <DataStatusBadge status={card.data_status} />
                    </div>
                    <div className="mt-1 flex flex-wrap gap-2 text-[11px] nx-mono break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-text-2)" }}>
                      <span>{card.family}</span>
                      <span>· AUC {formatMetric(card.oof_roc_auc, 6)}</span>
                      <span>· {card.checkpoint_availability}</span>
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="min-w-0 lg:col-span-7">
              {activeCard && (
                <div className="min-w-0 rounded-xl p-4 space-y-3" style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}>
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <h2 className="text-base font-semibold break-words [overflow-wrap:anywhere]" style={{ fontFamily: "var(--nx-font-display)" }}>
                        {activeCard.display_name}
                      </h2>
                      <p className="text-xs nx-mono break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-text-2)" }}>
                        {activeCard.model_id} · v{activeCard.model_version} · {activeCard.dataset_version}
                      </p>
                    </div>
                    <DataStatusBadge status={activeCard.data_status} />
                  </div>

                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-xs">
                    <div className="min-w-0 rounded-lg p-2.5" style={{ border: "1px solid var(--nx-line)" }}>
                      <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>OOF ROC-AUC</div>
                      <div className="nx-mono mt-0.5 font-semibold break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-cyan)" }}>
                        {formatMetric(activeCard.oof_roc_auc, 6)}
                      </div>
                    </div>
                    <div className="min-w-0 rounded-lg p-2.5" style={{ border: "1px solid var(--nx-line)" }}>
                      <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>OOF PR-AUC</div>
                      <div className="nx-mono mt-0.5 font-semibold break-words [overflow-wrap:anywhere]">
                        {formatMetric(activeCard.oof_pr_auc, 6)}
                      </div>
                    </div>
                    <div className="min-w-0 rounded-lg p-2.5" style={{ border: "1px solid var(--nx-line)" }}>
                      <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>OOF LogLoss</div>
                      <div className="nx-mono mt-0.5 font-semibold break-words [overflow-wrap:anywhere]">
                        {formatMetric(activeCard.oof_logloss, 6)}
                      </div>
                    </div>
                    <div className="min-w-0 rounded-lg p-2.5" style={{ border: "1px solid var(--nx-line)" }}>
                      <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>Approval</div>
                      <div className="nx-mono mt-0.5 font-semibold break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-amber)" }}>
                        {activeCard.approval_status}
                      </div>
                    </div>
                  </div>

                  <div className="min-w-0 space-y-1 text-xs break-words [overflow-wrap:anywhere]">
                    <p><strong>Methodology:</strong> {activeCard.training_methodology}</p>
                    <p><strong>Metrics Source:</strong> <span className="nx-mono break-words [overflow-wrap:anywhere]">{activeCard.metrics_source}</span></p>
                    <p><strong>Checkpoint State:</strong> <span className="nx-mono break-words [overflow-wrap:anywhere]">{activeCard.checkpoint_availability}</span></p>
                    <p><strong>Reproducibility:</strong> <span className="nx-mono break-words [overflow-wrap:anywhere]">{activeCard.reproducibility_status}</span></p>
                  </div>

                  {activeCard.fold_roc_aucs && activeCard.fold_roc_aucs.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 text-[11px] nx-mono">
                      {activeCard.fold_roc_aucs.map((v, idx) => (
                        <span key={idx} className="rounded px-2 py-0.5" style={{ border: "1px solid var(--nx-line)" }}>
                          F{idx + 1}: {v.toFixed(6)}
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="min-w-0 text-xs break-words [overflow-wrap:anywhere]">
                    <div className="font-semibold mb-1" style={{ color: "var(--nx-amber)" }}>
                      Known Blind Spots &amp; Limitations
                    </div>
                    <ul className="list-disc pl-5 space-y-1" style={{ color: "var(--nx-text-2)" }}>
                      {activeCard.limitations.map((lim, idx) => (
                        <li key={idx}>{lim}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </WidgetCard>
    </div>
  );
}

function buildDefaultBatchSample(quality: V2DataQualityResponse | null): string {
  const refFeats = Array.isArray(quality?.feature_coverage?.reference_features)
    ? (quality?.feature_coverage?.reference_features as string[]).slice(0, 4)
    : [];
  if (refFeats.length === 0) {
    return JSON.stringify(
      [
        { TransactionAmt: 145.5, card1_count: 2 },
        { TransactionAmt: 1850.0, card1_count: 14 },
      ],
      null,
      2,
    );
  }
  const rowA = Object.fromEntries(refFeats.map((f, i) => [f, Number((1.5 + i * 2.25).toFixed(2))]));
  const rowB = Object.fromEntries(refFeats.map((f, i) => [f, Number((4.0 + i * 6.5).toFixed(2))]));
  return JSON.stringify([rowA, rowB], null, 2);
}

export function QualityView({
  apiMode,
}: {
  apiMode: boolean;
}) {
  const [qualityData, setQualityData] = useState<V2DataQualityResponse | null>(null);
  const [provData, setProvData] = useState<V2ProvenanceResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [batchJson, setBatchJson] = useState<string>(() => buildDefaultBatchSample(null));
  const batchEditedRef = useRef(false);
  const [batchResult, setBatchResult] = useState<V2DataQualityValidateResponse | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);

  const loadQuality = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const [qRes, pRes] = await Promise.all([
        fetchV2DataQuality(signal),
        fetchV2Provenance(signal),
      ]);
      if (signal?.aborted) return;
      setQualityData(qRes.data);
      setProvData(pRes.data);
      setLatencyMs(Math.round(Math.max(qRes.latencyMs, pRes.latencyMs) * 100) / 100);
      if (!batchEditedRef.current) {
        setBatchJson(buildDefaultBatchSample(qRes.data));
      }
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : "Failed to load data quality checks.");
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!apiMode) return;
    const ctrl = new AbortController();
    void loadQuality(ctrl.signal);
    return () => ctrl.abort();
  }, [apiMode, loadQuality]);

  const handleValidate = async () => {
    setBatchError(null);
    setBatchResult(null);
    let parsed: unknown;
    try {
      parsed = JSON.parse(batchJson);
    } catch {
      setBatchError("Invalid JSON: supply a non-empty JSON array of flat numeric feature objects.");
      return;
    }
    if (!Array.isArray(parsed) || parsed.length === 0 || parsed.some((r) => typeof r !== "object" || r === null || Array.isArray(r))) {
      setBatchError("Batch payload must be a non-empty JSON array of objects.");
      return;
    }
    setBatchLoading(true);
    try {
      const res = await validateV2Batch(parsed as Record<string, unknown>[]);
      setBatchResult(res.data);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : "Batch validation failed.");
    } finally {
      setBatchLoading(false);
    }
  };

  if (!apiMode) {
    return (
      <UnavailablePanel
        title="Data Quality & Provenance Unavailable in Fixture Mode"
        question="Why are runtime SHA-256 verification and quality checks unavailable?"
        source="/api/v2/governance/data-quality"
        reason="Artifact verification and batch checks require the active HTTP API."
      />
    );
  }

  if (error) {
    return (
      <UnavailablePanel
        title="Data Quality & Provenance Unavailable"
        question="What runtime checks and artifact SHA-256 checksums are currently verified?"
        source="/api/v2/governance/data-quality"
        reason={error}
        onRetry={() => void loadQuality()}
      />
    );
  }

  if (loading && !qualityData) {
    return (
      <WidgetCard
        title="Data Quality & Artifact Provenance Center"
        question="Running SHA-256 artifact checks and loading quality diagnostics..."
        source="/api/v2/governance/data-quality"
      >
        <p className="text-xs nx-mono" style={{ color: "var(--nx-text-2)" }}>
          Evaluating runtime checksums and schema checks...
        </p>
      </WidgetCard>
    );
  }

  return (
    <div className="space-y-6">
      <WidgetCard
        title="Data Quality & Artifact Provenance"
        question="What checks are computed at runtime versus historical competition benchmarks?"
        source="/api/v2/governance/data-quality + /api/v2/provenance"
        status={qualityData?.provenance?.data_status ?? "REAL"}
        evidenceNote={`Verified SHA-256: ${provData?.verified_count ?? 0} · Corrupted: ${provData?.corrupted_count ?? 0} · Missing: ${provData?.missing_count ?? 0}`}
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            {provData && <DataStatusBadge status={provData.provenance.data_status} />}
            <span className="nx-mono" style={{ color: "var(--nx-text-2)" }}>
              Integrity: {provData?.artifact_integrity ?? "VERIFIED"} ·{" "}
              {latencyMs !== null ? `${latencyMs.toFixed(0)} ms` : "pending"}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void loadQuality()}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 font-medium"
            style={{ border: "1px solid var(--nx-line)" }}
          >
            Re-verify Artifacts
          </button>
        </div>

        {qualityData && (
          <div className="space-y-5">
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wide mb-2" style={{ color: "var(--nx-cyan)" }}>
                Runtime Computed Bundle Checks
              </h2>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2 text-xs">
                {qualityData.live_checks.map((chk) => (
                  <div key={chk.check_id} className="min-w-0 rounded-lg p-3 space-y-1 break-words [overflow-wrap:anywhere]" style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="min-w-0 nx-mono font-semibold break-words [overflow-wrap:anywhere]">{chk.check_id}</span>
                      <span className="nx-mono text-[11px]" style={{ color: chk.status === "PASS" ? "var(--nx-emerald)" : "var(--nx-amber)" }}>
                        {chk.status} · {chk.is_live_computation ? "RUNTIME COMPUTED" : "STATIC"}
                      </span>
                    </div>
                    <div className="nx-mono text-[11px] break-words [overflow-wrap:anywhere]">
                      Metric: {String(chk.metric_value)} · Threshold: {chk.threshold}
                    </div>
                    <p className="text-[11px]" style={{ color: "var(--nx-text-2)" }}>{chk.detail}</p>
                  </div>
                ))}
              </div>
            </div>

            <div className="min-w-0 rounded-xl p-3 text-xs space-y-2 break-words [overflow-wrap:anywhere]" style={{ border: "1px solid var(--nx-amber)", backgroundColor: "var(--nx-glass)" }}>
              <div className="nx-mono font-semibold break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-amber)" }}>
                {qualityData.historical_benchmarks.classification ?? "HISTORICAL_BENCHMARK_SUMMARY"} (is_live_scan:{" "}
                {String(qualityData.historical_benchmarks.is_live_scan ?? false)})
              </div>
              <p style={{ color: "var(--nx-text-2)" }}>
                {qualityData.historical_benchmarks.disclosure ??
                  "Historical competition split and shift audit measurements (frozen reference, not a runtime scan)."}
                {qualityData.historical_benchmarks.measured_at ? ` · Measured at: ${qualityData.historical_benchmarks.measured_at}` : ""}
              </p>
              {qualityData.historical_benchmarks.shift_controls && (
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 pt-1">
                  {qualityData.historical_benchmarks.shift_controls.map((sc) => (
                    <div key={sc.comparison} className="min-w-0 rounded p-2 break-words [overflow-wrap:anywhere]" style={{ border: "1px solid var(--nx-line)" }}>
                      <div className="nx-mono font-semibold">{sc.comparison}</div>
                      <div className="nx-mono">Adversarial AUC: {sc.adversarial_auc.toFixed(4)}</div>
                      <div className="text-[11px]" style={{ color: "var(--nx-text-2)" }}>{sc.label} (n={sc.n.toLocaleString()})</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </WidgetCard>

      {provData && (
        <WidgetCard
          title="SHA-256 Artifact Checksum Ledger"
          question="Which deployed artifacts match their cryptographic manifest digests?"
          source="/api/v2/provenance"
          status={provData.provenance.data_status}
        >
          <div className="overflow-x-auto text-xs">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr style={{ borderBottom: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}>
                  <th className="py-2 pr-3">Path</th>
                  <th className="py-2 pr-3">Group</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">SHA-256 Prefix</th>
                  <th className="py-2">Bytes</th>
                </tr>
              </thead>
              <tbody>
                {provData.artifacts.map((art) => (
                  <tr key={art.path} style={{ borderBottom: "1px solid var(--nx-line)" }}>
                    <td className="py-1.5 pr-3 nx-mono">{art.path}</td>
                    <td className="py-1.5 pr-3 nx-mono" style={{ color: "var(--nx-text-2)" }}>{art.group}</td>
                    <td className="py-1.5 pr-3 nx-mono" style={{ color: art.status === "VERIFIED" ? "var(--nx-emerald)" : "var(--nx-rose)" }}>
                      {art.status}
                    </td>
                    <td className="py-1.5 pr-3 nx-mono" style={{ color: "var(--nx-text-2)" }}>
                      {art.actual_sha256 ? art.actual_sha256.slice(0, 14) : "—"}
                    </td>
                    <td className="py-1.5 nx-mono" style={{ color: "var(--nx-text-2)" }}>
                      {art.bytes !== null ? art.bytes.toLocaleString() : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </WidgetCard>
      )}

      <WidgetCard
        title="Interactive Batch Schema & Drift Check"
        question="Does a submitted JSON batch match simulator reference ranges and distributions (PSI)?"
        source="POST /api/v2/data-quality/validate"
        status="DERIVED"
        evidenceNote="Evaluated in memory over caller-supplied batch records; zero records written to disk."
      >
        <div className="space-y-3 text-xs">
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => {
                batchEditedRef.current = false;
                setBatchJson(buildDefaultBatchSample(qualityData));
              }}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5"
              style={{ border: "1px solid var(--nx-line)" }}
            >
              Reset Sample Batch
            </button>
            <button
              type="button"
              disabled={batchLoading}
              onClick={() => void handleValidate()}
              className="nx-focus min-h-[44px] rounded-lg px-4 py-1.5 font-semibold"
              style={{ backgroundColor: "var(--nx-cyan)", color: "var(--nx-on-accent)" }}
            >
              {batchLoading ? "Validating..." : "Run Batch Check"}
            </button>
          </div>
          <textarea
            aria-label="JSON Batch Payload"
            value={batchJson}
            onChange={(e) => {
              batchEditedRef.current = true;
              setBatchJson(e.target.value);
            }}
            rows={6}
            className="w-full rounded-lg p-3 nx-mono"
            style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-bg-1)", color: "var(--nx-text-1)" }}
          />
          {batchError && (
            <div role="alert" className="rounded-lg p-3" style={{ border: "1px solid var(--nx-rose)", color: "var(--nx-rose)" }}>
              {batchError}
            </div>
          )}
          {batchResult && (
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2 nx-mono">
                <DataStatusBadge status={batchResult.provenance.data_status} />
                <span>
                  Rows: {batchResult.record_count} · Exact duplicates: {batchResult.exact_duplicate_rows} · Known features matched: {batchResult.known_features_matched}
                </span>
              </div>
              {batchResult.unknown_features.length > 0 && (
                <div className="nx-mono" style={{ color: "var(--nx-amber)" }}>
                  Unknown features: {batchResult.unknown_features.join(", ")}
                </div>
              )}
              {batchResult.sample_size_warning && (
                <div style={{ color: "var(--nx-amber)" }}>{batchResult.sample_size_warning}</div>
              )}
              {batchResult.features.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left">
                    <thead>
                      <tr style={{ borderBottom: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}>
                        <th className="py-1.5 pr-3">Feature</th>
                        <th className="py-1.5 pr-3">Missing</th>
                        <th className="py-1.5 pr-3">Out of Range</th>
                        <th className="py-1.5 pr-3">PSI</th>
                        <th className="py-1.5">Drift</th>
                      </tr>
                    </thead>
                    <tbody>
                      {batchResult.features.map((f) => (
                        <tr key={f.feature} style={{ borderBottom: "1px solid var(--nx-line)" }}>
                          <td className="py-1.5 pr-3 nx-mono">{f.feature}</td>
                          <td className="py-1.5 pr-3 nx-mono">{(f.missing_rate * 100).toFixed(1)}%</td>
                          <td className="py-1.5 pr-3 nx-mono">{f.out_of_range_count}</td>
                          <td className="py-1.5 pr-3 nx-mono">{f.psi_vs_reference_bins !== null ? f.psi_vs_reference_bins.toFixed(4) : "—"}</td>
                          <td className="py-1.5 nx-mono">{f.drift_status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </WidgetCard>
    </div>
  );
}

export function AuditView({
  apiMode,
  onNavigate,
}: {
  apiMode: boolean;
  onNavigate: (route: string) => void;
}) {
  const [auditData, setAuditData] = useState<V2AuditPredictionsResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAudit = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchV2AuditPredictions(50, 0, signal);
      if (signal?.aborted) return;
      setAuditData(res.data);
      setLatencyMs(res.latencyMs);
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : "Failed to load session audit records.");
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!apiMode) return;
    const ctrl = new AbortController();
    void loadAudit(ctrl.signal);
    return () => ctrl.abort();
  }, [apiMode, loadAudit]);

  if (!apiMode) {
    return (
      <UnavailablePanel
        title="Prediction Audit Unavailable in Fixture Mode"
        question="Why is the runtime prediction audit unavailable?"
        source="/api/v2/audit/predictions"
        reason="Audit tracking requires an active API server session."
      />
    );
  }

  if (error) {
    return (
      <UnavailablePanel
        title="Prediction Audit Unavailable"
        question="Which /api/v2/score evaluations executed in this session?"
        source="/api/v2/audit/predictions"
        reason={error}
        onRetry={() => void loadAudit()}
      />
    );
  }

  return (
    <div className="space-y-6">
      <WidgetCard
        title="Ephemeral Session Prediction Audit"
        question="Which /api/v2/score simulation calls and mode validations occurred during this API process session?"
        source="/api/v2/audit/predictions"
        status={auditData?.provenance?.data_status ?? "REAL"}
        evidenceNote={auditData?.persistence_warning ?? "Bounded in-memory buffer only; clears on server restart and never logs raw inputs or PII."}
      >
        <div className="mb-4 min-w-0 rounded-xl p-3 text-xs break-words [overflow-wrap:anywhere]" style={{ border: "1px solid var(--nx-amber)", backgroundColor: "var(--nx-glass)" }}>
          <strong className="nx-mono break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-amber)" }}>
            {auditData?.storage_scope ?? "in_memory_ephemeral_session_only"}
          </strong>
          {auditData && (
            <span className="ml-2 nx-mono">
              · Lifetime recorded: {auditData.total_recorded_lifetime} · Max buffer: {auditData.max_entries}
            </span>
          )}
          <div className="mt-1" style={{ color: "var(--nx-text-2)" }}>
            {auditData?.persistence_warning ?? "Session-only ring buffer resets when the server restarts."}
          </div>
        </div>

        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="nx-mono" style={{ color: "var(--nx-text-2)" }}>
            {latencyMs !== null ? `Measured latency: ${latencyMs.toFixed(0)} ms` : loading ? "Loading session ledger..." : "Ready"}
          </span>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onNavigate("/sim")}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 font-medium"
              style={{ border: "1px solid var(--nx-line)" }}
            >
              Open Simulator
            </button>
            <button
              type="button"
              onClick={() => void loadAudit()}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 font-medium"
              style={{ border: "1px solid var(--nx-line)" }}
            >
              Refresh Audit Log
            </button>
          </div>
        </div>

        {auditData && auditData.entries.length === 0 && (
          <p className="text-xs" style={{ color: "var(--nx-text-2)" }}>
            No /api/v2/score requests recorded in this session yet. Execute a request in the Simulator view to inspect audit rows.
          </p>
        )}

        {auditData && auditData.entries.length > 0 && (
          <div className="overflow-x-auto text-xs">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr style={{ borderBottom: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}>
                  <th className="py-2 pr-3">Prediction UUID</th>
                  <th className="py-2 pr-3">Mode</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Probability / Risk</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Validation</th>
                  <th className="py-2 pr-3">Latency</th>
                  <th className="py-2">Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {auditData.entries.map((row) => (
                  <tr key={row.prediction_id} style={{ borderBottom: "1px solid var(--nx-line)" }}>
                    <td className="py-1.5 pr-3 nx-mono">{row.prediction_id.slice(0, 12)}</td>
                    <td className="py-1.5 pr-3 nx-mono">{row.requested_mode}</td>
                    <td className="py-1.5 pr-3 nx-mono" style={{ color: "var(--nx-text-2)" }}>{row.model_version}</td>
                    <td className="py-1.5 pr-3 nx-mono">
                      {row.fraud_probability !== null
                        ? `${(row.fraud_probability * 100).toFixed(2)}% (${row.risk_category})`
                        : row.risk_category}
                    </td>
                    <td className="py-1.5 pr-3">
                      <DataStatusBadge status={row.data_status} />
                    </td>
                    <td className="py-1.5 pr-3 nx-mono">{row.validation_status}</td>
                    <td className="py-1.5 pr-3 nx-mono" style={{ color: "var(--nx-text-2)" }}>
                      {row.latency_ms.toFixed(1)} ms
                    </td>
                    <td className="py-1.5 nx-mono" style={{ color: "var(--nx-text-2)" }}>
                      {row.timestamp}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </WidgetCard>
    </div>
  );
}
