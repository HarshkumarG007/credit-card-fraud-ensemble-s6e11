import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckSquare,
  ClipboardList,
  Database,
  FileCheck2,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { v2Api } from "../api";
import { Phase4VerificationPanel } from "../components/Phase4VerificationPanel";
import { ProvenanceBanner, ProvenancePill } from "../components/ProvenancePill";
import type {
  V2AuditPredictionsResponse,
  V2DataQualityResponse,
  V2DataQualityValidateResponse,
  V2ModelCard,
  V2ModelCardsResponse,
  V2ProvenanceResponse,
  V2VerificationResponse,
} from "../types/v2";

type TrustTab = "governance" | "verification" | "quality" | "audit";

const DEFAULT_BATCH_RECORDS = [
  {
    amount_usd: 145.5,
    hours_since_last_txn: 18.0,
    txn_count_last_24h: 2,
    distance_from_home_km: 14.5,
    card_age_months: 36,
    customer_age: 39,
    account_balance_usd: 4200.0,
    cvv_retry_count: 0,
    velocity_score: 0.22,
    time_of_day_hour: 14,
    day_of_week: 2,
    merchant_risk_score: 0.18,
    prior_disputes: 0,
    merchant_category: "Groceries",
    card_type: "Visa",
    auth_method: "Biometric",
    channel: "POS",
    device_type: "POS Terminal",
  },
  {
    amount_usd: 1920.0,
    hours_since_last_txn: 0.15,
    txn_count_last_24h: 11,
    distance_from_home_km: 940.0,
    card_age_months: 4,
    customer_age: 26,
    account_balance_usd: 2150.0,
    cvv_retry_count: 2,
    velocity_score: 0.91,
    time_of_day_hour: 3,
    day_of_week: 6,
    merchant_risk_score: 0.88,
    prior_disputes: 1,
    merchant_category: "Gift Cards",
    card_type: "Mastercard",
    auth_method: "No Authentication",
    channel: "Online",
    device_type: "Android Phone",
  },
];

export function TrustGovernanceView({
  onOpenSimulator,
}: {
  onOpenSimulator: () => void;
}) {
  const [activeTab, setActiveTab] = useState<TrustTab>("governance");

  const [cardsData, setCardsData] = useState<V2ModelCardsResponse | null>(null);
  const [cardsLatencyMs, setCardsLatencyMs] = useState<number | null>(null);
  const [cardsLoading, setCardsLoading] = useState(false);
  const [cardsError, setCardsError] = useState<string | null>(null);
  const [selectedCardId, setSelectedCardId] = useState<string | null>(null);

  const [qualityData, setQualityData] = useState<V2DataQualityResponse | null>(null);
  const [provenanceData, setProvenanceData] = useState<V2ProvenanceResponse | null>(null);
  const [qualityLatencyMs, setQualityLatencyMs] = useState<number | null>(null);
  const [qualityLoading, setQualityLoading] = useState(false);
  const [qualityError, setQualityError] = useState<string | null>(null);

  const [batchInput, setBatchInput] = useState(() => JSON.stringify(DEFAULT_BATCH_RECORDS, null, 2));
  const [batchResult, setBatchResult] = useState<V2DataQualityValidateResponse | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);

  const [auditData, setAuditData] = useState<V2AuditPredictionsResponse | null>(null);
  const [auditLatencyMs, setAuditLatencyMs] = useState<number | null>(null);
  const [auditLoading, setAuditLoading] = useState(false);
  const [auditError, setAuditError] = useState<string | null>(null);

  const [verData, setVerData] = useState<V2VerificationResponse | null>(null);
  const [verLatencyMs, setVerLatencyMs] = useState<number | null>(null);
  const [verLoading, setVerLoading] = useState(false);
  const [verError, setVerError] = useState<string | null>(null);

  const loadGovernance = useCallback(async (signal?: AbortSignal) => {
    setCardsLoading(true);
    setCardsError(null);
    try {
      const res = await v2Api.modelCards(signal);
      if (signal?.aborted) return;
      setCardsData(res.data);
      setCardsLatencyMs(res.latencyMs);
      if (res.data.cards.length > 0) {
        setSelectedCardId((prev) => prev ?? res.data.cards[0].model_id);
      }
    } catch (err) {
      if (signal?.aborted) return;
      setCardsError(err instanceof Error ? err.message : "Failed to load model cards from /api/v2/governance/model-cards.");
    } finally {
      if (!signal?.aborted) setCardsLoading(false);
    }
  }, []);

  const loadQualityAndProvenance = useCallback(async (signal?: AbortSignal) => {
    setQualityLoading(true);
    setQualityError(null);
    try {
      const [dqRes, provRes] = await Promise.all([
        v2Api.dataQuality(signal),
        v2Api.provenance(signal),
      ]);
      if (signal?.aborted) return;
      setQualityData(dqRes.data);
      setProvenanceData(provRes.data);
      setQualityLatencyMs(Math.round(Math.max(dqRes.latencyMs, provRes.latencyMs) * 100) / 100);
    } catch (err) {
      if (signal?.aborted) return;
      setQualityError(err instanceof Error ? err.message : "Failed to load data quality & artifact provenance.");
    } finally {
      if (!signal?.aborted) setQualityLoading(false);
    }
  }, []);

  const loadAudit = useCallback(async (signal?: AbortSignal) => {
    setAuditLoading(true);
    setAuditError(null);
    try {
      const res = await v2Api.auditPredictions(50, 0, signal);
      if (signal?.aborted) return;
      setAuditData(res.data);
      setAuditLatencyMs(res.latencyMs);
    } catch (err) {
      if (signal?.aborted) return;
      setAuditError(err instanceof Error ? err.message : "Failed to load ephemeral prediction audit log.");
    } finally {
      if (!signal?.aborted) setAuditLoading(false);
    }
  }, []);

  const loadVerification = useCallback(async (signal?: AbortSignal) => {
    setVerLoading(true);
    setVerError(null);
    try {
      const res = await v2Api.verification(signal);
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
    const ctrl = new AbortController();
    if (activeTab === "governance" && !cardsData) {
      void loadGovernance(ctrl.signal);
    } else if (activeTab === "verification" && !verData) {
      void loadVerification(ctrl.signal);
    } else if (activeTab === "quality" && !qualityData) {
      void loadQualityAndProvenance(ctrl.signal);
    } else if (activeTab === "audit" && !auditData) {
      void loadAudit(ctrl.signal);
    }
    return () => {
      ctrl.abort();
    };
    // Intentionally fetch each sub-tab lazily upon tab activation
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab]);

  const selectedCard: V2ModelCard | null = useMemo(() => {
    if (!cardsData?.cards.length) return null;
    return cardsData.cards.find((c) => c.model_id === selectedCardId) ?? cardsData.cards[0];
  }, [cardsData, selectedCardId]);

  const handleValidateBatch = async () => {
    setBatchError(null);
    setBatchResult(null);
    let parsed: unknown;
    try {
      parsed = JSON.parse(batchInput);
    } catch {
      setBatchError("Invalid JSON: supply a non-empty JSON array of transaction feature objects.");
      return;
    }
    if (!Array.isArray(parsed) || parsed.length === 0 || parsed.some((r) => typeof r !== "object" || r === null || Array.isArray(r))) {
      setBatchError("Batch payload must be a non-empty JSON array of flat feature objects.");
      return;
    }
    setBatchLoading(true);
    try {
      const res = await v2Api.validateBatch(parsed as Record<string, unknown>[]);
      setBatchResult(res.data);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : "Batch validation request failed.");
    } finally {
      setBatchLoading(false);
    }
  };

  return (
    <div className="min-w-0 space-y-6 overflow-x-hidden">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-700/40 pb-4">
        <div className="min-w-0">
          <span className="mono-num [overflow-wrap:anywhere] text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
            ENV 08 · MODEL GOVERNANCE, DATA QUALITY &amp; AUDIT CENTER
          </span>
          <h1 className="font-display nx-heading [overflow-wrap:anywhere] mt-1 text-2xl font-bold tracking-tight">
            Verifiable Model Lineage, SHA-256 Artifact Checks &amp; Session Audit
          </h1>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setActiveTab("governance")}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "governance"
                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-300"
                : "nx-panel-alt nx-muted"
            }`}
          >
            <FileCheck2 className="h-3.5 w-3.5" />
            Model Governance
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("verification")}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "verification"
                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-300"
                : "nx-panel-alt nx-muted"
            }`}
          >
            <CheckSquare className="h-3.5 w-3.5" />
            Phase 4 Audit &amp; Benchmarks
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("quality")}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "quality"
                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-300"
                : "nx-panel-alt nx-muted"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Data Quality &amp; Provenance
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("audit")}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "audit"
                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-300"
                : "nx-panel-alt nx-muted"
            }`}
          >
            <ClipboardList className="h-3.5 w-3.5" />
            Prediction Audit
          </button>
        </div>
      </header>

      {activeTab === "verification" && (
        <section className="space-y-4">
          <Phase4VerificationPanel
            data={verData}
            loading={verLoading}
            error={verError}
            latencyMs={verLatencyMs}
            onReload={() => void loadVerification()}
          />
        </section>
      )}

      {activeTab === "governance" && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs nx-muted">
              Registry Cards:{" "}
              <span className="mono-num nx-heading font-semibold">
                {cardsData?.total_cards ?? "—"}
              </span>{" "}
              · Historical-only:{" "}
              <span className="mono-num text-amber-400">
                {cardsData?.historical_only_models ?? "—"}
              </span>{" "}
              · Live executable modes:{" "}
              <span className="mono-num text-emerald-400">
                {cardsData?.live_executable_modes.join(", ") || "—"}
              </span>
            </div>
            <div className="flex items-center gap-2">
              {cardsLatencyMs !== null && (
                <span className="mono-num nx-muted text-[11px]">{cardsLatencyMs.toFixed(0)} ms</span>
              )}
              <button
                type="button"
                onClick={() => void loadGovernance()}
                className="nx-panel-alt nx-heading inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${cardsLoading ? "animate-spin" : ""}`} />
                Refresh Cards
              </button>
            </div>
          </div>

          <ProvenanceBanner provenance={cardsData?.provenance} />

          {cardsError && (
            <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-300">
              <span>Model cards UNAVAILABLE: {cardsError}</span>
              <button
                type="button"
                onClick={() => void loadGovernance()}
                className="rounded-lg border border-rose-400/50 bg-rose-500/20 px-3 py-1 text-xs font-semibold text-rose-100"
              >
                Retry Model Cards
              </button>
            </div>
          )}

          {cardsLoading && !cardsData && (
            <div className="nx-panel rounded-2xl p-6 text-xs nx-muted">
              Fetching model governance registry from /api/v2/governance/model-cards...
            </div>
          )}

          {cardsData && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="min-w-0 space-y-2 lg:col-span-5">
                {cardsData.cards.map((card) => {
                  const selected = selectedCard?.model_id === card.model_id;
                  const executable =
                    card.checkpoint_availability.startsWith("AVAILABLE") &&
                    Boolean(card.live_inference_mode);
                  return (
                    <button
                      key={card.model_id}
                      type="button"
                      onClick={() => setSelectedCardId(card.model_id)}
                      className={`w-full min-w-0 rounded-xl border p-3.5 text-left transition ${
                        selected
                          ? "border-cyan-500/50 bg-cyan-500/10"
                          : "nx-panel hover:border-slate-600/60"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-display nx-heading [overflow-wrap:anywhere] text-xs font-bold">
                          {card.display_name}
                        </span>
                        <ProvenancePill status={card.data_status} compact />
                      </div>
                      <div className="mono-num nx-muted mt-1 flex flex-wrap items-center gap-2 text-[11px] [overflow-wrap:anywhere]">
                        <span>{card.family}</span>
                        <span>·</span>
                        <span>AUC {card.oof_roc_auc !== null ? card.oof_roc_auc.toFixed(6) : "—"}</span>
                        <span>·</span>
                        <span className={executable ? "text-violet-400" : "text-rose-400"}>
                          {executable ? `Executable (${card.live_inference_mode})` : card.checkpoint_availability}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="min-w-0 lg:col-span-7">
                {selectedCard && (
                  <div className="nx-panel min-w-0 space-y-4 rounded-2xl p-5">
                    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-700/40 pb-3">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <h2 className="font-display nx-heading [overflow-wrap:anywhere] text-lg font-bold">
                            {selectedCard.display_name}
                          </h2>
                          <ProvenancePill status={selectedCard.data_status} compact />
                        </div>
                        <div className="mono-num nx-muted [overflow-wrap:anywhere] mt-1 text-xs">
                          {selectedCard.model_id} · v{selectedCard.model_version} · Dataset {selectedCard.dataset_version}
                        </div>
                      </div>
                      <span
                        className={`mono-num max-w-full rounded-lg border px-2.5 py-1 text-[11px] font-semibold [overflow-wrap:anywhere] ${
                          selectedCard.checkpoint_availability.startsWith("AVAILABLE") &&
                          selectedCard.live_inference_mode
                            ? "border-violet-500/40 bg-violet-500/15 text-violet-300"
                            : "border-rose-500/40 bg-rose-500/15 text-rose-300"
                        }`}
                      >
                        {selectedCard.checkpoint_availability}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                      <div className="nx-panel-alt min-w-0 rounded-xl p-3">
                        <div className="nx-muted text-[10px] uppercase">OOF ROC-AUC</div>
                        <div className="mono-num mt-1 text-sm font-bold text-cyan-400">
                          {selectedCard.oof_roc_auc !== null ? selectedCard.oof_roc_auc.toFixed(6) : "—"}
                        </div>
                      </div>
                      <div className="nx-panel-alt min-w-0 rounded-xl p-3">
                        <div className="nx-muted text-[10px] uppercase">OOF PR-AUC</div>
                        <div className="mono-num mt-1 text-sm font-bold text-violet-400">
                          {selectedCard.oof_pr_auc !== null ? selectedCard.oof_pr_auc.toFixed(6) : "—"}
                        </div>
                      </div>
                      <div className="nx-panel-alt min-w-0 rounded-xl p-3">
                        <div className="nx-muted text-[10px] uppercase">OOF LogLoss</div>
                        <div className="mono-num mt-1 text-sm font-bold text-emerald-400">
                          {selectedCard.oof_logloss !== null ? selectedCard.oof_logloss.toFixed(6) : "—"}
                        </div>
                      </div>
                      <div className="nx-panel-alt min-w-0 rounded-xl p-3">
                        <div className="nx-muted text-[10px] uppercase">Approval</div>
                        <div className="mono-num mt-1 text-xs font-bold text-amber-300 [overflow-wrap:anywhere]">
                          {selectedCard.approval_status}
                        </div>
                      </div>
                    </div>

                    <div className="space-y-1 text-xs [overflow-wrap:anywhere]">
                      <div>
                        <span className="nx-muted font-semibold">Training Methodology: </span>
                        <span className="nx-heading">{selectedCard.training_methodology}</span>
                      </div>
                      <div>
                        <span className="nx-muted font-semibold">Metrics Source: </span>
                        <span className="mono-num nx-heading">{selectedCard.metrics_source}</span>
                      </div>
                      <div>
                        <span className="nx-muted font-semibold">Reproducibility Status: </span>
                        <span className="mono-num text-emerald-400">{selectedCard.reproducibility_status}</span>
                      </div>
                    </div>

                    {selectedCard.fold_roc_aucs && selectedCard.fold_roc_aucs.length > 0 && (
                      <div>
                        <div className="nx-muted mb-1.5 text-[11px] font-semibold uppercase tracking-wider">
                          Per-Fold Validation ROC-AUC
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {selectedCard.fold_roc_aucs.map((v, idx) => (
                            <span key={idx} className="mono-num nx-panel-alt rounded-lg px-2.5 py-1 text-xs">
                              F{idx + 1}: {v.toFixed(6)}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    <div>
                      <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-amber-400">
                        <ShieldAlert className="h-3.5 w-3.5" />
                        Known Blind Spots &amp; Limitations
                      </div>
                      <ul className="space-y-1 text-xs nx-muted list-disc pl-5">
                        {selectedCard.limitations.map((lim, idx) => (
                          <li key={idx}>{lim}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}

      {activeTab === "quality" && (
        <section className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {provenanceData && (
                <ProvenancePill status={provenanceData.provenance.data_status} source={provenanceData.provenance.source} />
              )}
              {provenanceData && (
                <span className="mono-num nx-muted">
                  SHA-256 Verified: {provenanceData.verified_count} · Corrupted: {provenanceData.corrupted_count} · Missing: {provenanceData.missing_count}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {qualityLatencyMs !== null && (
                <span className="mono-num nx-muted text-[11px]">{qualityLatencyMs.toFixed(0)} ms</span>
              )}
              <button
                type="button"
                onClick={() => void loadQualityAndProvenance()}
                className="nx-panel-alt nx-heading inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${qualityLoading ? "animate-spin" : ""}`} />
                Re-verify Artifacts &amp; Quality
              </button>
            </div>
          </div>

          {qualityError && (
            <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-300">
              <span>Data quality &amp; provenance UNAVAILABLE: {qualityError}</span>
              <button
                type="button"
                onClick={() => void loadQualityAndProvenance()}
                className="rounded-lg border border-rose-400/50 bg-rose-500/20 px-3 py-1 text-xs font-semibold text-rose-100"
              >
                Retry Verification
              </button>
            </div>
          )}

          {qualityLoading && !qualityData && (
            <div className="nx-panel rounded-2xl p-6 text-xs nx-muted">
              Running runtime SHA-256 integrity checks and loading quality metrics...
            </div>
          )}

          {qualityData && (
            <>
              <div className="nx-panel space-y-3 rounded-2xl p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="font-display nx-heading flex items-center gap-2 text-sm font-bold">
                    <Activity className="h-4 w-4 text-emerald-400" />
                    Runtime Computed Data Quality &amp; Integrity Checks
                  </h2>
                  <ProvenancePill status={qualityData.provenance.data_status} compact />
                </div>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                  {qualityData.live_checks.map((chk) => (
                    <div key={chk.check_id} className="nx-panel-alt space-y-1 rounded-xl p-3 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="mono-num font-bold nx-heading">{chk.check_id}</span>
                        <div className="flex items-center gap-1.5">
                          <span className="mono-num rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                            {chk.is_live_computation ? "RUNTIME COMPUTED" : "STATIC"}
                          </span>
                          <span
                            className={`mono-num rounded px-1.5 py-0.5 text-[10px] font-bold ${
                              chk.status === "PASS"
                                ? "bg-emerald-500/20 text-emerald-300"
                                : chk.status === "WARN"
                                  ? "bg-amber-500/20 text-amber-300"
                                  : "bg-rose-500/20 text-rose-300"
                            }`}
                          >
                            {chk.status}
                          </span>
                        </div>
                      </div>
                      <div className="mono-num text-cyan-400">
                        Metric: {String(chk.metric_value)} · Threshold: {chk.threshold}
                      </div>
                      <p className="nx-muted text-[11px]">{chk.detail}</p>
                    </div>
                  ))}
                </div>
              </div>

              <div className="nx-panel space-y-3 rounded-2xl p-5">
                <h2 className="font-display nx-heading flex items-center gap-2 text-sm font-bold">
                  <AlertTriangle className="h-4 w-4 text-amber-400" />
                  Historical Competition Benchmark Summary (Frozen Reference — Not Runtime Scan)
                </h2>
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                  <span className="mono-num font-bold">
                    {qualityData.historical_benchmarks.classification ?? "HISTORICAL_BENCHMARK_SUMMARY"}
                  </span>
                  {" · "}
                  is_live_scan: {String(qualityData.historical_benchmarks.is_live_scan ?? false)}
                  {qualityData.historical_benchmarks.measured_at
                    ? ` · measured_at: ${qualityData.historical_benchmarks.measured_at}`
                    : ""}
                  {qualityData.historical_benchmarks.disclosure
                    ? ` — ${qualityData.historical_benchmarks.disclosure}`
                    : ""}
                </div>

                {qualityData.historical_benchmarks.shift_controls && (
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 text-xs">
                    {qualityData.historical_benchmarks.shift_controls.map((sc) => (
                      <div key={sc.comparison} className="nx-panel-alt rounded-xl p-3">
                        <div className="mono-num font-semibold nx-heading">{sc.comparison}</div>
                        <div className="mono-num text-violet-400">
                          Adversarial AUC: {sc.adversarial_auc.toFixed(4)}
                        </div>
                        <div className="nx-muted text-[11px]">
                          {sc.label} (n={sc.n.toLocaleString()})
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}

          {provenanceData && (
            <div className="nx-panel space-y-3 rounded-2xl p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-display nx-heading flex items-center gap-2 text-sm font-bold">
                  <ShieldCheck className="h-4 w-4 text-cyan-400" />
                  Active Runtime Artifact SHA-256 Registry ({provenanceData.artifacts.length} items)
                </h2>
                <span className="mono-num text-xs text-cyan-400">
                  Integrity: {provenanceData.artifact_integrity}
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-700/50 nx-muted">
                      <th className="py-2 pr-3">Artifact Path</th>
                      <th className="py-2 pr-3">Status</th>
                      <th className="py-2 pr-3">SHA-256 Prefix</th>
                      <th className="py-2 pr-3">Bytes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {provenanceData.artifacts.map((art) => (
                      <tr key={art.path} className="border-b border-slate-800/40">
                        <td className="mono-num py-2 pr-3 nx-heading">{art.path}</td>
                        <td className="mono-num py-2 pr-3">
                          <span
                            className={
                              art.status === "VERIFIED"
                                ? "text-emerald-400"
                                : art.status === "STALE"
                                  ? "text-amber-400"
                                  : "text-rose-400"
                            }
                          >
                            {art.status}
                          </span>
                        </td>
                        <td className="mono-num py-2 pr-3 nx-muted">
                          {art.actual_sha256 ? art.actual_sha256.slice(0, 14) : "—"}
                        </td>
                        <td className="mono-num py-2 pr-3 nx-muted">
                          {art.bytes !== null ? art.bytes.toLocaleString() : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="nx-panel space-y-3 rounded-2xl p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-display nx-heading text-sm font-bold">
                  Interactive Batch Schema &amp; Drift Validator (POST /api/v2/data-quality/validate)
                </h2>
                <p className="nx-muted text-xs">
                  Computes ephemeral missingness, duplicate count, range violations, and PSI vs reference bins in memory (zero disk storage).
                </p>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => setBatchInput(JSON.stringify(DEFAULT_BATCH_RECORDS, null, 2))}
                  className="nx-panel-alt nx-muted rounded-lg px-3 py-1.5 text-xs font-medium"
                >
                  Load Sample Batch
                </button>
                <button
                  type="button"
                  disabled={batchLoading}
                  onClick={() => void handleValidateBatch()}
                  className="rounded-lg bg-cyan-400 px-3.5 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-50"
                >
                  {batchLoading ? "Validating..." : "Run Batch Validation"}
                </button>
              </div>
            </div>

            <textarea
              aria-label="JSON Batch Records Input"
              value={batchInput}
              onChange={(e) => setBatchInput(e.target.value)}
              rows={7}
              className="mono-num nx-panel-alt nx-heading w-full rounded-xl p-3 text-xs"
            />

            {batchError && (
              <div role="alert" className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
                {batchError}
              </div>
            )}

            {batchResult && (
              <div className="space-y-3 pt-1">
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <ProvenancePill status={batchResult.provenance.data_status} compact />
                  <span className="mono-num nx-heading">
                    Rows: {batchResult.record_count} · Exact Duplicates: {batchResult.exact_duplicate_rows} · Matched Features: {batchResult.known_features_matched}
                  </span>
                  {batchResult.unknown_features.length > 0 && (
                    <span className="mono-num text-amber-400">
                      Unknown keys: {batchResult.unknown_features.join(", ")}
                    </span>
                  )}
                </div>
                {batchResult.sample_size_warning && (
                  <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-300">
                    {batchResult.sample_size_warning}
                  </div>
                )}
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-700/50 nx-muted">
                        <th className="py-2 pr-3">Feature</th>
                        <th className="py-2 pr-3">Missing</th>
                        <th className="py-2 pr-3">Out of Range</th>
                        <th className="py-2 pr-3">Observed Range</th>
                        <th className="py-2 pr-3">PSI</th>
                        <th className="py-2 pr-3">Drift Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {batchResult.features.map((f) => (
                        <tr key={f.feature} className="border-b border-slate-800/40">
                          <td className="mono-num py-1.5 pr-3 nx-heading">{f.feature}</td>
                          <td className="mono-num py-1.5 pr-3 nx-muted">{(f.missing_rate * 100).toFixed(1)}%</td>
                          <td className="mono-num py-1.5 pr-3 nx-muted">{f.out_of_range_count}</td>
                          <td className="mono-num py-1.5 pr-3 nx-muted">
                            {f.observed_min !== null && f.observed_max !== null
                              ? `${f.observed_min} .. ${f.observed_max}`
                              : "categorical / n/a"}
                          </td>
                          <td className="mono-num py-1.5 pr-3 nx-muted">
                            {f.psi_vs_reference_bins !== null ? f.psi_vs_reference_bins.toFixed(4) : "—"}
                          </td>
                          <td className="mono-num py-1.5 pr-3 text-cyan-400">{f.drift_status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {activeTab === "audit" && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="mono-num nx-heading font-semibold">
                Scope: {auditData?.storage_scope ?? "in_memory_ephemeral_session_only"}
              </span>
              {auditData && (
                <span className="mono-num nx-muted">
                  Recorded (lifetime): {auditData.total_recorded_lifetime} · Buffer Cap: {auditData.max_entries}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {auditLatencyMs !== null && (
                <span className="mono-num nx-muted text-[11px]">{auditLatencyMs.toFixed(0)} ms</span>
              )}
              <button
                type="button"
                onClick={onOpenSimulator}
                className="nx-panel-alt nx-heading rounded-lg px-3 py-1.5 text-xs font-semibold"
              >
                Open Live Simulation
              </button>
              <button
                type="button"
                onClick={() => void loadAudit()}
                className="nx-panel-alt nx-heading inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${auditLoading ? "animate-spin" : ""}`} />
                Refresh Audit Log
              </button>
            </div>
          </div>

          <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200">
            <span className="mono-num font-bold">EPHEMERAL SESSION LOG:</span>{" "}
            {auditData?.persistence_warning ??
              "Prediction audit records reside in an in-memory ring buffer (<= 250 entries), reset on process restart, and never persist PII or raw transaction payloads."}
          </div>

          {auditError && (
            <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-300">
              <span>Prediction audit UNAVAILABLE: {auditError}</span>
              <button
                type="button"
                onClick={() => void loadAudit()}
                className="rounded-lg border border-rose-400/50 bg-rose-500/20 px-3 py-1 text-xs font-semibold text-rose-100"
              >
                Retry Audit Log
              </button>
            </div>
          )}

          {auditLoading && !auditData && (
            <div className="nx-panel rounded-2xl p-6 text-xs nx-muted">
              Loading ephemeral session predictions from /api/v2/audit/predictions...
            </div>
          )}

          {auditData && auditData.entries.length === 0 && (
            <div className="nx-panel rounded-2xl p-6 text-xs nx-muted">
              No /api/v2/score events recorded in this session yet. Submit a synthetic transaction or FULL_ENSEMBLE probe in Env 06 · Live Simulation to inspect audit entries.
            </div>
          )}

          {auditData && auditData.entries.length > 0 && (
            <div className="nx-panel overflow-x-auto rounded-2xl p-4">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-700/50 nx-muted">
                    <th className="py-2 pr-3">Prediction ID</th>
                    <th className="py-2 pr-3">Requested / Executed Mode</th>
                    <th className="py-2 pr-3">Probability / Risk</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Validation</th>
                    <th className="py-2 pr-3">Latency</th>
                    <th className="py-2">Timestamp</th>
                  </tr>
                </thead>
                <tbody>
                  {auditData.entries.map((entry) => (
                    <tr key={entry.prediction_id} className="border-b border-slate-800/40">
                      <td className="mono-num py-2 pr-3 nx-heading">{entry.prediction_id.slice(0, 12)}</td>
                      <td className="mono-num py-2 pr-3 nx-muted">
                        {entry.requested_mode}
                        {entry.executed_mode && entry.executed_mode !== entry.requested_mode
                          ? ` -> ${entry.executed_mode}`
                          : ""}
                      </td>
                      <td className="mono-num py-2 pr-3">
                        {entry.fraud_probability !== null
                          ? `${(entry.fraud_probability * 100).toFixed(2)}% (${entry.risk_category})`
                          : entry.risk_category}
                      </td>
                      <td className="py-2 pr-3">
                        <ProvenancePill status={entry.data_status} compact />
                      </td>
                      <td className="mono-num py-2 pr-3 text-cyan-400">{entry.validation_status}</td>
                      <td className="mono-num py-2 pr-3 nx-muted">{entry.latency_ms.toFixed(1)} ms</td>
                      <td className="mono-num py-2 nx-muted">{entry.timestamp}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
