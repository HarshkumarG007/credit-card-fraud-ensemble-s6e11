import { useEffect, useState } from "react";
import { AlertCircle, AlertTriangle, ArrowRight, CheckCircle2, Lock, Play, ShieldAlert, Sparkles } from "lucide-react";
import { api, V2ApiError, v2Api } from "../api";
import { PanelCard, StatTile } from "../components/PanelCard";
import { ProvenancePill } from "../components/ProvenancePill";
import { PlotlyChart } from "../components/PlotlyChart";
import type { V2InferenceMode, V2ScoreResponse } from "../types/v2";
import type {
  ArchetypesResponse,
  BatchSweepResponse,
  CounterfactualRecourseResponse,
  CounterfactualValidationResponse,
  OverviewResponse,
  ThemeMode,
  TransactionScoreResponse,
  TransactionSimulationInput,
} from "../types";

interface SimulationSandboxViewProps {
  overview: OverviewResponse;
  archetypes: ArchetypesResponse;
  cfValidation: CounterfactualValidationResponse;
  initialPreset: { input: TransactionSimulationInput; label: string } | null;
  theme: ThemeMode;
}

const DEFAULT_HIGH_RISK: TransactionSimulationInput = {
  amount_usd: 265.0,
  hours_since_last_txn: 1.8,
  txn_count_last_24h: 6,
  distance_from_home_km: 28.5,
  card_age_months: 46,
  customer_age: 68,
  account_balance_usd: 1120.0,
  cvv_retry_count: 2,
  velocity_score: 34.0,
  time_of_day_hour: 14,
  day_of_week: 3,
  merchant_risk_score: 68.5,
  prior_disputes: 1,
  merchant_category: "Gift Cards",
  card_type: "Visa",
  auth_method: "No Authentication",
  channel: "Online",
  device_type: "Android Phone",
  is_foreign_transaction: true,
  is_new_merchant: true,
  used_vpn: true,
  ip_country_mismatch: true,
  billing_shipping_mismatch: false,
  is_ai_generated_scam_attempt: false,
};

const SAFE_HARBOR_PRESET: TransactionSimulationInput = {
  amount_usd: 34.5,
  hours_since_last_txn: 16.0,
  txn_count_last_24h: 1,
  distance_from_home_km: 3.2,
  card_age_months: 48,
  customer_age: 34,
  account_balance_usd: 2450.0,
  cvv_retry_count: 0,
  velocity_score: 0.0,
  time_of_day_hour: 11,
  day_of_week: 2,
  merchant_risk_score: 11.4,
  prior_disputes: 0,
  merchant_category: "Groceries",
  card_type: "Mastercard",
  auth_method: "Biometric",
  channel: "POS",
  device_type: "POS Terminal",
  is_foreign_transaction: false,
  is_new_merchant: false,
  used_vpn: false,
  ip_country_mismatch: false,
  billing_shipping_mismatch: false,
  is_ai_generated_scam_attempt: false,
};

export function SimulationSandboxView({
  overview,
  archetypes,
  cfValidation,
  initialPreset,
  theme,
}: SimulationSandboxViewProps) {
  const [form, setForm] = useState<TransactionSimulationInput>(initialPreset?.input ?? DEFAULT_HIGH_RISK);
  const [activeLabel, setActiveLabel] = useState<string>(initialPreset?.label ?? "High-Severity Cross-Border Attack");
  const [inferenceMode, setInferenceMode] = useState<V2InferenceMode>("SURROGATE_LGBM_GAM");
  const [result, setResult] = useState<TransactionScoreResponse | null>(null);
  const [v2ScoreMeta, setV2ScoreMeta] = useState<{
    data: V2ScoreResponse;
    latencyMs: number;
  } | null>(null);
  const [scoring, setScoring] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [targetProb, setTargetProb] = useState<number>(0.26817);
  const [maxChanges, setMaxChanges] = useState<number>(3);
  const [allowAmountReduction, setAllowAmountReduction] = useState<boolean>(true);
  const [recourseResult, setRecourseResult] = useState<CounterfactualRecourseResponse | null>(null);
  const [solvingRecourse, setSolvingRecourse] = useState(false);
  const [recourseError, setRecourseError] = useState<string | null>(null);

  const [sweepFeature, setSweepFeature] = useState<"merchant_risk_score" | "velocity_score" | "amount_usd" | "cvv_retry_count" | "hours_since_last_txn">("merchant_risk_score");
  const [sweepResult, setSweepResult] = useState<BatchSweepResponse | null>(null);
  const [sweeping, setSweeping] = useState(false);
  const [sweepError, setSweepError] = useState<string | null>(null);

  const runBatchSweep = async (basePayload: TransactionSimulationInput, driver: typeof sweepFeature) => {
    setSweeping(true);
    setSweepError(null);
    try {
      const gridValues: Record<typeof sweepFeature, number[]> = {
        merchant_risk_score: [5, 10, 15, 25, 35, 45, 55, 65, 75, 85, 95],
        velocity_score: [0, 5, 10, 20, 30, 40, 55, 70, 85, 100, 120],
        amount_usd: [15, 35, 75, 150, 300, 500, 1000, 2000, 4000, 7500, 12000],
        cvv_retry_count: [0, 1, 2, 3, 4, 5],
        hours_since_last_txn: [0.1, 0.5, 1, 2, 4, 8, 12, 24, 48, 96, 200],
      };
      const vals = gridValues[driver];
      const items = vals.map((v) => ({ ...basePayload, [driver]: v }));
      const labels = vals.map((v) => `${driver}=${v}`);
      const res = await api.scoreSweep(items, labels);
      setSweepResult(res);
    } catch (e) {
      setSweepError(e instanceof Error ? e.message : "Batch sensitivity sweep request failed");
    } finally {
      setSweeping(false);
    }
  };

  const catLevels = overview.kpis.surrogate.cat_levels;
  const safetyBufferTarget = cfValidation.surrogate_fidelity?.calibrated_safety_buffers?.local_boundary_5pct_discordance_target;

  const runScore = async (
    payload: TransactionSimulationInput,
    modeOverride?: V2InferenceMode,
  ) => {
    const activeMode = modeOverride ?? inferenceMode;
    setScoring(true);
    setError(null);
    setRecourseResult(null);
    if (activeMode !== "SURROGATE_LGBM_GAM") {
      // Clear stale surrogate probabilities synchronously before FULL_ENSEMBLE / unavailable calls.
      setResult(null);
      setV2ScoreMeta(null);
    }
    try {
      const res = await v2Api.score({ mode: activeMode, transaction: payload });
      const d = res.data;
      const activeFlags = [
        payload.is_foreign_transaction,
        payload.used_vpn,
        payload.ip_country_mismatch,
        payload.billing_shipping_mismatch,
        payload.is_ai_generated_scam_attempt,
      ].filter(Boolean).length;
      setV2ScoreMeta({ data: d, latencyMs: res.latencyMs });
      setResult({
        is_surrogate_simulation: true,
        simulation_notice: d.limitations[0] ?? overview.kpis.surrogate.simulation_disclaimer,
        risk_tier: d.risk_category,
        blended_probability: d.fraud_probability,
        lgb_surrogate_prob: d.lgb_surrogate_prob ?? d.fraud_probability,
        spline_gam_prob: d.spline_gam_prob ?? d.fraud_probability,
        base_logit: d.base_logit ?? 0,
        predicted_logit: d.predicted_logit ?? 0,
        active_risk_flags: activeFlags,
        top_contributors: d.top_contributors ?? [],
        surrogate_oof_auc: d.approximation_oof_auc,
        slot1_benchmark_oof_auc: d.slot1_reference_oof_auc,
      });
    } catch (e) {
      setResult(null);
      setV2ScoreMeta(null);
      if (e instanceof V2ApiError) {
        setError(`[${e.status} ${e.code}] ${e.message}`);
      } else {
        setError(e instanceof Error ? e.message : "Failed to score transaction via /api/v2/score");
      }
    } finally {
      setScoring(false);
    }
  };

  const runCounterfactual = async () => {
    setSolvingRecourse(true);
    setRecourseError(null);
    try {
      const res = await api.counterfactual({
        transaction: form,
        target_probability: targetProb,
        max_changes: maxChanges,
        allow_amount_reduction: allowAmountReduction,
      });
      setRecourseResult(res);
    } catch (e) {
      setRecourseError(e instanceof Error ? e.message : "Failed to solve counterfactual recourse");
    } finally {
      setSolvingRecourse(false);
    }
  };

  useEffect(() => {
    if (initialPreset) {
      setForm(initialPreset.input);
      setActiveLabel(initialPreset.label);
      void runScore(initialPreset.input);
    } else {
      void runScore(DEFAULT_HIGH_RISK);
    }
  }, [initialPreset]);

  const applyPreset = (input: TransactionSimulationInput, label: string) => {
    setForm(input);
    setActiveLabel(label);
    void runScore(input);
  };

  const shapReversed = result ? [...result.top_contributors].reverse() : [];

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-700/40 pb-4">
        <span className="mono-num text-[11px] font-semibold uppercase tracking-widest text-amber-400">
          ENV 06 · LIVE SIMULATION & SURROGATE TREESHAP INFERENCE
        </span>
        <h2 className="font-display nx-heading mt-1 text-2xl font-bold tracking-tight">
          Interactive Transaction Sandbox & Log-Odds Decomposition
        </h2>
        <div className="mt-3 flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-400">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <p>
            <strong className="font-semibold">[Synthetic Simulation]</strong>{" "}
            {overview.kpis.surrogate.simulation_disclaimer}
          </p>
        </div>
      </header>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-700/40 bg-slate-900/30 p-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="nx-muted font-semibold">Inference Mode (POST /api/v2/score):</span>
          <button
            type="button"
            onClick={() => {
              setInferenceMode("SURROGATE_LGBM_GAM");
              void runScore(form, "SURROGATE_LGBM_GAM");
            }}
            className={`mono-num rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              inferenceMode === "SURROGATE_LGBM_GAM"
                ? "border-violet-500/50 bg-violet-500/15 text-violet-300"
                : "nx-panel-alt nx-muted"
            }`}
          >
            SURROGATE_LGBM_GAM [SIMULATED]
          </button>
          <button
            type="button"
            onClick={() => {
              setResult(null);
              setV2ScoreMeta(null);
              setInferenceMode("FULL_ENSEMBLE");
              void runScore(form, "FULL_ENSEMBLE");
            }}
            className={`mono-num rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              inferenceMode === "FULL_ENSEMBLE"
                ? "border-rose-500/50 bg-rose-500/15 text-rose-300"
                : "nx-panel-alt nx-muted"
            }`}
          >
            FULL_ENSEMBLE [UNAVAILABLE]
          </button>
        </div>
        <ProvenancePill
          status={error ? "UNAVAILABLE" : v2ScoreMeta?.data.data_status ?? "SIMULATED"}
          source={v2ScoreMeta ? `ID ${v2ScoreMeta.data.prediction_id.slice(0, 10)} · ${v2ScoreMeta.latencyMs.toFixed(0)}ms` : "/api/v2/score"}
          compact
        />
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <span className="nx-muted text-xs font-semibold">Scenario Presets:</span>
        <button
          type="button"
          onClick={() => applyPreset(DEFAULT_HIGH_RISK, "High-Severity Cross-Border Attack")}
          className="rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-300"
        >
          Cross-Border Attack
        </button>
        <button
          type="button"
          onClick={() => applyPreset(SAFE_HARBOR_PRESET, "Zero-Velocity Safe Harbor")}
          className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300"
        >
          Safe Harbor (vel=0, mrs&lt;13.1)
        </button>
        {archetypes.archetypes_table.map((arch) => (
          <button
            key={arch.cluster_id}
            type="button"
            onClick={() => applyPreset(arch.synthetic_centroid, `Archetype A${arch.cluster_id}: ${arch.descriptor}`)}
            className="nx-panel-alt nx-heading rounded-lg px-3 py-1.5 text-xs font-medium hover:border-cyan-400/50"
          >
            A{arch.cluster_id} Centroid
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="24-Feature Synthetic Transaction Inputs"
          subtitle={`Scenario: ${activeLabel}`}
          badge="Dataset Schema Locked"
          className="xl:col-span-6"
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void runScore(form);
            }}
            className="space-y-4"
          >
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {(
                [
                  ["amount_usd", "Amount ($)", 0.01, 25000, 1],
                  ["merchant_risk_score", "Merchant Risk (0-100)", 0, 100, 0.5],
                  ["velocity_score", "Velocity Score (0-100)", 0, 100, 0.5],
                  ["cvv_retry_count", "CVV Retries (0-5)", 0, 5, 1],
                  ["customer_age", "Customer Age (18-100)", 18, 100, 1],
                  ["txn_count_last_24h", "Txns Last 24h", 0, 50, 1],
                  ["hours_since_last_txn", "Hours Since Last", 0, 500, 0.5],
                  ["account_balance_usd", "Account Balance ($)", 0, 500000, 25],
                  ["distance_from_home_km", "Home Distance (km)", 0, 5000, 1],
                ] as const
              ).map(([field, label, min, max, step]) => (
                <label key={field} className="block text-[11px]">
                  <span className="nx-muted mb-1 block">{label}</span>
                  <input
                    type="number"
                    min={min}
                    max={max}
                    step={step}
                    value={form[field]}
                    onChange={(e) => setForm({ ...form, [field]: Number(e.target.value) })}
                    className="mono-num nx-panel-alt nx-heading w-full rounded-md px-2.5 py-1.5 text-xs outline-none focus:border-cyan-400"
                  />
                </label>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {(
                [
                  ["merchant_category", "Merchant Category"],
                  ["auth_method", "Auth Method"],
                  ["channel", "Channel"],
                  ["card_type", "Card Network"],
                  ["device_type", "Device Type"],
                ] as const
              ).map(([field, label]) => (
                <label key={field} className="block text-[11px]">
                  <span className="nx-muted mb-1 block">{label}</span>
                  <select
                    value={form[field]}
                    onChange={(e) => setForm({ ...form, [field]: e.target.value })}
                    className="nx-panel-alt nx-heading w-full rounded-md px-2 py-1.5 text-xs outline-none focus:border-cyan-400"
                  >
                    {(catLevels[field] ?? []).map((opt) => (
                      <option key={opt} value={opt}>{opt}</option>
                    ))}
                  </select>
                </label>
              ))}

              <label className="block text-[11px]">
                <span className="nx-muted mb-1 block">Prior Disputes (0-20)</span>
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={form.prior_disputes}
                  onChange={(e) => setForm({ ...form, prior_disputes: Number(e.target.value) })}
                  className="mono-num nx-panel-alt nx-heading w-full rounded-md px-2.5 py-1.5 text-xs outline-none focus:border-cyan-400"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
              {(
                [
                  ["is_foreign_transaction", "Foreign Txn"],
                  ["is_new_merchant", "New Merchant"],
                  ["used_vpn", "Used VPN"],
                  ["ip_country_mismatch", "IP Country Mismatch"],
                  ["billing_shipping_mismatch", "Billing Mismatch"],
                  ["is_ai_generated_scam_attempt", "AI Scam Attempt"],
                ] as const
              ).map(([field, label]) => (
                <label key={field} className="nx-panel-alt flex cursor-pointer items-center gap-2 rounded-lg px-2.5 py-2 text-xs">
                  <input
                    type="checkbox"
                    checked={form[field]}
                    onChange={(e) => setForm({ ...form, [field]: e.target.checked })}
                    className="accent-cyan-400"
                  />
                  <span className="nx-heading">{label}</span>
                </label>
              ))}
            </div>

            <button
              type="submit"
              disabled={scoring}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-60"
            >
              <Play className="h-4 w-4" />
              {scoring ? "Computing /api/v2/score..." : `Execute ${inferenceMode} & TreeSHAP`}
            </button>
            {error && (
              <div role="alert" className="space-y-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
                <p>{error}</p>
                {inferenceMode === "FULL_ENSEMBLE" && (
                  <button
                    type="button"
                    onClick={() => {
                      setInferenceMode("SURROGATE_LGBM_GAM");
                      void runScore(form, "SURROGATE_LGBM_GAM");
                    }}
                    className="rounded-lg border border-violet-400/50 bg-violet-500/20 px-2.5 py-1 text-[11px] font-semibold text-violet-200"
                  >
                    Switch Back to SURROGATE_LGBM_GAM [SIMULATED]
                  </button>
                )}
              </div>
            )}
          </form>
        </PanelCard>

        <div className="space-y-6 xl:col-span-6">
          {result && (
            <>
              <PanelCard
                title="Surrogate Assessment Output"
                subtitle={result.risk_tier}
                badge="Synthetic Simulation"
                badgeTone="amber"
              >
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="nx-panel-alt rounded-xl p-3">
                    <div className="nx-muted text-[10px]">Blended Prob</div>
                    <div className="mono-num mt-0.5 text-xl font-bold text-cyan-400">
                      {(result.blended_probability * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="nx-panel-alt rounded-xl p-3">
                    <div className="nx-muted text-[10px]">LGB / Spline-GAM</div>
                    <div className="mono-num nx-heading mt-0.5 text-sm font-semibold">
                      {(result.lgb_surrogate_prob * 100).toFixed(2)}% / {(result.spline_gam_prob * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="nx-panel-alt rounded-xl p-3">
                    <div className="nx-muted text-[10px]">Predicted Logit</div>
                    <div className="mono-num mt-0.5 text-lg font-bold text-amber-400">
                      {result.predicted_logit >= 0 ? `+${result.predicted_logit.toFixed(2)}` : result.predicted_logit.toFixed(2)}
                    </div>
                  </div>
                  <div className="nx-panel-alt rounded-xl p-3">
                    <div className="nx-muted text-[10px]">Active Flags</div>
                    <div className="mono-num nx-heading mt-0.5 text-xl font-bold">{result.active_risk_flags} / 5</div>
                  </div>
                </div>
              </PanelCard>

              <PanelCard
                title="Live Transaction TreeSHAP Attribution (Plotly)"
                subtitle={`Base logit = ${result.base_logit.toFixed(4)} · Amber increases risk, Emerald reduces risk`}
                badge="Top 12 Feature Contributions"
                badgeTone="violet"
              >
                <PlotlyChart
                  theme={theme}
                  height={335}
                  data={[
                    {
                      type: "bar",
                      orientation: "h",
                      y: shapReversed.map((c) => `${c.feature}=${c.value}`),
                      x: shapReversed.map((c) => c.shap_logit),
                      marker: {
                        color: shapReversed.map((c) => (c.shap_logit >= 0 ? "#f59e0b" : "#10b981")),
                      },
                    },
                  ]}
                  layout={{
                    xaxis: { title: "SHAP Logit Contribution" },
                    margin: { l: 175, r: 18, t: 10, b: 42 },
                  }}
                />
                <div className="nx-muted mt-2 flex items-center gap-1.5 text-[11px]">
                  <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
                  <span>
                    Pickle-free pure NumPy B-Spline + LightGBM Fold-0 TreeSHAP ({result.surrogate_oof_auc.toFixed(6)} OOF vs Slot 1 {result.slot1_benchmark_oof_auc.toFixed(6)}).
                  </span>
                </div>
              </PanelCard>
            </>
          )}
        </div>
      </div>

      <PanelCard
        title="Constrained Counterfactual Recourse Solver"
        subtitle="Explore minimal policy-valid changes needed to lower surrogate risk below target threshold"
        badge="Synthetic Simulation · Guardrails Enforced"
        badgeTone="emerald"
      >
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-700/40 p-3 text-xs">
            <label className="block text-[11px]">
              <span className="nx-muted mb-1 block">Target Operating Threshold</span>
              <select
                aria-label="Counterfactual Target Threshold"
                value={String(targetProb)}
                onChange={(e) => setTargetProb(Number(e.target.value))}
                className="mono-num nx-panel-alt nx-heading rounded-lg px-2.5 py-1.5 text-xs outline-none focus:border-cyan-400"
              >
                <option value="0.37622">Top 1% Alert Tier (&lt; 37.62%)</option>
                <option value="0.26817">F1-Optimal Review (&lt; 26.82%)</option>
                {typeof safetyBufferTarget === "number" && (
                  <option value={String(safetyBufferTarget)}>
                    Conservative Safety Buffer (&lt; {(safetyBufferTarget * 100).toFixed(2)}% · &le;5% Slot-1 Risk)
                  </option>
                )}
                <option value="0.06137">Top 5% Watch Tier (&lt; 6.14%)</option>
              </select>
            </label>

            <label className="block text-[11px]">
              <span className="nx-muted mb-1 block">Max Edits</span>
              <select
                aria-label="Counterfactual Max Edits"
                value={String(maxChanges)}
                onChange={(e) => setMaxChanges(Number(e.target.value))}
                className="mono-num nx-panel-alt nx-heading rounded-lg px-2.5 py-1.5 text-xs outline-none focus:border-cyan-400"
              >
                <option value="1">1 Change</option>
                <option value="2">Up to 2 Changes</option>
                <option value="3">Up to 3 Changes</option>
                <option value="4">Up to 4 Changes</option>
              </select>
            </label>

            <label className="nx-panel-alt mt-4 flex cursor-pointer items-center gap-2 rounded-lg px-3 py-1.5 text-xs">
              <input
                type="checkbox"
                checked={allowAmountReduction}
                onChange={(e) => setAllowAmountReduction(e.target.checked)}
                className="accent-cyan-400"
              />
              <span className="nx-heading">Allow Ticket Reduction (amount_usd)</span>
            </label>

            <button
              type="button"
              onClick={() => void runCounterfactual()}
              disabled={solvingRecourse}
              className="mt-4 inline-flex items-center gap-2 rounded-xl bg-emerald-400 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-emerald-300 disabled:opacity-60 sm:ml-auto"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {solvingRecourse ? "Solving Verified Recourse..." : "Solve Minimal Recourse"}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="inline-flex items-center gap-1 rounded-md border border-violet-500/35 bg-violet-500/10 px-2.5 py-1 text-violet-300">
              <Lock className="h-3 w-3" />
              Immutable: customer_age, card_age_months, prior_disputes, is_ai_generated_scam_attempt
            </span>
            <span className="inline-flex items-center gap-1 rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-cyan-300">
              <ShieldAlert className="h-3 w-3" />
              Security Policy: Monotonic authentication step-up only (never weakens verification)
            </span>
          </div>

          {recourseError && <p className="text-xs text-rose-400">{recourseError}</p>}

          {recourseResult && (
            <div className="space-y-3">
              <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-300">
                <p>
                  <strong>[Synthetic Simulation]</strong> {recourseResult.simulation_notice}
                </p>
                <p className="mt-1.5 flex items-start gap-1.5 text-[11px] text-rose-300">
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>
                    <strong>Non-Causal Caveat:</strong> {recourseResult.epistemic_warning}
                  </span>
                </p>
              </div>

              {recourseResult.already_below_threshold ? (
                <div className="flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3 text-xs text-emerald-300">
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                  <span>
                    Baseline score (
                    <span className="mono-num font-bold">
                      {(recourseResult.baseline.blended_probability * 100).toFixed(2)}%
                    </span>
                    ) is already below target threshold (
                    <span className="mono-num">{(recourseResult.target_probability * 100).toFixed(2)}%</span>) — zero remediation needed.
                  </span>
                </div>
              ) : recourseResult.candidates.length === 0 ? (
                <p className="nx-muted text-xs">
                  No valid policy-constrained counterfactual path within {maxChanges} changes reduces risk under immutable locks.
                </p>
              ) : (
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                  {recourseResult.candidates.map((cand) => (
                    <div key={cand.rank} className="nx-panel-alt flex flex-col justify-between rounded-xl p-4 text-xs">
                      <div className="space-y-2.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="mono-num font-bold text-cyan-400">
                            Path #{cand.rank} ({cand.n_changes} {cand.n_changes === 1 ? "edit" : "edits"})
                          </span>
                          <span
                            className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                              cand.crosses_target
                                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                                : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                            }`}
                          >
                            {cand.crosses_target ? "Crosses Target" : "Best Risk Reduction"}
                          </span>
                        </div>

                        <div className="flex items-baseline gap-2">
                          <span className="mono-num nx-muted">
                            {(recourseResult.baseline.blended_probability * 100).toFixed(2)}%
                          </span>
                          <ArrowRight className="h-3.5 w-3.5 text-cyan-400" />
                          <span className="mono-num text-base font-bold text-emerald-400">
                            {(cand.resulting_probability * 100).toFixed(2)}%
                          </span>
                          <span className="mono-num text-[11px] text-emerald-400">
                            (-{(cand.probability_drop * 100).toFixed(2)} pp)
                          </span>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                          <span className="mono-num rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 text-cyan-300">
                            {cand.folds_below_target}/5 folds &lt; thr (&sigma;={cand.fold_std.toFixed(3)})
                          </span>
                          {cand.slot1_discordance_risk_pct !== null && (
                            <span
                              className={`mono-num rounded border px-1.5 py-0.5 ${
                                cand.conservative_margin_safe
                                  ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                                  : "border-amber-500/35 bg-amber-500/10 text-amber-300"
                              }`}
                            >
                              Slot-1 risk: {cand.slot1_discordance_risk_pct.toFixed(2)}%
                            </span>
                          )}
                        </div>

                        <div className="space-y-1.5 border-t border-slate-700/40 pt-2">
                          {cand.changes.map((chg, cIdx) => (
                            <div key={`${cand.rank}-${chg.feature}-${cIdx}`} className="rounded-lg border border-slate-700/35 p-2">
                              <div className="flex items-center justify-between gap-2">
                                <span className="mono-num nx-heading font-semibold">{chg.feature}</span>
                                <span className="mono-num text-[11px] text-cyan-400">
                                  &rarr; {(chg.step_blended_probability * 100).toFixed(2)}%
                                </span>
                              </div>
                              <div className="mono-num nx-muted mt-0.5 text-[11px]">
                                {chg.from_value} &rarr; <span className="text-emerald-300">{chg.to_value}</span>
                              </div>
                              <div className="nx-muted mt-0.5 text-[10px]">{chg.action_rationale}</div>
                            </div>
                          ))}
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => applyPreset(cand.remediated_transaction, `Recourse Path #${cand.rank} (${activeLabel})`)}
                        className="mt-3 w-full rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-500/25"
                      >
                        Apply Path #{cand.rank} &amp; Re-Run TreeSHAP
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </PanelCard>

      <PanelCard
        title="Vectorized Batch Surrogate Sensitivity Sweep (/api/score/sweep)"
        subtitle="Sweep a single behavioral or risk driver across this transaction in one vectorized 5-fold pass"
        badge="Synthetic Simulation · Batch Telemetry"
        badgeTone="cyan"
      >
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <label className="text-xs">
              <span className="nx-muted mr-2">Sweep Axis:</span>
              <select
                aria-label="Sweep Axis Feature"
                value={sweepFeature}
                onChange={(e) => setSweepFeature(e.target.value as typeof sweepFeature)}
                className="mono-num nx-panel-alt nx-heading rounded-lg px-2.5 py-1.5 text-xs outline-none focus:border-cyan-400"
              >
                <option value="merchant_risk_score">merchant_risk_score (5..95)</option>
                <option value="velocity_score">velocity_score (0..120)</option>
                <option value="amount_usd">amount_usd ($15..$12k)</option>
                <option value="cvv_retry_count">cvv_retry_count (0..5)</option>
                <option value="hours_since_last_txn">hours_since_last_txn (0.1h..200h)</option>
              </select>
            </label>

            <button
              type="button"
              disabled={sweeping}
              onClick={() => void runBatchSweep(form, sweepFeature)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-500/45 bg-cyan-500/20 px-4 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-500/30 disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" />
              {sweeping ? "Running Vectorized Sweep..." : "Run Sensitivity Sweep"}
            </button>

            {sweepResult && (
              <span className="mono-num nx-muted text-[11px] sm:ml-auto">
                {sweepResult.total_items} scenarios in {sweepResult.latency_ms.toFixed(1)} ms · Mean{" "}
                {(sweepResult.mean_probability * 100).toFixed(2)}%
              </span>
            )}
          </div>

          {sweepError && (
            <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              Batch sweep UNAVAILABLE{sweepResult ? " (showing STALE prior curve)" : ""}: {sweepError}
            </div>
          )}

          {sweepResult && (
            <PlotlyChart
              theme={theme}
              height={265}
              data={[
                {
                  type: "scatter",
                  mode: "lines+markers",
                  name: "Blended Surrogate %",
                  x: sweepResult.results.map((r) => r.label.split("=")[1] ?? r.label),
                  y: sweepResult.results.map((r) => Number((r.blended_probability * 100).toFixed(2))),
                  line: { color: "#00e5ff", width: 2.8 },
                },
                {
                  type: "scatter",
                  mode: "lines",
                  name: "Fold Max %",
                  x: sweepResult.results.map((r) => r.label.split("=")[1] ?? r.label),
                  y: sweepResult.results.map((r) => Number((r.fold_max_prob * 100).toFixed(2))),
                  line: { color: "#f59e0b", width: 1.3, dash: "dot" },
                },
                {
                  type: "scatter",
                  mode: "lines",
                  name: "Fold Min %",
                  x: sweepResult.results.map((r) => r.label.split("=")[1] ?? r.label),
                  y: sweepResult.results.map((r) => Number((r.fold_min_prob * 100).toFixed(2))),
                  line: { color: "#10b981", width: 1.3, dash: "dot" },
                },
              ]}
              layout={{
                xaxis: { title: sweepFeature },
                yaxis: { title: "Fraud Risk (%)" },
                shapes: [
                  { type: "line", x0: 0, x1: 1, xref: "paper", y0: 26.817, y1: 26.817, line: { color: "#f43f5e", width: 1.2, dash: "dash" } },
                  { type: "line", x0: 0, x1: 1, xref: "paper", y0: 16.56, y1: 16.56, line: { color: "#10b981", width: 1.2, dash: "dash" } },
                ],
                margin: { l: 55, r: 16, t: 12, b: 48 },
              }}
            />
          )}
        </div>
      </PanelCard>

      <PanelCard
        title="Milestone 2 · Counterfactual Stability & Surrogate Error Lab"
        subtitle={`${cfValidation.surrogate_fidelity?.n_oof_rows != null ? `${cfValidation.surrogate_fidelity.n_oof_rows.toLocaleString()}-row` : "UNAVAILABLE"} Surrogate-vs-Slot-1 concordance + ${cfValidation.policy_benchmarks[0]?.n_cohort != null ? `${cfValidation.policy_benchmarks[0].n_cohort}-profile` : "UNAVAILABLE"} counterfactual policy benchmark`}
        badge={
          cfValidation.surrogate_fidelity?.spearman_rho != null
            ? `Spearman ρ=${cfValidation.surrogate_fidelity.spearman_rho.toFixed(4)}`
            : "Spearman ρ UNAVAILABLE"
        }
        badgeTone="violet"
      >
        {(() => {
          const defPolicy = cfValidation.policy_benchmarks[0];
          const rel5 = (defPolicy?.stability as { rel_sigma_5pct?: { threshold_preservation_pct?: number } })?.rel_sigma_5pct;
          return (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                <StatTile
                  label="Cohort Feasibility"
                  value={defPolicy?.feasibility_pct != null ? `${defPolicy.feasibility_pct.toFixed(1)}%` : "UNAVAILABLE"}
                  detail={
                    defPolicy?.n_feasible != null && defPolicy?.n_cohort != null
                      ? `${defPolicy.n_feasible}/${defPolicy.n_cohort} high-risk profiles (median ${defPolicy.median_edits ?? "N/A"} edit)`
                      : "Cohort counts UNAVAILABLE"
                  }
                  tone="emerald"
                />
                <StatTile
                  label="5/5 Cross-Fold Unanimous"
                  value={defPolicy?.unanimous_5of5_folds_pct != null ? `${defPolicy.unanimous_5of5_folds_pct.toFixed(2)}%` : "UNAVAILABLE"}
                  detail={defPolicy?.mean_interfold_std != null ? `Mean inter-fold σ = ${defPolicy.mean_interfold_std.toFixed(4)}` : "Mean inter-fold σ UNAVAILABLE"}
                  tone="cyan"
                />
                <StatTile
                  label="±5% Perturbation Preservation"
                  value={rel5?.threshold_preservation_pct != null ? `${rel5.threshold_preservation_pct.toFixed(2)}%` : "UNAVAILABLE"}
                  detail="Remediated paths staying below τ under noise"
                  tone="amber"
                />
                <StatTile
                  label="Invariant Security Audit"
                  value={`${cfValidation.safety_audit.total_immutable_violations + cfValidation.safety_audit.total_security_downgrades}`}
                  detail="Immutable field edits & auth downgrades"
                  tone="violet"
                />
              </div>

              <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
                <div className="nx-panel-alt rounded-xl p-3 xl:col-span-6">
                  <div className="nx-heading mb-1 text-xs font-semibold">
                    Surrogate Bin vs Empirical Slot-1 Exceedance Risk P(Slot-1 &ge; 0.26817)
                  </div>
                  <p className="nx-muted mb-2 text-[11px]">
                    Calibrated 5% discordance safety buffer:{" "}
                    <span className="mono-num font-semibold text-emerald-400">
                      {safetyBufferTarget != null ? safetyBufferTarget.toFixed(4) : "UNAVAILABLE"}
                    </span>{" "}
                    (vs nominal F1-Optimal 0.26817, MAE {cfValidation.surrogate_fidelity?.mae != null ? cfValidation.surrogate_fidelity.mae.toFixed(5) : "UNAVAILABLE"})
                  </p>
                  <PlotlyChart
                    theme={theme}
                    height={265}
                    data={[
                      {
                        type: "bar",
                        name: "Slot-1 Exceeds 0.26817 (%)",
                        x: cfValidation.approximation_bins.map((b) => b.bin_label),
                        y: cfValidation.approximation_bins.map((b) => b.slot1_exceeds_f1_pct),
                        marker: {
                          color: cfValidation.approximation_bins.map((b) =>
                            b.prob_high <= 0.19 ? "#10b981" : b.prob_high <= 0.27 ? "#f59e0b" : "#f43f5e",
                          ),
                        },
                      },
                    ]}
                    layout={{
                      yaxis: { title: "P(Slot-1 ≥ 0.26817) %" },
                      margin: { l: 55, r: 16, t: 10, b: 68 },
                    }}
                  />
                </div>

                <div className="nx-panel-alt overflow-x-auto rounded-xl p-3 xl:col-span-6">
                  <div className="nx-heading mb-2 text-xs font-semibold">
                    Constrained Policy Benchmarks (Strict Safety Guardrails Enforced)
                  </div>
                  <table className="w-full text-left text-xs">
                    <thead className="nx-muted border-b border-slate-700/50 text-[10px] uppercase">
                      <tr>
                        <th className="py-1.5 pr-2">Policy</th>
                        <th className="py-1.5 pr-2">Feasible</th>
                        <th className="py-1.5 pr-2">Mean Edits</th>
                        <th className="py-1.5 pr-2">5/5 Folds</th>
                        <th className="py-1.5">Fold σ</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/40">
                      {cfValidation.policy_benchmarks.map((p) => (
                        <tr key={p.policy_name}>
                          <td className="nx-heading py-1.5 pr-2 font-medium">{p.policy_name}</td>
                          <td className="mono-num py-1.5 pr-2 text-emerald-400">{p.feasibility_pct.toFixed(1)}%</td>
                          <td className="mono-num nx-heading py-1.5 pr-2">{p.mean_edits?.toFixed(3) ?? "—"}</td>
                          <td className="mono-num py-1.5 pr-2 text-cyan-400">{p.unanimous_5of5_folds_pct.toFixed(2)}%</td>
                          <td className="mono-num nx-muted py-1.5">{p.mean_interfold_std?.toFixed(4) ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>

                  {defPolicy?.action_frequencies?.length > 0 && (
                    <div className="mt-3 border-t border-slate-700/40 pt-2">
                      <div className="nx-muted mb-1.5 text-[10px] font-semibold uppercase tracking-wider">
                        Dominant Remediations (Zero Immutable / Security Violations)
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {defPolicy.action_frequencies.slice(0, 5).map((af) => (
                          <span
                            key={af.feature}
                            className="mono-num rounded-md border border-slate-700/60 px-2 py-0.5 text-[10px] text-cyan-300"
                          >
                            {af.feature}: {af.share_pct.toFixed(1)}%
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          );
        })()}
      </PanelCard>
    </div>
  );
}
