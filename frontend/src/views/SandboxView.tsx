import { useEffect, useState } from "react";
import { AlertCircle, Play, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { PanelCard } from "../components/PanelCard";
import type {
  ArchetypesResponse,
  OverviewResponse,
  TransactionScoreResponse,
  TransactionSimulationInput,
} from "../types";

interface SandboxViewProps {
  overview: OverviewResponse;
  archetypes: ArchetypesResponse;
  initialPreset: { input: TransactionSimulationInput; label: string } | null;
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

export function SandboxView({ overview, archetypes, initialPreset }: SandboxViewProps) {
  const [form, setForm] = useState<TransactionSimulationInput>(
    initialPreset?.input ?? DEFAULT_HIGH_RISK,
  );
  const [activePresetLabel, setActivePresetLabel] = useState<string>(
    initialPreset?.label ?? "High-Severity Cross-Border Attack",
  );
  const [result, setResult] = useState<TransactionScoreResponse | null>(null);
  const [scoring, setScoring] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const catLevels = overview.kpis.surrogate.cat_levels;

  const runScore = async (payload: TransactionSimulationInput) => {
    setScoring(true);
    setError(null);
    try {
      const res = await api.scoreTransaction(payload);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to score transaction");
    } finally {
      setScoring(false);
    }
  };

  useEffect(() => {
    if (initialPreset) {
      setForm(initialPreset.input);
      setActivePresetLabel(initialPreset.label);
      void runScore(initialPreset.input);
    } else {
      void runScore(DEFAULT_HIGH_RISK);
    }
  }, [initialPreset]);

  const applyPreset = (input: TransactionSimulationInput, label: string) => {
    setForm(input);
    setActivePresetLabel(label);
    void runScore(input);
  };

  const shapChart = result
    ? result.top_contributors.map((c) => ({
        label: `${c.feature}=${c.value}`,
        shap_logit: c.shap_logit,
      }))
    : [];

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-800/80 pb-5">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-amber-400">
          Interactive Surrogate Risk Simulator · [Synthetic Simulation Only]
        </span>
        <h2 className="mt-1 text-2xl font-bold tracking-tight text-white">
          Transaction Sandbox & Live TreeSHAP Attribution
        </h2>
        <div className="mt-3 flex items-start gap-2.5 rounded-lg border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
          <p>
            <strong className="font-semibold">[Synthetic Simulation]</strong>{" "}
            {overview.kpis.surrogate.simulation_disclaimer}
          </p>
        </div>
      </header>

      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold text-slate-400">Scenario Presets:</span>
        <button
          type="button"
          onClick={() => applyPreset(DEFAULT_HIGH_RISK, "High-Severity Cross-Border Attack")}
          className="rounded-lg border border-rose-500/35 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/25"
        >
          Cross-Border Attack
        </button>
        <button
          type="button"
          onClick={() => applyPreset(SAFE_HARBOR_PRESET, "Zero-Velocity Protective Safe Harbor")}
          className="rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25"
        >
          Safe Harbor (vel=0, mrs&lt;13.1)
        </button>
        {archetypes.archetypes_table.map((arch) => (
          <button
            key={arch.cluster_id}
            type="button"
            onClick={() =>
              applyPreset(arch.synthetic_centroid, `Archetype A${arch.cluster_id}: ${arch.descriptor}`)
            }
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-500/40 hover:bg-slate-800"
          >
            A{arch.cluster_id} Centroid
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="24-Feature Synthetic Transaction Inputs"
          subtitle={`Active Scenario: ${activePresetLabel}`}
          badge="Pydantic Bounded"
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
                  ["txn_count_last_24h", "Txns Last 24h", 0, 100, 1],
                  ["hours_since_last_txn", "Hours Since Last", 0, 2000, 0.5],
                  ["account_balance_usd", "Account Balance ($)", 0, 500000, 25],
                  ["distance_from_home_km", "Home Distance (km)", 0, 5000, 1],
                ] as const
              ).map(([field, label, min, max, step]) => (
                <label key={field} className="block text-[11px] text-slate-300">
                  <span className="mb-1 block text-slate-400">{label}</span>
                  <input
                    type="number"
                    min={min}
                    max={max}
                    step={step}
                    value={form[field]}
                    onChange={(e) => setForm({ ...form, [field]: Number(e.target.value) })}
                    className="mono-num w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white focus:border-cyan-400 focus:outline-none"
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
                <label key={field} className="block text-[11px] text-slate-300">
                  <span className="mb-1 block text-slate-400">{label}</span>
                  <select
                    value={form[field]}
                    onChange={(e) => setForm({ ...form, [field]: e.target.value })}
                    className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white focus:border-cyan-400 focus:outline-none"
                  >
                    {(catLevels[field] ?? []).map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                </label>
              ))}

              <label className="block text-[11px] text-slate-300">
                <span className="mb-1 block text-slate-400">Prior Disputes (0-20)</span>
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={form.prior_disputes}
                  onChange={(e) => setForm({ ...form, prior_disputes: Number(e.target.value) })}
                  className="mono-num w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white focus:border-cyan-400 focus:outline-none"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2.5 pt-1 sm:grid-cols-3">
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
                <label
                  key={field}
                  className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-2 text-xs text-slate-200"
                >
                  <input
                    type="checkbox"
                    checked={form[field]}
                    onChange={(e) => setForm({ ...form, [field]: e.target.checked })}
                    className="accent-cyan-400"
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>

            <button
              type="submit"
              disabled={scoring}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-60"
            >
              <Play className="h-4 w-4" />
              {scoring ? "Evaluating Surrogate & TreeSHAP..." : "Run Surrogate Score & Live TreeSHAP"}
            </button>
            {error && <p className="text-xs text-rose-400">{error}</p>}
          </form>
        </PanelCard>

        <div className="space-y-6 xl:col-span-6">
          {result && (
            <>
              <PanelCard
                title="Surrogate Fraud Assessment"
                subtitle={result.risk_tier}
                badge="Synthetic Simulation"
                badgeTone="amber"
              >
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                    <div className="text-[11px] text-slate-400">Blended Prob</div>
                    <div className="mono-num mt-0.5 text-xl font-bold text-cyan-300">
                      {(result.blended_probability * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                    <div className="text-[11px] text-slate-400">LGB / Spline-GAM</div>
                    <div className="mono-num mt-0.5 text-sm font-semibold text-slate-100">
                      {(result.lgb_surrogate_prob * 100).toFixed(2)}% / {(result.spline_gam_prob * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                    <div className="text-[11px] text-slate-400">Predicted Logit</div>
                    <div className="mono-num mt-0.5 text-lg font-bold text-amber-300">
                      {result.predicted_logit >= 0 ? `+${result.predicted_logit.toFixed(2)}` : result.predicted_logit.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                    <div className="text-[11px] text-slate-400">Active Flags</div>
                    <div className="mono-num mt-0.5 text-xl font-bold text-white">{result.active_risk_flags} / 5</div>
                  </div>
                </div>
              </PanelCard>

              <PanelCard
                title="Live Transaction TreeSHAP Log-Odds Contributions"
                subtitle={`Base logit = ${result.base_logit.toFixed(4)} · Orange increases risk, Emerald lowers risk`}
                badge="Top 12 Feature Shifts"
                badgeTone="indigo"
              >
                <div className="h-[340px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={shapChart} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                      <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <YAxis type="category" dataKey="label" width={170} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                        formatter={(v: number) => [v >= 0 ? `+${v.toFixed(4)}` : v.toFixed(4), "SHAP Logit"]}
                      />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Bar dataKey="shap_logit" radius={[0, 4, 4, 0]}>
                        {shapChart.map((entry) => (
                          <Cell key={entry.label} fill={entry.shap_logit >= 0 ? "#f59e0b" : "#10b981"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-2 flex items-center gap-1.5 text-[11px] text-slate-500">
                  <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
                  <span>
                    Pickle-free pure NumPy B-Spline + LightGBM Fold-0 Explainer ({result.surrogate_oof_auc.toFixed(6)} OOF vs Slot 1 {result.slot1_benchmark_oof_auc.toFixed(6)}).
                  </span>
                </div>
              </PanelCard>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
