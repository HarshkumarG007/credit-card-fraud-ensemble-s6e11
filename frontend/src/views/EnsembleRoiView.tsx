import { useEffect, useState } from "react";
import { PanelCard, StatTile } from "../components/PanelCard";
import { PlotlyChart } from "../components/PlotlyChart";
import { api } from "../api";
import type {
  ForensicsXaiResponse,
  ThemeMode,
  ThresholdSimulationResponse,
  ThresholdsResponse,
} from "../types";

interface EnsembleRoiViewProps {
  forensics: ForensicsXaiResponse;
  thresholds: ThresholdsResponse;
  theme: ThemeMode;
}

const PRESETS = [
  { label: "Top 0.50% Precision", rate: 0.5 },
  { label: "Top 1.00% Balanced", rate: 1.0 },
  { label: "F1-Optimal (1.44%)", rate: 1.4417 },
  { label: "Top 5.00% Recall", rate: 5.0 },
];

export function EnsembleRoiView({ forensics, thresholds, theme }: EnsembleRoiViewProps) {
  const { track9_model_disagreement: t9, track11_calibration_science: t11 } = forensics;

  const [alertRate, setAlertRate] = useState<number>(1.4417);
  const [reviewCost, setReviewCost] = useState<number>(12.0);
  const [recoveryRate, setRecoveryRate] = useState<number>(0.85);
  const [simResult, setSimResult] = useState<ThresholdSimulationResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    const t = setTimeout(() => {
      void api
        .simulateThreshold({
          alert_rate_pct: alertRate,
          manual_review_cost_usd: reviewCost,
          recovery_rate: recoveryRate,
        })
        .then((res) => {
          if (!cancelled) setSimResult(res);
        })
        .catch(() => {
          // Retain last known good simulation result cleanly
        });
    }, 100);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [alertRate, reviewCost, recoveryRate]);

  const s1Cal = t11.model_calibration_profiles.find((m) => m.model === "Slot1_Ensemble");
  const nnCal = t11.model_calibration_profiles.find((m) => m.model === "nn_emb_ve");
  const oc = thresholds.operating_points;

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-700/40 pb-4">
        <span className="mono-num text-[11px] font-semibold uppercase tracking-widest text-emerald-400">
          ENV 05 · ENSEMBLE INTELLIGENCE, CALIBRATION & QUEUE ROI STUDIO
        </span>
        <h2 className="font-display nx-heading mt-1 text-2xl font-bold tracking-tight">
          Six-Family Complementarity, Reliability & Operational Threshold Optimizer
        </h2>
      </header>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Interactive Decision Policy & Financial ROI Controls"
          subtitle={`Live synchronized simulation honoring manual_review_cost_usd & recovery_rate over $${thresholds.summary.total_fraud_dollars.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} exposure`}
          badge="Fixed Contract /api/simulate-threshold"
          badgeTone="cyan"
          className="xl:col-span-5"
        >
          <div className="mb-4 flex flex-wrap gap-1.5">
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setAlertRate(p.rate)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                  Math.abs(alertRate - p.rate) < 0.05
                    ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40"
                    : "nx-panel-alt nx-muted"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="space-y-4">
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="nx-alert-slider" className="nx-heading font-medium">Review Queue Capacity</label>
                <span className="mono-num font-bold text-cyan-400">{alertRate.toFixed(2)}%</span>
              </div>
              <input
                id="nx-alert-slider"
                type="range"
                min={0.25}
                max={15.0}
                step={0.05}
                value={alertRate}
                onChange={(e) => setAlertRate(Number(e.target.value))}
                className="mt-2 w-full accent-cyan-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="nx-cost-slider" className="nx-heading font-medium">Analyst Review Cost / Alert</label>
                <span className="mono-num font-bold text-amber-400">${reviewCost.toFixed(2)}</span>
              </div>
              <input
                id="nx-cost-slider"
                type="range"
                min={1}
                max={50}
                step={1}
                value={reviewCost}
                onChange={(e) => setReviewCost(Number(e.target.value))}
                className="mt-2 w-full accent-amber-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="nx-rec-slider" className="nx-heading font-medium">Fraud Loss Recovery Rate</label>
                <span className="mono-num font-bold text-emerald-400">{Math.round(recoveryRate * 100)}%</span>
              </div>
              <input
                id="nx-rec-slider"
                type="range"
                min={0.2}
                max={1.0}
                step={0.05}
                value={recoveryRate}
                onChange={(e) => setRecoveryRate(Number(e.target.value))}
                className="mt-2 w-full accent-emerald-400"
              />
            </div>
          </div>

          {simResult && (
            <div className="mt-5 grid grid-cols-2 gap-3 border-t border-slate-700/40 pt-4 text-xs">
              <div className="nx-panel-alt rounded-xl p-3">
                <div className="nx-muted text-[10px]">Net Financial Benefit</div>
                <div className={`mono-num mt-0.5 text-lg font-bold ${simResult.net_financial_benefit_usd >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                  ${Math.round(simResult.net_financial_benefit_usd).toLocaleString()}
                </div>
                <div className="mono-num nx-muted text-[10px]">
                  Saved ${Math.round(simResult.gross_loss_prevented_usd).toLocaleString()} − Ops ${Math.round(simResult.review_ops_cost_usd).toLocaleString()}
                </div>
              </div>
              <div className="nx-panel-alt rounded-xl p-3">
                <div className="nx-muted text-[10px]">ROI Multiple / Cutoff</div>
                <div className="mono-num mt-0.5 text-lg font-bold text-amber-400">
                  {simResult.roi_multiple.toFixed(2)}x
                </div>
                <div className="mono-num nx-muted text-[10px]">
                  Thr {simResult.interpolated_threshold.toFixed(4)} ({simResult.estimated_alerts.toLocaleString()} alerts)
                </div>
              </div>
            </div>
          )}
        </PanelCard>

        <PanelCard
          title="Case Count Recall vs Fraud Dollar Volume Capture (Plotly)"
          subtitle={`Mean fraud ticket $${thresholds.summary.mean_fraud_ticket.toFixed(2)} vs legit $${thresholds.summary.mean_legit_ticket.toFixed(2)}`}
          badge="Track 12 Curve"
          badgeTone="emerald"
          className="xl:col-span-7"
        >
          {simResult && (
            <div className="mb-3 grid grid-cols-3 gap-2.5 text-xs">
              <StatTile label="Precision" value={`${(simResult.precision * 100).toFixed(2)}%`} detail={`${simResult.lift_vs_prior.toFixed(1)}x prior lift`} tone="violet" />
              <StatTile label="Case Recall" value={`${(simResult.recall * 100).toFixed(2)}%`} detail={`TP ${simResult.tp.toLocaleString()} / FN ${simResult.fn.toLocaleString()}`} tone="emerald" />
              <StatTile label="Dollar Capture" value={`${simResult.dollar_capture_rate_pct.toFixed(2)}%`} detail={`$${Math.round(simResult.fraud_dollars_captured).toLocaleString()} captured`} tone="amber" />
            </div>
          )}
          <PlotlyChart
            theme={theme}
            height={265}
            data={[
              {
                type: "scatter",
                mode: "lines+markers",
                name: "Dollar Volume Captured (%)",
                x: oc.map((r) => r.alert_rate_pct),
                y: oc.map((r) => r.dollar_capture_rate_pct),
                line: { color: "#f59e0b", width: 2.5 },
              },
              {
                type: "scatter",
                mode: "lines+markers",
                name: "Case Count Recall (%)",
                x: oc.map((r) => r.alert_rate_pct),
                y: oc.map((r) => r.recall * 100),
                line: { color: "#10b981", width: 2.5 },
              },
              {
                type: "scatter",
                mode: "lines",
                name: "Precision (%)",
                x: oc.map((r) => r.alert_rate_pct),
                y: oc.map((r) => r.precision * 100),
                line: { color: "#00e5ff", width: 2, dash: "dash" },
              },
            ]}
            layout={{
              xaxis: { title: "Alert Queue Capacity (% Reviewed)" },
              yaxis: { title: "Rate (%)" },
              margin: { l: 50, r: 16, t: 12, b: 48 },
            }}
          />
        </PanelCard>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Six-Family Operational Regime Dominance Matrix"
          subtitle={`Spline-GAM rescues ${t9.complementarity_counts.lgb_fn_rescued_by_spline_gam} LGB FNs; CatBoost leads Biometric Auth; Neural models excel in vel=0`}
          badge="Track 9 Complementarity"
          badgeTone="violet"
          className="xl:col-span-7"
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[660px] text-left text-xs">
              <thead>
                <tr className="nx-muted border-b border-slate-700/40 text-[11px] uppercase">
                  <th className="py-2 pr-2">Regime</th>
                  <th className="py-2 pr-2">Slot 1</th>
                  <th className="py-2 pr-2">LGB</th>
                  <th className="py-2 pr-2">CatBoost</th>
                  <th className="py-2 pr-2">Spline-GAM</th>
                  <th className="py-2 pr-2">TabM PLE</th>
                  <th className="py-2">Winner</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/40">
                {t9.regime_auc_comparison.map((r) => (
                  <tr key={r.regime} className="hover:bg-cyan-500/5">
                    <td className="nx-heading py-2 pr-2 font-medium">{r.regime}</td>
                    <td className="mono-num py-2 pr-2 font-semibold text-cyan-400">{r.Slot1_Ensemble.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2">{r.lgb_vd_3seed.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2">{r.cat_vd_3seed.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2">{r.spline_gam_vd.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2">{r.tabm_ple.toFixed(5)}</td>
                    <td className="mono-num py-2 text-violet-400">{r.best_single_family}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </PanelCard>

        <PanelCard
          title="Track 11: 15-Bin Quantile Reliability Calibration"
          subtitle={`Slot 1 slope ${s1Cal?.cal_slope.toFixed(4)} (ECE ${s1Cal?.ece_quantile15.toFixed(5)}) vs raw Neural slope ${nnCal?.cal_slope.toFixed(4)}`}
          badge="Calibration Science"
          className="xl:col-span-5"
        >
          <PlotlyChart
            theme={theme}
            height={300}
            data={[
              {
                type: "scatter",
                mode: "lines+markers",
                name: "Observed Fraud %",
                x: (s1Cal?.reliability_bins ?? []).map((b) => `Q${b.bin + 1}`),
                y: (s1Cal?.reliability_bins ?? []).map((b) => b.empirical_rate * 100),
                line: { color: "#10b981", width: 2.5 },
              },
              {
                type: "scatter",
                mode: "lines",
                name: "Slot 1 Predicted %",
                x: (s1Cal?.reliability_bins ?? []).map((b) => `Q${b.bin + 1}`),
                y: (s1Cal?.reliability_bins ?? []).map((b) => b.mean_pred * 100),
                line: { color: "#00e5ff", width: 2, dash: "dot" },
              },
              {
                type: "scatter",
                mode: "lines",
                name: "Raw NN Predicted %",
                x: (nnCal?.reliability_bins ?? []).map((b) => `Q${b.bin + 1}`),
                y: (nnCal?.reliability_bins ?? []).map((b) => b.mean_pred * 100),
                line: { color: "#f59e0b", width: 1.8 },
              },
            ]}
            layout={{ yaxis: { title: "Probability / Rate (%)" }, margin: { l: 50, r: 14, t: 12, b: 48 } }}
          />
        </PanelCard>
      </div>
    </div>
  );
}
