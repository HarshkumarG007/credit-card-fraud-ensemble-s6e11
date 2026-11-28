import { useEffect, useState } from "react";
import { DollarSign, Gauge, RefreshCw } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { PanelCard, StatTile } from "../components/PanelCard";
import type { ThresholdSimulationResponse, ThresholdsResponse } from "../types";

interface DecisionViewProps {
  thresholds: ThresholdsResponse;
}

const PRESETS = [
  { label: "Top 0.50% Ultra-Precision", rate: 0.5 },
  { label: "Top 1.00% Balanced Desk", rate: 1.0 },
  { label: "F1-Optimal (1.44%)", rate: 1.44 },
  { label: "Top 5.00% High Recall", rate: 5.0 },
];

export function DecisionView({ thresholds }: DecisionViewProps) {
  const [alertRate, setAlertRate] = useState<number>(1.44);
  const [reviewCost, setReviewCost] = useState<number>(12.0);
  const [recoveryRate, setRecoveryRate] = useState<number>(0.85);
  const [simResult, setSimResult] = useState<ThresholdSimulationResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  useEffect(() => {
    let cancelled = false;
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await api.simulateThreshold({
          alert_rate_pct: alertRate,
          avg_investigation_cost_usd: reviewCost,
          recovery_rate: recoveryRate,
        });
        if (!cancelled) {
          setSimResult(res);
        }
      } catch {
        // Keep last valid state on transient error
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }, 120);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [alertRate, reviewCost, recoveryRate]);

  const curveData = thresholds.operating_points.map((op) => ({
    alert_rate_pct: op.alert_rate_pct,
    case_recall_pct: Number((op.recall * 100).toFixed(2)),
    dollar_capture_pct: op.dollar_capture_rate_pct,
    precision_pct: Number((op.precision * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-800/80 pb-5">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
          Track 12 · Operational Queue Capacity & Dollar-Weighted Financial ROI
        </span>
        <h2 className="mt-1 text-2xl font-bold tracking-tight text-white">
          Decision Simulator & Alert Budget Optimizer
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Total fraud volume in training pool: ${thresholds.summary.total_fraud_dollars.toLocaleString()} · Mean fraudulent ticket ${thresholds.summary.mean_fraud_ticket.toFixed(2)} vs legit ${thresholds.summary.mean_legit_ticket.toFixed(2)}
        </p>
      </header>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Operational Policy Controls"
          subtitle="Interpolated live from Slot 1 verified OOF operating grid via POST /api/simulate-threshold"
          badge={loading ? "Updating..." : "Live SQLite Sim"}
          className="xl:col-span-5"
        >
          <div className="mb-4 flex flex-wrap gap-1.5">
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setAlertRate(p.rate)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                  Math.abs(alertRate - p.rate) < 0.05
                    ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                    : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="space-y-5">
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="alert-rate-slider" className="font-medium text-slate-200">
                  Review Queue Capacity (% of Transactions)
                </label>
                <span className="mono-num font-bold text-cyan-300">{alertRate.toFixed(2)}%</span>
              </div>
              <input
                id="alert-rate-slider"
                type="range"
                min={0.25}
                max={15.0}
                step={0.05}
                value={alertRate}
                onChange={(e) => setAlertRate(Number(e.target.value))}
                className="mt-2 w-full accent-cyan-400"
              />
              <div className="mt-1 flex justify-between text-[10px] text-slate-500">
                <span>0.25% (Precision)</span>
                <span>15.0% (Max Recall)</span>
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="review-cost-slider" className="font-medium text-slate-200">
                  Analyst Review Cost / Alert (USD)
                </label>
                <span className="mono-num font-bold text-amber-300">${reviewCost.toFixed(2)}</span>
              </div>
              <input
                id="review-cost-slider"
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
                <label htmlFor="recovery-rate-slider" className="font-medium text-slate-200">
                  Prevented Loss Recovery Rate
                </label>
                <span className="mono-num font-bold text-emerald-300">{Math.round(recoveryRate * 100)}%</span>
              </div>
              <input
                id="recovery-rate-slider"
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
            <div className="mt-5 grid grid-cols-2 gap-2.5 border-t border-slate-800 pt-4 text-xs">
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">Implied Cutoff</div>
                <div className="mono-num mt-0.5 text-base font-bold text-white">
                  {simResult.interpolated_threshold.toFixed(4)}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">Queued Alerts</div>
                <div className="mono-num mt-0.5 text-base font-bold text-cyan-300">
                  {simResult.estimated_alerts.toLocaleString()}
                </div>
              </div>
            </div>
          )}
        </PanelCard>

        <div className="space-y-6 xl:col-span-7">
          {simResult && (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <StatTile
                label="Net Financial Benefit"
                value={`$${Math.round(simResult.net_financial_benefit_usd).toLocaleString()}`}
                detail={`Gross saved $${Math.round(simResult.gross_loss_prevented_usd).toLocaleString()} − $${Math.round(simResult.review_ops_cost_usd).toLocaleString()} ops`}
                accent={simResult.net_financial_benefit_usd >= 0 ? "text-emerald-300" : "text-rose-300"}
              />
              <StatTile
                label="Dollar / Case Capture"
                value={`${simResult.dollar_capture_rate_pct.toFixed(1)}% / ${(simResult.recall * 100).toFixed(1)}%`}
                detail={`Precision ${(simResult.precision * 100).toFixed(1)}% · ${simResult.lift_vs_prior.toFixed(1)}x prior lift`}
                accent="text-cyan-300"
              />
              <StatTile
                label="Operational ROI Multiple"
                value={`${simResult.roi_multiple.toFixed(2)}x`}
                detail={`F1 ${simResult.f1.toFixed(4)} · TP ${simResult.tp.toLocaleString()} / FP ${simResult.fp.toLocaleString()}`}
                accent="text-amber-300"
              />
            </div>
          )}

          <PanelCard
            title="Case Recall vs Fraud Dollar Volume Capture Across Alert Capacity"
            subtitle="Dollar capture exceeds case count recall because Slot 1 prioritizes higher-value fraud tickets ($110.50 mean vs $79.37 legit)"
            badge="Slot 1 Verified Curve"
            badgeTone="emerald"
          >
            <div className="h-[290px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curveData} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis dataKey="alert_rate_pct" tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                    formatter={(v: number) => [`${v.toFixed(2)}%`]}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <ReferenceLine x={alertRate} stroke="#22d3ee" strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="dollar_capture_pct" name="Dollar Volume Captured (%)" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 2.5 }} />
                  <Line type="monotone" dataKey="case_recall_pct" name="Case Count Recall (%)" stroke="#10b981" strokeWidth={2.5} dot={{ r: 2.5 }} />
                  <Line type="monotone" dataKey="precision_pct" name="Alert Precision (%)" stroke="#818cf8" strokeWidth={2} strokeDasharray="4 2" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </PanelCard>
        </div>
      </div>

      <PanelCard
        title="Full Verified Operational Threshold Grid"
        subtitle="Exact SQLite operating points across 699,960 Slot 1 out-of-fold probabilities"
        badge="15 Operating Points"
      >
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                <th className="py-2 pr-3">Alert Capacity</th>
                <th className="py-2 pr-3">Threshold</th>
                <th className="py-2 pr-3">TP</th>
                <th className="py-2 pr-3">FP</th>
                <th className="py-2 pr-3">Precision</th>
                <th className="py-2 pr-3">Recall</th>
                <th className="py-2 pr-3">F1</th>
                <th className="py-2">$ Captured</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {thresholds.operating_points.map((op) => (
                <tr key={op.alert_rate_pct} className="hover:bg-slate-900/40">
                  <td className="mono-num py-2 pr-3 font-semibold text-cyan-300">{op.alert_rate_pct.toFixed(2)}%</td>
                  <td className="mono-num py-2 pr-3 text-slate-300">{op.threshold.toFixed(5)}</td>
                  <td className="mono-num py-2 pr-3 text-emerald-300">{op.tp.toLocaleString()}</td>
                  <td className="mono-num py-2 pr-3 text-rose-300">{op.fp.toLocaleString()}</td>
                  <td className="mono-num py-2 pr-3 text-slate-200">{(op.precision * 100).toFixed(2)}%</td>
                  <td className="mono-num py-2 pr-3 text-slate-200">{(op.recall * 100).toFixed(2)}%</td>
                  <td className="mono-num py-2 pr-3 text-slate-200">{op.f1.toFixed(4)}</td>
                  <td className="mono-num py-2 text-amber-300">
                    ${op.fraud_dollars_captured.toLocaleString()} ({op.dollar_capture_rate_pct.toFixed(1)}%)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-3 flex items-center gap-4 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1"><DollarSign className="h-3.5 w-3.5" /> Dollar capture computed against $1,291,687.48 total training fraud exposure.</span>
          <span className="inline-flex items-center gap-1"><Gauge className="h-3.5 w-3.5" /> Prior base rate = 1.6700%.</span>
          <span className="inline-flex items-center gap-1"><RefreshCw className="h-3.5 w-3.5" /> Zero raw CSV rows queried.</span>
        </div>
      </PanelCard>
    </div>
  );
}
