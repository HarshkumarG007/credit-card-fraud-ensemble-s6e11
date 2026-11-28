import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PanelCard, StatTile } from "../components/PanelCard";
import type { ForensicsXaiResponse } from "../types";

interface ForensicsViewProps {
  forensics: ForensicsXaiResponse;
}

export function ForensicsView({ forensics }: ForensicsViewProps) {
  const {
    track7_error_forensics: t7,
    track8_xai: t8,
    track9_model_disagreement: t9,
    track11_calibration_science: t11,
  } = forensics;

  const [xaiMode, setXaiMode] = useState<"shap" | "perm">("shap");
  const aleKeys = Object.keys(t8.pdp_and_ale);
  const [selectedAleFeature, setSelectedAleFeature] = useState<string>(aleKeys[0] ?? "merchant_risk_score");

  const globalShapTop = t8.global_mean_abs_shap.slice(0, 12);
  const permTop = t8.permutation_auc_importance.slice(0, 12);
  const aleData = t8.pdp_and_ale[selectedAleFeature]?.ale ?? [];
  const fnShifts = t7.feature_shifts_fn_tp_fp_tn.slice(0, 10);

  // Merge Slot1 and NN reliability bins by bin index (0..14) for clean calibration contrast
  const s1Cal = t11.model_calibration_profiles.find((m) => m.model === "Slot1_Ensemble");
  const nnCal = t11.model_calibration_profiles.find((m) => m.model === "nn_emb_ve");
  const calChartData = (s1Cal?.reliability_bins ?? []).map((b, i) => ({
    bin: `Q${b.bin + 1}`,
    empirical_pct: Number((b.empirical_rate * 100).toFixed(4)),
    slot1_pred_pct: Number((b.mean_pred * 100).toFixed(4)),
    nn_pred_pct: nnCal?.reliability_bins[i] ? Number((nnCal.reliability_bins[i].mean_pred * 100).toFixed(4)) : null,
  }));

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-800/80 pb-5">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
          Tracks 7–9 & 11 · TreeSHAP, Error Forensics, Complementarity & Calibration
        </span>
        <h2 className="mt-1 text-2xl font-bold tracking-tight text-white">
          Explainability, Failure Modes & Six-Family Synergy
        </h2>
        <p className="mt-1 text-xs text-slate-400">{t8.explainer_scope}</p>
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Slot 1 F1-Opt Confusion"
          value={`${t7.counts.tp.toLocaleString()} TP / ${t7.counts.fn.toLocaleString()} FN`}
          detail={`Threshold ${t7.f1_optimal_threshold.toFixed(4)} · FP=${t7.counts.fp.toLocaleString()}`}
          accent="text-cyan-300"
        />
        <StatTile
          label="Top FN Divergence Driver"
          value="r_rb = -0.4489"
          detail="cvv_retry_count drops 0.838 (TP) -> 0.298 (FN)"
          accent="text-rose-300"
        />
        <StatTile
          label="Spline-GAM Complementarity"
          value={`${t9.complementarity_counts.lgb_fn_rescued_by_spline_gam} Rescued FNs`}
          detail={`+ ${t9.complementarity_counts.lgb_fp_cleared_by_spline_gam} cleared LGB FPs · ${t9.complementarity_counts.lgb_fn_rescued_by_nn_emb} NN rescues`}
          accent="text-emerald-300"
        />
        <StatTile
          label="Slot 1 Calibration Precision"
          value={s1Cal ? `ECE ${s1Cal.ece_quantile15.toFixed(5)}` : "ECE 0.00039"}
          detail={`Slope ${s1Cal?.cal_slope.toFixed(4)} vs NN slope ${nnCal?.cal_slope.toFixed(4)}`}
          accent="text-indigo-300"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Global Surrogate Feature Attribution"
          subtitle="Toggle between Fold-0 TreeSHAP log-odds importance and 3-repeat Permutation ROC-AUC drop"
          badge="Track 8 XAI"
          className="xl:col-span-6"
        >
          <div className="mb-3 flex gap-2">
            <button
              type="button"
              onClick={() => setXaiMode("shap")}
              className={`rounded-md px-3 py-1 text-xs font-medium ${
                xaiMode === "shap"
                  ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                  : "bg-slate-900 text-slate-400 hover:bg-slate-800"
              }`}
            >
              Mean |TreeSHAP| (Log-Odds)
            </button>
            <button
              type="button"
              onClick={() => setXaiMode("perm")}
              className={`rounded-md px-3 py-1 text-xs font-medium ${
                xaiMode === "perm"
                  ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                  : "bg-slate-900 text-slate-400 hover:bg-slate-800"
              }`}
            >
              Permutation ROC-AUC Drop
            </button>
          </div>

          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              {xaiMode === "shap" ? (
                <BarChart data={globalShapTop} layout="vertical" margin={{ top: 4, right: 18, left: 10, bottom: 4 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={145} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                    formatter={(v: number) => [v.toFixed(4), "Mean |TreeSHAP|"]}
                  />
                  <Bar dataKey="mean_abs_shap" radius={[0, 4, 4, 0]}>
                    {globalShapTop.map((d) => (
                      <Cell key={d.feature} fill={d.direction_corr >= 0 ? "#f59e0b" : "#38bdf8"} />
                    ))}
                  </Bar>
                </BarChart>
              ) : (
                <BarChart data={permTop} layout="vertical" margin={{ top: 4, right: 18, left: 10, bottom: 4 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={145} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                    formatter={(v: number) => [v.toFixed(5), "ROC-AUC Drop"]}
                  />
                  <Bar dataKey="mean_auc_drop" fill="#06b6d4" radius={[0, 4, 4, 0]} />
                </BarChart>
              )}
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="First-Order Accumulated Local Effects (ALE)"
          subtitle="Unbiased marginal log-odds curve isolating collinear correlations cleanly"
          badge="Non-Linear Thresholds"
          badgeTone="emerald"
          className="xl:col-span-6"
        >
          <div className="mb-3 flex flex-wrap gap-1.5">
            {aleKeys.map((feat) => (
              <button
                key={feat}
                type="button"
                onClick={() => setSelectedAleFeature(feat)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                  selectedAleFeature === feat
                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40"
                    : "bg-slate-900 text-slate-400 hover:bg-slate-800"
                }`}
              >
                {feat}
              </button>
            ))}
          </div>

          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={aleData} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="x" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number) => [v.toFixed(4), "ALE Centered Logit"]}
                />
                <ReferenceLine y={0} stroke="#475569" strokeDasharray="3 3" />
                <Line type="monotone" dataKey="ale_centered_logit" stroke="#10b981" strokeWidth={2.5} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Track 7: Why Slot 1 Misses 6,079 Frauds (FN vs TP Shifts)"
          subtitle="Mann-Whitney rank-biserial correlation comparing False Negatives against captured True Positives"
          badge="Error Forensics"
          badgeTone="rose"
          className="xl:col-span-6"
        >
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={fnShifts} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" domain={[-0.5, 0.15]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={155} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number) => [v.toFixed(4), "Rank-Biserial r (FN vs TP)"]}
                />
                <ReferenceLine x={0} stroke="#64748b" />
                <Bar dataKey="fn_vs_tp_rank_biserial" radius={[4, 0, 0, 4]}>
                  {fnShifts.map((s) => (
                    <Cell key={s.feature} fill={s.fn_vs_tp_rank_biserial < 0 ? "#f43f5e" : "#38bdf8"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="Multi-Resolution Hash Collision & Ambiguity Audit"
          subtitle="Tracks irreducibly ambiguous buckets across Top-4..24 exact feature resolution"
          badge="All-24 = 0 Conflicts"
          className="xl:col-span-6"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3">Resolution</th>
                  <th className="py-2 pr-3">Multi-Row %</th>
                  <th className="py-2 pr-3">Conflict Rows %</th>
                  <th className="py-2 pr-3">% Frauds Caught in Conflicts</th>
                  <th className="py-2">Ceiling AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {t7.label_conflict_resolutions.map((row) => (
                  <tr key={row.resolution} className="hover:bg-slate-900/40">
                    <td className="py-2.5 pr-3 font-medium text-slate-100">{row.resolution}</td>
                    <td className="mono-num py-2.5 pr-3 text-slate-300">{row.multi_row_coverage_pct.toFixed(2)}%</td>
                    <td className="mono-num py-2.5 pr-3 text-amber-300">{row.conflict_row_pct.toFixed(3)}%</td>
                    <td className="mono-num py-2.5 pr-3 text-rose-300">{row.positives_in_conflict_pct.toFixed(2)}%</td>
                    <td className="mono-num py-2.5 text-emerald-300">{row.resolution_empirical_max_auc.toFixed(6)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2">
            {t7.fn_failure_modes.map((fc) => (
              <div key={fc.cluster_id} className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5 text-[11px]">
                <div className="flex justify-between font-semibold text-slate-200">
                  <span>{fc.label}</span>
                  <span className="mono-num text-rose-300">{fc.share_pct.toFixed(1)}%</span>
                </div>
                <div className="mt-0.5 text-slate-400">
                  Vel {fc.means.velocity_score.toFixed(1)} · MRS {fc.means.merchant_risk_score.toFixed(1)} · Flags {fc.means.active_risk_flags_mean.toFixed(2)}
                </div>
              </div>
            ))}
          </div>
        </PanelCard>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Track 9: Six-Family Operational Regime Dominance"
          subtitle="Shows structural complementarity: Neural TabM PLE leads by +156 bps on Zero Velocity, CatBoost leads Biometric Auth"
          badge="Regime Audit"
          badgeTone="indigo"
          className="xl:col-span-7"
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[660px] text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-2">Regime</th>
                  <th className="py-2 pr-2">Slot 1</th>
                  <th className="py-2 pr-2">LGB</th>
                  <th className="py-2 pr-2">Cat</th>
                  <th className="py-2 pr-2">Spline-GAM</th>
                  <th className="py-2 pr-2">TabM PLE</th>
                  <th className="py-2">Best Single</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {t9.regime_auc_comparison.map((r) => (
                  <tr key={r.regime} className="hover:bg-slate-900/40">
                    <td className="py-2 pr-2 font-medium text-slate-200">{r.regime}</td>
                    <td className="mono-num py-2 pr-2 font-semibold text-cyan-300">{r.Slot1_Ensemble.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2 text-slate-300">{r.lgb_vd_3seed.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2 text-slate-300">{r.cat_vd_3seed.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2 text-slate-300">{r.spline_gam_vd.toFixed(5)}</td>
                    <td className="mono-num py-2 pr-2 text-slate-300">{r.tabm_ple.toFixed(5)}</td>
                    <td className="mono-num py-2 text-indigo-300">{r.best_single_family}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </PanelCard>

        <PanelCard
          title="Track 11: Quantile Reliability Calibration (15 Bins)"
          subtitle="Slot 1 RankLogit maintains ~1.00 slope whereas neural nets under-predict top risk tails before stacking"
          badge="Cal Slope 0.9991"
          badgeTone="emerald"
          className="xl:col-span-5"
        >
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calChartData} margin={{ top: 10, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="bin" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number) => [`${v.toFixed(3)}%`]}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line type="monotone" dataKey="empirical_pct" name="Observed Fraud %" stroke="#10b981" strokeWidth={2.5} dot={{ r: 2.5 }} />
                <Line type="monotone" dataKey="slot1_pred_pct" name="Slot 1 Predicted %" stroke="#06b6d4" strokeWidth={2} strokeDasharray="4 2" />
                <Line type="monotone" dataKey="nn_pred_pct" name="NN Raw Predicted %" stroke="#f59e0b" strokeWidth={1.8} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>
      </div>
    </div>
  );
}
