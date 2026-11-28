import { Play } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { PanelCard, StatTile } from "../components/PanelCard";
import type { ArchetypesResponse, EdaResponse, TransactionSimulationInput } from "../types";

interface ArchetypesViewProps {
  archetypes: ArchetypesResponse;
  eda: EdaResponse;
  onLoadInSandbox: (preset: TransactionSimulationInput, label: string) => void;
}

export function ArchetypesView({ archetypes, eda, onLoadInSandbox }: ArchetypesViewProps) {
  const t5 = archetypes.track5_fraud_archetypes;
  const t6 = eda.track6_feature_interactions;

  const highRiskGrid = t5.manifold_tsne_grid_24x24.filter((c) => c.sample_fraud_share >= 0.55);
  const lowRiskGrid = t5.manifold_tsne_grid_24x24.filter((c) => c.sample_fraud_share < 0.55);

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-800/80 pb-5">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
          Tracks 5–6 · Behavioral Archetypes, Stealth Regimes & GLM Interactions
        </span>
        <h2 className="mt-1 text-2xl font-bold tracking-tight text-white">
          Fraud Discovery Lab & Exact Interaction Saturation
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Unsupervised segmentation of all {t5.n_frauds_clustered.toLocaleString()} frauds paired with exact closed-form 2×2×2 Haldane-Anscombe interaction contrasts
        </p>
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Selected K-Means Clusters"
          value={`K = ${t5.selected_archetype_k}`}
          detail={`Peak Silhouette ${t5.selected_silhouette.toFixed(3)} · Split-half ARI ${t5.split_half_ari.toFixed(3)}`}
          accent="text-cyan-300"
        />
        <StatTile
          label="HDBSCAN Structural Cores"
          value={`${t5.hdbscan_n_clusters} Dense Cores`}
          detail={`${t5.hdbscan_noise_pct.toFixed(2)}% multi-flag diffuse boundary points`}
          accent="text-indigo-300"
        />
        <StatTile
          label="Unsupervised IsolationForest"
          value={`${t5.isolation_forest_auc.toFixed(4)} AUC`}
          detail="Deciles 1–8 <= 1.29% fraud · Stealth regimes mimic normal dense modes"
          accent="text-amber-300"
        />
        <StatTile
          label="Sub-Additive Geo Saturation"
          value="beta = -0.7964"
          detail="is_foreign x ip_mismatch (z=-11.80) · 6/8 tested pairs additive"
          accent="text-rose-300"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Aggregate 2D t-SNE Density Manifold (Zero Raw Rows)"
          subtitle="24×24 spatial bins contrasting high-fraud pockets (>=55% bin fraud share) vs legit-heavy cells"
          badge="Privacy-Safe Manifold"
          badgeTone="emerald"
          className="xl:col-span-7"
        >
          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 16, bottom: 10, left: 0 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis type="number" dataKey="x_center" name="t-SNE Dim 1" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis type="number" dataKey="y_center" name="t-SNE Dim 2" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <ZAxis type="number" dataKey="fraud_sample_count" range={[30, 320]} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number, name: string) => [name === "sample_fraud_share" ? `${(v * 100).toFixed(1)}%` : v, name]}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Scatter name="Legit-Dominated Bins (<55%)" data={lowRiskGrid} fill="#38bdf8" fillOpacity={0.55} />
                <Scatter name="Fraud-Rich Pockets (>=55%)" data={highRiskGrid} fill="#f43f5e" fillOpacity={0.85} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="Unsupervised IsolationForest Deciles vs Base Prior"
          subtitle="Proves statistical outlier detectors miss dense low-flag stealth fraud"
          badge="Track 5 Contrast"
          badgeTone="amber"
          className="xl:col-span-5"
        >
          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={t5.isolation_forest_deciles} margin={{ top: 12, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="decile" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number) => [`${v.toFixed(2)}%`, "Empirical Fraud Rate"]}
                />
                <ReferenceLine y={1.67} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: "1.67% Prior", fill: "#fbbf24", fontSize: 10 }} />
                <Bar dataKey="fraud_rate_pct" radius={[4, 4, 0, 0]}>
                  {t5.isolation_forest_deciles.map((d) => (
                    <Cell key={d.decile} fill={d.decile >= 9 ? "#f43f5e" : "#818cf8"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>
      </div>

      <PanelCard
        title="Identified Behavioral Fraud Archetypes (Click to Simulate in Sandbox)"
        subtitle="Synthetic cluster centroids can be scored directly with live TreeSHAP without accessing real customer rows"
        badge="K = 4 Cohesive Cohorts"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          {archetypes.archetypes_table.map((arch) => (
            <div
              key={arch.cluster_id}
              className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/65 p-4"
            >
              <div>
                <div className="flex items-center justify-between">
                  <span className="mono-num text-xs font-bold text-cyan-300">Archetype A{arch.cluster_id}</span>
                  <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-200">
                    {arch.share_pct.toFixed(1)}% ({arch.count.toLocaleString()})
                  </span>
                </div>
                <h4 className="mt-1.5 text-sm font-semibold text-white">{arch.descriptor}</h4>

                <dl className="mt-3 space-y-1.5 text-xs">
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Mean Ticket</dt>
                    <dd className="mono-num text-slate-100">${arch.means.amount_usd.toFixed(2)}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Merchant Risk / Vel</dt>
                    <dd className="mono-num text-slate-100">
                      {arch.means.merchant_risk_score.toFixed(1)} / {arch.means.velocity_score.toFixed(1)}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Active Flags Mean</dt>
                    <dd className="mono-num text-amber-300">{arch.means.active_risk_flags_mean.toFixed(3)}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">No-Auth / High Cat</dt>
                    <dd className="mono-num text-slate-200">
                      {arch.means.no_auth_pct.toFixed(1)}% / {arch.means.high_risk_cat_pct.toFixed(1)}%
                    </dd>
                  </div>
                </dl>
              </div>

              <button
                type="button"
                onClick={() => onLoadInSandbox(arch.synthetic_centroid, `Archetype A${arch.cluster_id} (${arch.descriptor})`)}
                className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
              >
                <Play className="h-3.5 w-3.5" />
                Inspect in Sandbox
              </button>
            </div>
          ))}
        </div>
      </PanelCard>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Binary Red-Flag Stacking Curve (0..5 Flags)"
          subtitle="Prevalence escalates log-linearly from 0.705% (0 flags) to 100.0% (5 flags)"
          badge="Track 6 Monotonicity"
          className="xl:col-span-5"
        >
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={t6.risk_flag_stacking} margin={{ top: 10, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="active_flags" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number) => [`${v.toFixed(2)}%`, "Empirical Fraud Rate"]}
                />
                <Bar dataKey="fraud_rate_pct" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="Exact 2×2×2 Haldane-Anscombe Interaction Contrasts"
          subtitle="Observed P(Y=1|1,1) vs Additive Log-Odds Expectation; negative beta proves redundancy saturation"
          badge="Closed-Form MLE"
          badgeTone="rose"
          className="xl:col-span-7"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3">Feature Pair</th>
                  <th className="py-2 pr-3">Obs (1,1)</th>
                  <th className="py-2 pr-3">Add Expected</th>
                  <th className="py-2 pr-3">beta_int</th>
                  <th className="py-2 pr-3">Wald z</th>
                  <th className="py-2">Regime</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {t6.pairwise_glm_interactions.map((row) => {
                  const isStrongSat = row.p_value < 0.01 && row.beta_interaction < 0;
                  return (
                    <tr key={row.pair} className="hover:bg-slate-900/40">
                      <td className="py-2 pr-3 font-medium text-slate-200">{row.pair}</td>
                      <td className="mono-num py-2 pr-3 text-slate-100">{row.observed_11_pct.toFixed(2)}%</td>
                      <td className="mono-num py-2 pr-3 text-slate-400">{row.additive_logodds_expected_11_pct.toFixed(2)}%</td>
                      <td className={`mono-num py-2 pr-3 font-semibold ${isStrongSat ? "text-rose-300" : "text-slate-300"}`}>
                        {row.beta_interaction >= 0 ? `+${row.beta_interaction.toFixed(4)}` : row.beta_interaction.toFixed(4)}
                      </td>
                      <td className="mono-num py-2 pr-3 text-slate-300">{row.wald_z.toFixed(2)}</td>
                      <td className="py-2">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            isStrongSat ? "bg-rose-500/15 text-rose-300" : "bg-slate-800 text-slate-300"
                          }`}
                        >
                          {isStrongSat ? "Sub-Additive Saturation" : "Additive / Mild"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </PanelCard>
      </div>
    </div>
  );
}
