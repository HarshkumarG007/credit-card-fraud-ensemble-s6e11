import { lazy, useState } from "react";
import { Play } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Archetype2DFallback } from "../components/FallbackVisuals";
import { PanelCard, StatTile } from "../components/PanelCard";
import { PlotlyChart } from "../components/PlotlyChart";
import { WebGLGuard } from "../components/WebGLGuard";
import type {
  ArchetypesResponse,
  EdaResponse,
  ForensicsXaiResponse,
  MotionMode,
  RobustnessAleResponse,
  SpatialResponse,
  ThemeMode,
  TransactionSimulationInput,
} from "../types";

const LazyArchetypeLandscape3D = lazy(() => import("../components/three/ArchetypeLandscape3DCanvas"));

interface ArchetypeFailureViewProps {
  archetypes: ArchetypesResponse;
  eda: EdaResponse;
  forensics: ForensicsXaiResponse;
  spatial: SpatialResponse;
  robustnessAle: RobustnessAleResponse;
  motionMode: MotionMode;
  theme: ThemeMode;
  onLoadInSandbox: (preset: TransactionSimulationInput, label: string) => void;
}

export function ArchetypeFailureView({
  archetypes,
  eda,
  forensics,
  spatial,
  robustnessAle,
  motionMode,
  theme,
  onLoadInSandbox,
}: ArchetypeFailureViewProps) {
  const { track5_fraud_archetypes: t5 } = archetypes;
  const { track7_error_forensics: t7, track8_xai: t8 } = forensics;
  const { track6_feature_interactions: t6 } = eda;

  const [highlightCluster, setHighlightCluster] = useState<string | null>(null);
  const [xaiMode, setXaiMode] = useState<"shap" | "perm">("shap");
  const aleKeys = Object.keys(t8.pdp_and_ale);
  const [selectedAle, setSelectedAle] = useState<string>(aleKeys[0] ?? "merchant_risk_score");
  const [selectedBivPair, setSelectedBivPair] = useState<string>(
    robustnessAle.ale_pair_summaries[0]?.pair_id ?? "mrs_x_vel",
  );

  const alePts = t8.pdp_and_ale[selectedAle]?.ale ?? [];
  const fnShifts = t7.feature_shifts_fn_tp_fp_tn.slice(0, 10);
  const stealthArch = archetypes.archetypes_table.find((a) => a.cluster_id === 1);
  const topFnShift = t7.feature_shifts_fn_tp_fp_tn[0];
  const geoSat = t6.pairwise_glm_interactions.find((p) => p.pair.includes("is_foreign")) ?? t6.pairwise_glm_interactions[0];

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-700/40 pb-4">
        <span className="mono-num text-[11px] font-semibold uppercase tracking-widest text-violet-400">
          ENV 04 · 3D ARCHETYPE TERRAIN, HALDANE GLMs & ERROR FORENSICS
        </span>
        <h2 className="font-display nx-heading mt-1 text-2xl font-bold tracking-tight">
          Stealth Regimes, Unsupervised Limits & TreeSHAP / ALE Mechanics
        </h2>
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Archetype Segmentation" value={`K = ${t5.selected_archetype_k}`} detail={`Split-half ARI ${t5.split_half_ari.toFixed(3)} · ${stealthArch ? stealthArch.share_pct.toFixed(1) : "—"}% stealth mode`} tone="violet" />
        <StatTile label="IsolationForest Contrast" value={`${t5.isolation_forest_auc.toFixed(4)} AUC`} detail="Fails dense normal-mode stealth fraud" tone="amber" />
        <StatTile label="Top FN Miss Driver" value={topFnShift ? `${topFnShift.feature.slice(0, 10)} r=${topFnShift.fn_vs_tp_rank_biserial.toFixed(4)}` : "Rank Shift"} detail="Missed frauds lack explicit security triggers" tone="coral" />
        <StatTile label="Geo Saturation Contrast" value={geoSat ? `beta = ${geoSat.beta_interaction.toFixed(4)}` : "Haldane GLM"} detail={geoSat ? `${geoSat.pair} (z=${geoSat.wald_z.toFixed(3)})` : "2x2x2 saturation contrast"} tone="cyan" />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Rotatable 3D Fraud Archetype & Stealth Density Landscape"
          subtitle={`Elevated peaks reveal flag-heavy clusters; broad cyan basins contain ${stealthArch ? stealthArch.share_pct.toFixed(1) : "dominant"}% low-flag stealth fraud`}
          badge="3D Instanced WebGL"
          badgeTone="violet"
          className="xl:col-span-7"
        >
          <div className="mb-3 flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => setHighlightCluster(null)}
              className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                highlightCluster === null ? "bg-violet-500/25 text-violet-200 ring-1 ring-violet-500/40" : "nx-panel-alt nx-muted"
              }`}
            >
              All Archetypes
            </button>
            {archetypes.archetypes_table.map((a) => {
              const code = `A${a.cluster_id}`;
              return (
                <button
                  key={code}
                  type="button"
                  onClick={() => setHighlightCluster(code)}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                    highlightCluster === code ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40" : "nx-panel-alt nx-muted"
                  }`}
                >
                  {code} ({a.share_pct.toFixed(1)}%)
                </button>
              );
            })}
          </div>

          <WebGLGuard
            motionMode={motionMode}
            fallback={<Archetype2DFallback points={spatial.archetype_manifold_3d} />}
          >
            <LazyArchetypeLandscape3D
              points={spatial.archetype_manifold_3d}
              archetypeCenters={t5.manifold_archetype_centers}
              highlightCluster={highlightCluster}
              motionMode={motionMode}
              height={375}
            />
          </WebGLGuard>
        </PanelCard>

        <PanelCard
          title="Archetype Synthetic Centroids (Launch Live Sandbox)"
          subtitle="Zero raw customer rows: click any synthetic cohort centroid to explain via live TreeSHAP"
          badge="K=4 Cohorts"
          className="xl:col-span-5"
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {archetypes.archetypes_table.map((arch) => (
              <div key={arch.cluster_id} className="nx-panel-alt flex flex-col justify-between rounded-xl p-3.5 text-xs">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="mono-num font-bold text-cyan-400">A{arch.cluster_id}</span>
                    <span className="mono-num nx-muted text-[11px]">{arch.share_pct.toFixed(1)}%</span>
                  </div>
                  <div className="nx-heading mt-1 font-semibold">{arch.descriptor}</div>
                  <div className="mono-num nx-muted mt-2 space-y-0.5 text-[11px]">
                    <div>Ticket: ${arch.means.amount_usd.toFixed(2)}</div>
                    <div>MRS/Vel: {arch.means.merchant_risk_score.toFixed(1)} / {arch.means.velocity_score.toFixed(1)}</div>
                    <div>Flags Mean: {arch.means.active_risk_flags_mean.toFixed(2)}</div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onLoadInSandbox(arch.synthetic_centroid, `Archetype A${arch.cluster_id}: ${arch.descriptor}`)}
                  className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-cyan-500/15 py-1.5 text-[11px] font-semibold text-cyan-300 ring-1 ring-cyan-500/35 hover:bg-cyan-500/25"
                >
                  <Play className="h-3 w-3" /> Inspect in Simulation
                </button>
              </div>
            ))}
          </div>
        </PanelCard>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Exact Closed-Form 2×2×2 Haldane-Anscombe Interaction Contrasts"
          subtitle="Redundant geo & category signals saturate sub-additively; 6/8 pairs are strictly additive"
          badge="Track 6"
          badgeTone="coral"
          className="xl:col-span-7"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="nx-muted border-b border-slate-700/40 text-[11px] uppercase">
                  <th className="py-2 pr-3">Feature Pair</th>
                  <th className="py-2 pr-3">Obs (1,1)</th>
                  <th className="py-2 pr-3">Add Exp</th>
                  <th className="py-2 pr-3">beta_int</th>
                  <th className="py-2 pr-3">Wald z</th>
                  <th className="py-2">Regime</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/40">
                {t6.pairwise_glm_interactions.map((row) => {
                  const isSat = row.p_value < 0.01 && row.beta_interaction < 0;
                  return (
                    <tr key={row.pair} className="hover:bg-cyan-500/5">
                      <td className="nx-heading py-2 pr-3 font-medium">{row.pair}</td>
                      <td className="mono-num py-2 pr-3">{row.observed_11_pct.toFixed(2)}%</td>
                      <td className="mono-num nx-muted py-2 pr-3">{row.additive_logodds_expected_11_pct.toFixed(2)}%</td>
                      <td className={`mono-num py-2 pr-3 font-semibold ${isSat ? "text-rose-400" : "nx-muted"}`}>
                        {row.beta_interaction.toFixed(4)}
                      </td>
                      <td className="mono-num py-2 pr-3">{row.wald_z.toFixed(2)}</td>
                      <td className="py-2 text-[11px]">
                        <span className={`rounded-full px-2 py-0.5 font-semibold ${isSat ? "bg-rose-500/15 text-rose-400" : "nx-panel-alt nx-muted"}`}>
                          {isSat ? "Sub-Additive Sat" : "Near-Additive"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </PanelCard>

        <PanelCard
          title="Slot 1 False Negative vs True Positive Rank-Biserial Shifts"
          subtitle="Mann-Whitney U test over 6,079 missed frauds vs 5,610 detected positives"
          badge="Track 7"
          badgeTone="amber"
          className="xl:col-span-5"
        >
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={fnShifts} layout="vertical" margin={{ top: 4, right: 16, left: 10, bottom: 4 }}>
                <CartesianGrid stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" domain={[-0.5, 0.15]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={150} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }} />
                <ReferenceLine x={0} stroke="#64748b" />
                <Bar dataKey="fn_vs_tp_rank_biserial" radius={[4, 0, 0, 4]}>
                  {fnShifts.map((s) => (
                    <Cell key={s.feature} fill={s.fn_vs_tp_rank_biserial < 0 ? "#f43f5e" : "#00e5ff"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard title="Global Surrogate Feature Attribution" badge="Track 8 XAI" className="xl:col-span-6">
          <div className="mb-3 flex gap-2">
            {(["shap", "perm"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setXaiMode(m)}
                className={`rounded-md px-3 py-1 text-xs font-medium ${
                  xaiMode === m ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40" : "nx-panel-alt nx-muted"
                }`}
              >
                {m === "shap" ? "Mean |TreeSHAP|" : "Permutation AUC Drop"}
              </button>
            ))}
          </div>
          <PlotlyChart
            theme={theme}
            height={295}
            data={[
              {
                type: "bar",
                orientation: "h",
                y: (xaiMode === "shap" ? t8.global_mean_abs_shap.slice(0, 12) : t8.permutation_auc_importance.slice(0, 12))
                  .map((r) => r.feature)
                  .reverse(),
                x: (xaiMode === "shap" ? t8.global_mean_abs_shap.slice(0, 12) : t8.permutation_auc_importance.slice(0, 12))
                  .map((r) => ("mean_abs_shap" in r ? r.mean_abs_shap : r.mean_auc_drop))
                  .reverse(),
                marker: { color: xaiMode === "shap" ? "#8b5cf6" : "#00e5ff" },
              },
            ]}
            layout={{ margin: { l: 155, r: 20, t: 12, b: 36 } }}
          />
        </PanelCard>

        <PanelCard title="First-Order Accumulated Local Effects (ALE)" badge="Track 8 Marginal Effect" badgeTone="emerald" className="xl:col-span-6">
          <div className="mb-2 flex flex-wrap gap-1.5">
            {aleKeys.map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setSelectedAle(k)}
                className={`rounded-md px-2 py-1 text-[11px] font-medium ${
                  selectedAle === k ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40" : "nx-panel-alt nx-muted"
                }`}
              >
                {k}
              </button>
            ))}
          </div>
          <PlotlyChart
            theme={theme}
            height={295}
            data={[
              {
                type: "scatter",
                mode: "lines+markers",
                x: alePts.map((p) => p.x),
                y: alePts.map((p) => p.ale_centered_logit),
                line: { color: "#10b981", width: 2.5 },
              },
            ]}
            layout={{ yaxis: { title: "Centered ALE (log-odds)" }, margin: { l: 55, r: 16, t: 16, b: 42 } }}
          />
        </PanelCard>
      </div>

      <PanelCard
        title="Second-Order Bivariate ALE Interaction Surfaces (Pure Non-Additive Log-Odds)"
        subtitle={`Centered Apley & Zhu joint quantile grid (n=${robustnessAle.ale_sample_n.toLocaleString()}) — 1D marginal effects orthogonalized cleanly`}
        badge="Milestone 3 · 2D ALE"
        badgeTone="violet"
      >
        {(() => {
          const activeSum =
            robustnessAle.ale_pair_summaries.find((s) => s.pair_id === selectedBivPair) ??
            robustnessAle.ale_pair_summaries[0];
          const cells = robustnessAle.ale_cells.filter((c) => c.pair_id === (activeSum?.pair_id ?? selectedBivPair));
          const kx = activeSum?.kx ?? 0;
          const ky = activeSum?.ky ?? 0;
          const xCats = Array.from({ length: kx }, (_, i) => cells.find((c) => c.cell_i === i)?.x_label ?? String(i));
          const yCats = Array.from({ length: ky }, (_, j) => cells.find((c) => c.cell_j === j)?.y_label ?? String(j));
          const zGrid = Array.from({ length: ky }, (_, j) =>
            Array.from({ length: kx }, (_, i) => cells.find((c) => c.cell_i === i && c.cell_j === j)?.ale_logit ?? 0),
          );
          const textGrid = Array.from({ length: ky }, (_, j) =>
            Array.from({ length: kx }, (_, i) => {
              const cell = cells.find((c) => c.cell_i === i && c.cell_j === j);
              if (!cell) return "empty";
              const tag = cell.has_support ? "Supported" : "SPARSE (n<10)";
              return `${cell.feature_x}: ${cell.x_label}<br>${cell.feature_y}: ${cell.y_label}<br>2D ALE: ${cell.ale_logit.toFixed(4)} logit<br>Support n=${cell.cell_count} [${tag}]`;
            }),
          );
          return (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap gap-1.5">
                  {robustnessAle.ale_pair_summaries.map((sm) => (
                    <button
                      key={sm.pair_id}
                      type="button"
                      onClick={() => setSelectedBivPair(sm.pair_id)}
                      className={`rounded-lg px-2.5 py-1.5 text-[11px] font-medium ${
                        (activeSum?.pair_id ?? selectedBivPair) === sm.pair_id
                          ? "bg-violet-500/20 text-violet-300 ring-1 ring-violet-500/40"
                          : "nx-panel-alt nx-muted"
                      }`}
                    >
                      {sm.title} (σ={sm.interaction_std_logit.toFixed(3)})
                    </button>
                  ))}
                </div>
                {activeSum && (
                  <div className="flex flex-wrap gap-2 text-[11px]">
                    <span className="mono-num rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2 py-1 text-cyan-300">
                      Max |ALE|: {activeSum.max_abs_ale_logit.toFixed(4)} logit
                    </span>
                    <span className="mono-num rounded-md border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-amber-300">
                      Sparse Cells (&lt;10): {activeSum.sparse_cells_lt10} / {activeSum.total_cells}
                    </span>
                  </div>
                )}
              </div>

              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-2.5 text-[11px] text-amber-300">
                <strong>Methodological Notice:</strong> {robustnessAle.ale_epistemic_notice}
              </div>

              {kx > 0 && ky > 0 ? (
                <PlotlyChart
                  theme={theme}
                  height={330}
                  data={[
                    {
                      type: "heatmap",
                      x: xCats,
                      y: yCats,
                      z: zGrid,
                      text: textGrid,
                      hoverinfo: "text",
                      colorscale: "RdBu",
                      reversescale: true,
                      zmid: 0,
                      colorbar: { title: { text: "2D ALE (logit)" } },
                    },
                  ]}
                  layout={{
                    xaxis: { title: activeSum?.feature_x },
                    yaxis: { title: activeSum?.feature_y },
                    margin: { l: 105, r: 24, t: 16, b: 68 },
                  }}
                />
              ) : (
                <p className="nx-muted py-10 text-center text-xs">No bivariate ALE grid cells available.</p>
              )}
            </div>
          );
        })()}
      </PanelCard>
    </div>
  );
}
