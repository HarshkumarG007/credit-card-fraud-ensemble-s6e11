import { lazy, useEffect, useMemo, useState } from "react";
import { Database } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { Copula2DFallback } from "../components/FallbackVisuals";
import { PanelCard, StatTile } from "../components/PanelCard";
import { PlotlyChart } from "../components/PlotlyChart";
import { WebGLGuard } from "../components/WebGLGuard";
import type { EdaResponse, MotionMode, OlapCubeResponse, OverviewResponse, SpatialResponse, ThemeMode } from "../types";

const LazyFeatureCopula3D = lazy(() => import("../components/three/FeatureCopula3DCanvas"));

interface DatasetForensicsViewProps {
  eda: EdaResponse;
  spatial: SpatialResponse;
  overview: OverviewResponse;
  motionMode: MotionMode;
  theme: ThemeMode;
}

type DriftMetric = "norm_wasserstein_std" | "ks_stat" | "psi_orig_vs_synth" | "jsd_bits";

export function DatasetForensicsView({
  eda,
  spatial,
  overview,
  motionMode,
  theme,
}: DatasetForensicsViewProps) {
  const { track1_dataset_forensics: t1, track2_distribution_science: t2, track3_orig_vs_synth: t3 } = eda;
  const [driftMetric, setDriftMetric] = useState<DriftMetric>("norm_wasserstein_std");
  const quantileKeys = Object.keys(t2.quantile_curves_15);
  const [selectedQuantile, setSelectedQuantile] = useState<string>(quantileKeys[0] ?? "merchant_risk_score");
  const [selectedNode, setSelectedNode] = useState<string>(spatial.feature_nodes_3d[0]?.feature ?? "velocity_score");

  // DuckDB OLAP query slice controls
  const [catFilter, setCatFilter] = useState<string>("");
  const [authFilter, setAuthFilter] = useState<string>("");
  const [flagFilter, setFlagFilter] = useState<string>("");
  const [velFilter, setVelFilter] = useState<string>("all");
  const [cube, setCube] = useState<OlapCubeResponse | null>(null);

  useEffect(() => {
    let active = true;
    void api
      .researchCube({
        merchant_category: catFilter || undefined,
        auth_method: authFilter || undefined,
        active_flags_bucket: flagFilter || undefined,
        is_velocity_zero: velFilter === "all" ? null : velFilter === "zero",
      })
      .then((res) => {
        if (active) setCube(res);
      })
      .catch(() => {
        // Keep previous state cleanly
      });
    return () => {
      active = false;
    };
  }, [catFilter, authFilter, flagFilter, velFilter]);

  const activeNode = useMemo(
    () => spatial.feature_nodes_3d.find((n) => n.feature === selectedNode) ?? spatial.feature_nodes_3d[0],
    [spatial.feature_nodes_3d, selectedNode],
  );

  const numericDrift = useMemo(
    () =>
      t3.per_feature_divergence
        .filter((d) => d.type === "numeric")
        .map((d) => ({ feature: d.feature, value: Number(d[driftMetric] ?? 0) }))
        .sort((a, b) => b.value - a.value),
    [t3.per_feature_divergence, driftMetric],
  );

  const qCurve = t2.quantile_curves_15[selectedQuantile] ?? [];
  const catLevels = overview.kpis.surrogate.cat_levels;
  const totalComb = t1.n_train + t1.n_test;
  const totalNaNs = t1.missing_cells_train + t1.missing_cells_test;
  const totalDups = t1.exact_24col_dups_train + t1.exact_24col_dups_test + t1.exact_24col_test_in_train;
  const mrsDiv = t3.per_feature_divergence.find((d) => d.feature === "merchant_risk_score");
  const maxTestPsi = Math.max(0, ...t3.per_feature_divergence.map((d) => d.psi_test_vs_train ?? 0));
  const cvv2Shift = t3.conditional_target_shifts.find(
    (s) => s.subgroup.toLowerCase().includes("cvv") && s.subgroup.includes("2"),
  );

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-700/40 pb-4">
        <span className="mono-num text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
          ENV 03 · GENERATOR REVERSE-ENGINEERING & DUCKDB OLAP LAB
        </span>
        <h2 className="font-display nx-heading mt-1 text-2xl font-bold tracking-tight">
          Orig (20k) vs Synth (700k) Shift, 3D Feature Copula & OLAP Slicing
        </h2>
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Data Purity" value={`${totalNaNs} NaNs / ${totalDups} Dups`} detail={`${totalComb.toLocaleString()} combined rows checked across 24 columns`} tone="emerald" />
        <StatTile label="Train-vs-Test Shift" value={`${(mrsDiv?.ks_test_vs_train_stat ?? 0).toFixed(5)} KS`} detail={`Max PSI ${maxTestPsi.toFixed(5)} · Same-split parity`} tone="cyan" />
        <StatTile label="Copula Frobenius Δ" value={t3.copula_spearman_frobenius_num_flag.toFixed(4)} detail={`Max |Δrho| = ${t3.max_abs_spearman_shift.toFixed(4)}`} tone="amber" />
        <StatTile label="CVV=2 Amplification" value={cvv2Shift ? `${cvv2Shift.orig_fraud_pct.toFixed(2)}% -> ${cvv2Shift.synth_fraud_pct.toFixed(2)}%` : "Target Drift"} detail="Explains why appending 20k orig hurt CV (-0.00022)" tone="coral" />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Interactive 3D Feature-Copula Relationship Graph"
          subtitle="Inner shell = highest Mutual Information with fraud · Click any node to inspect statistical metrics"
          badge={`${spatial.feature_nodes_3d.length} Nodes · ${spatial.feature_edges_3d.length} Edges`}
          className="xl:col-span-7"
        >
          <WebGLGuard
            motionMode={motionMode}
            fallback={
              <Copula2DFallback
                nodes={spatial.feature_nodes_3d}
                edges={spatial.feature_edges_3d}
                selectedFeature={selectedNode}
                onSelectFeature={setSelectedNode}
              />
            }
          >
            <LazyFeatureCopula3D
              nodes={spatial.feature_nodes_3d}
              edges={spatial.feature_edges_3d}
              selectedFeature={selectedNode}
              onSelectFeature={setSelectedNode}
              height={380}
            />
          </WebGLGuard>
        </PanelCard>

        <PanelCard
          title={activeNode ? `Node Inspector: ${activeNode.feature}` : "Select Feature Node"}
          subtitle={activeNode ? `Domain: ${activeNode.domain}` : undefined}
          badge="Track 2 / 4 / 8"
          badgeTone="violet"
          className="xl:col-span-5"
        >
          {activeNode && (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="nx-panel-alt rounded-xl p-3">
                  <div className="nx-muted text-[10px] uppercase">Target Mutual Info</div>
                  <div className="mono-num mt-0.5 text-base font-bold text-cyan-400">{activeNode.mi_bits.toFixed(5)} bits</div>
                </div>
                <div className="nx-panel-alt rounded-xl p-3">
                  <div className="nx-muted text-[10px] uppercase">Mean |TreeSHAP|</div>
                  <div className="mono-num mt-0.5 text-base font-bold text-violet-400">{activeNode.mean_abs_shap.toFixed(4)}</div>
                </div>
                <div className="nx-panel-alt rounded-xl p-3">
                  <div className="nx-muted text-[10px] uppercase">Orig-&gt;Synth Shift</div>
                  <div className="mono-num mt-0.5 text-base font-bold text-amber-400">{activeNode.orig_synth_nwd.toFixed(4)}</div>
                </div>
                <div className="nx-panel-alt rounded-xl p-3">
                  <div className="nx-muted text-[10px] uppercase">Codebook Collision</div>
                  <div className="mono-num mt-0.5 text-base font-bold text-emerald-400">{activeNode.codebook_collision_pct.toFixed(2)}%</div>
                </div>
              </div>

              <div className="nx-panel-alt rounded-xl p-3 text-xs">
                <div className="nx-heading font-semibold">Verified Safe Harbors & Structural Artifacts</div>
                <div className="mt-2 space-y-1.5">
                  {t1.structural_invariants.slice(0, 4).map((inv) => (
                    <div key={inv.name} className="flex justify-between gap-2 text-[11px]">
                      <span className="mono-num text-cyan-400 truncate">{inv.condition}</span>
                      <span className="mono-num nx-heading shrink-0">{inv.fraud_rate_pct.toFixed(3)}% ({inv.fraud_count}/{inv.count.toLocaleString()})</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </PanelCard>
      </div>

      <PanelCard
        title="DuckDB + Parquet Multi-Dimensional Segment OLAP Explorer"
        subtitle="Query pre-aggregated segment risk cubes dynamically via parameterized SQL (zero raw customer rows exposed)"
        badge="GET /api/research/cube"
        badgeTone="emerald"
        action={<Database className="h-4 w-4 text-emerald-400" />}
      >
        <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <label className="text-xs">
            <span className="nx-muted mb-1 block">Merchant Category</span>
            <select
              value={catFilter}
              onChange={(e) => setCatFilter(e.target.value)}
              className="nx-panel-alt nx-heading w-full rounded-lg px-2.5 py-2 text-xs outline-none"
            >
              <option value="">All 12 Categories</option>
              {(catLevels.merchant_category ?? []).map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </label>

          <label className="text-xs">
            <span className="nx-muted mb-1 block">Auth Method</span>
            <select
              value={authFilter}
              onChange={(e) => setAuthFilter(e.target.value)}
              className="nx-panel-alt nx-heading w-full rounded-lg px-2.5 py-2 text-xs outline-none"
            >
              <option value="">All 5 Auth Methods</option>
              {(catLevels.auth_method ?? []).map((a) => (
                <option key={a} value={a}>{a}</option>
              ))}
            </select>
          </label>

          <label className="text-xs">
            <span className="nx-muted mb-1 block">Active Binary Flags</span>
            <select
              value={flagFilter}
              onChange={(e) => setFlagFilter(e.target.value)}
              className="nx-panel-alt nx-heading w-full rounded-lg px-2.5 py-2 text-xs outline-none"
            >
              <option value="">All Flag Counts</option>
              <option value="0">0 Flags (Stealth)</option>
              <option value="1">1 Flag</option>
              <option value="2">2 Flags</option>
              <option value="3+">3+ Stacked Flags</option>
            </select>
          </label>

          <label className="text-xs">
            <span className="nx-muted mb-1 block">Velocity Regime</span>
            <select
              value={velFilter}
              onChange={(e) => setVelFilter(e.target.value)}
              className="nx-panel-alt nx-heading w-full rounded-lg px-2.5 py-2 text-xs outline-none"
            >
              <option value="all">All Velocity States</option>
              <option value="zero">velocity_score == 0.0 (Safe Gate)</option>
              <option value="nonzero">velocity_score &gt; 0.0</option>
            </select>
          </label>
        </div>

        {cube && (
          <>
            <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="nx-panel-alt rounded-xl p-3 text-xs">
                <div className="nx-muted text-[10px]">Slice Volume</div>
                <div className="mono-num nx-heading text-base font-bold">{cube.summary.total_rows.toLocaleString()}</div>
              </div>
              <div className="nx-panel-alt rounded-xl p-3 text-xs">
                <div className="nx-muted text-[10px]">Empirical Fraud Rate</div>
                <div className="mono-num text-base font-bold text-rose-400">{cube.summary.empirical_fraud_pct.toFixed(3)}%</div>
              </div>
              <div className="nx-panel-alt rounded-xl p-3 text-xs">
                <div className="nx-muted text-[10px]">Slot 1 Mean Pred %</div>
                <div className="mono-num text-base font-bold text-cyan-400">{cube.summary.slot1_mean_pred_pct.toFixed(3)}%</div>
              </div>
              <div className="nx-panel-alt rounded-xl p-3 text-xs">
                <div className="nx-muted text-[10px]">Fraud Dollar Exposure</div>
                <div className="mono-num text-base font-bold text-amber-400">${cube.summary.fraud_exposure_usd.toLocaleString()}</div>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[740px] text-left text-xs">
                <thead>
                  <tr className="nx-muted border-b border-slate-700/40 text-[11px] uppercase">
                    <th className="py-2 pr-3">Category</th>
                    <th className="py-2 pr-3">Auth</th>
                    <th className="py-2 pr-3">Flags</th>
                    <th className="py-2 pr-3">Vel=0?</th>
                    <th className="py-2 pr-3">Rows</th>
                    <th className="py-2 pr-3">Fraud % [95% CI]</th>
                    <th className="py-2 pr-3">Slot 1 %</th>
                    <th className="py-2">Fraud $</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/40">
                  {cube.segments.slice(0, 10).map((s, idx) => (
                    <tr key={`${s.merchant_category}-${s.auth_method}-${s.active_flags_bucket}-${idx}`} className="hover:bg-cyan-500/5">
                      <td className="nx-heading py-2 pr-3 font-medium">{s.merchant_category}</td>
                      <td className="nx-muted py-2 pr-3">{s.auth_method}</td>
                      <td className="mono-num py-2 pr-3 text-amber-400">{s.active_flags_bucket}</td>
                      <td className="mono-num py-2 pr-3">{s.is_velocity_zero ? "Yes" : "No"}</td>
                      <td className="mono-num py-2 pr-3">{s.row_count.toLocaleString()}</td>
                      <td className="mono-num py-2 pr-3 text-rose-400">
                        {s.fraud_rate_pct.toFixed(2)}% [{s.wilson_ci_low_pct.toFixed(2)}, {s.wilson_ci_high_pct.toFixed(2)}]
                      </td>
                      <td className="mono-num py-2 pr-3 text-cyan-400">{s.mean_slot1_pred_pct.toFixed(2)}%</td>
                      <td className="mono-num py-2 text-emerald-400">${s.fraud_dollars.toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </PanelCard>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Orig (20k) vs Synthetic (700k) Divergence Ranking"
          badge="Track 3"
          badgeTone="amber"
          className="xl:col-span-6"
        >
          <div className="mb-3 flex flex-wrap gap-1.5">
            {(
              [
                ["norm_wasserstein_std", "Norm 1-Wasserstein"],
                ["ks_stat", "KS Statistic"],
                ["psi_orig_vs_synth", "Orig vs Synth PSI"],
                ["jsd_bits", "Jensen-Shannon"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setDriftMetric(k)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                  driftMetric === k ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40" : "nx-panel-alt nx-muted"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={numericDrift} layout="vertical" margin={{ top: 4, right: 16, left: 10, bottom: 4 }}>
                <CartesianGrid stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={145} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }} />
                <Bar dataKey="value" fill="#f59e0b" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="15-Quantile Empirical Fraud Step Curves (Plotly)"
          badge="Track 2"
          badgeTone="emerald"
          className="xl:col-span-6"
        >
          <div className="mb-2 flex flex-wrap gap-1.5">
            {quantileKeys.map((feat) => (
              <button
                key={feat}
                type="button"
                onClick={() => setSelectedQuantile(feat)}
                className={`rounded-md px-2 py-1 text-[11px] font-medium ${
                  selectedQuantile === feat ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40" : "nx-panel-alt nx-muted"
                }`}
              >
                {feat}
              </button>
            ))}
          </div>
          <PlotlyChart
            theme={theme}
            height={280}
            data={[
              {
                type: "scatter",
                mode: "lines+markers",
                name: "Observed Fraud %",
                x: qCurve.map((q) => q.label),
                y: qCurve.map((q) => q.fraud_rate_pct),
                error_y: {
                  type: "data",
                  symmetric: false,
                  array: qCurve.map((q) => q.ci_high_pct - q.fraud_rate_pct),
                  arrayminus: qCurve.map((q) => q.fraud_rate_pct - q.ci_low_pct),
                },
                line: { color: "#10b981", width: 2.5 },
              },
            ]}
            layout={{ yaxis: { title: "Fraud Rate (%)" }, margin: { l: 50, r: 16, t: 16, b: 60 } }}
          />
        </PanelCard>
      </div>
    </div>
  );
}
