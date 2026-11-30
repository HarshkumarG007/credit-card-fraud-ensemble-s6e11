import { lazy, useEffect, useMemo, useState } from "react";
import { AlertTriangle, Database } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { Copula2DFallback } from "../components/FallbackVisuals";
import { PanelCard, StatTile } from "../components/PanelCard";
import { PlotlyChart } from "../components/PlotlyChart";
import { WebGLGuard } from "../components/WebGLGuard";
import type {
  CodebookInspectorResponse,
  EdaResponse,
  MotionMode,
  OlapCubeResponse,
  OverviewResponse,
  RobustnessAleResponse,
  SpatialResponse,
  ThemeMode,
} from "../types";

const LazyFeatureCopula3D = lazy(() => import("../components/three/FeatureCopula3DCanvas"));

interface DatasetForensicsViewProps {
  eda: EdaResponse;
  spatial: SpatialResponse;
  overview: OverviewResponse;
  robustnessAle: RobustnessAleResponse;
  codebook: CodebookInspectorResponse;
  motionMode: MotionMode;
  theme: ThemeMode;
}

type DriftMetric = "norm_wasserstein_std" | "ks_stat" | "psi_orig_vs_synth" | "jsd_bits";

export function DatasetForensicsView({
  eda,
  spatial,
  overview,
  robustnessAle,
  codebook,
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
  const [cubeError, setCubeError] = useState<string | null>(null);
  const [cubeRetryTick, setCubeRetryTick] = useState(0);

  const stressScenarios = useMemo(
    () =>
      Array.from(
        new Map(robustnessAle.stress_curves.map((r) => [r.scenario_id, r.scenario_title])).entries(),
      ).map(([id, title]) => ({ id, title })),
    [robustnessAle.stress_curves],
  );
  const [selectedScenario, setSelectedScenario] = useState<string>(stressScenarios[0]?.id ?? "mrs_inflation");
  const [stressFamily, setStressFamily] = useState<string>("Surrogate_Blend");
  const [codebookFeature, setCodebookFeature] = useState<string>(
    codebook.feature_summaries[0]?.feature ?? "velocity_score",
  );

  const activeCodebookSummary = useMemo(
    () => codebook.feature_summaries.find((f) => f.feature === codebookFeature) ?? codebook.feature_summaries[0],
    [codebook.feature_summaries, codebookFeature],
  );
  const activePointMasses = useMemo(
    () => codebook.point_masses.filter((p) => p.feature === (activeCodebookSummary?.feature ?? codebookFeature)),
    [codebook.point_masses, activeCodebookSummary, codebookFeature],
  );

  useEffect(() => {
    let active = true;
    setCubeError(null);
    void api
      .researchCube({
        merchant_category: catFilter || undefined,
        auth_method: authFilter || undefined,
        active_flags_bucket: flagFilter || undefined,
        is_velocity_zero: velFilter === "all" ? null : velFilter === "zero",
      })
      .then((res) => {
        if (active) {
          setCube(res);
          setCubeError(null);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setCubeError(err instanceof Error ? err.message : "OLAP research cube endpoint unavailable");
        }
      });
    return () => {
      active = false;
    };
  }, [catFilter, authFilter, flagFilter, velFilter, cubeRetryTick]);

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
              motionMode={motionMode}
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

        {cubeError && (
          <div role="alert" className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
            <span>
              OLAP cube query {cube ? "STALE (showing prior slice)" : "UNAVAILABLE"}: {cubeError}
            </span>
            <button
              type="button"
              onClick={() => setCubeRetryTick((n) => n + 1)}
              className="rounded-md border border-rose-400/50 bg-rose-500/20 px-2.5 py-1 text-[11px] font-semibold text-rose-200 hover:bg-rose-500/30"
            >
              Retry Cube Query
            </button>
          </div>
        )}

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

      <PanelCard
        title="Distribution-Shift Stress Simulator (ROC-AUC · PR-AUC · ECE-15 Degradation)"
        subtitle={`Reproducible held-out Fold-0 evaluation (n=${robustnessAle.evaluation_sample_n.toLocaleString()}, seed=${robustnessAle.random_seed})`}
        badge="Synthetic Stress Simulation"
        badgeTone="coral"
      >
        {(() => {
          const activeCurves = robustnessAle.stress_curves.filter(
            (r) => r.scenario_id === selectedScenario && r.model_family === stressFamily,
          );
          const allFamiliesAtScenario = robustnessAle.stress_curves.filter((r) => r.scenario_id === selectedScenario);
          const families = ["Surrogate_Blend", "LightGBM_Surrogate", "Spline_GAM_LR"];
          return (
            <div className="space-y-4">
              <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-300">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <p>
                  <strong>Synthetic Stress vs Observed Shift:</strong> {robustnessAle.stress_epistemic_notice}
                </p>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap gap-1.5">
                  {stressScenarios.map((sc) => (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => setSelectedScenario(sc.id)}
                      className={`rounded-lg px-2.5 py-1.5 text-[11px] font-medium ${
                        selectedScenario === sc.id
                          ? "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40"
                          : "nx-panel-alt nx-muted"
                      }`}
                    >
                      {sc.title}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {families.map((fam) => (
                    <button
                      key={fam}
                      type="button"
                      onClick={() => setStressFamily(fam)}
                      className={`rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                        stressFamily === fam
                          ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40"
                          : "nx-panel-alt nx-muted"
                      }`}
                    >
                      {fam.replace("_", " ")}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
                <div className="nx-panel-alt rounded-xl p-3 xl:col-span-6">
                  <div className="nx-heading mb-1 text-xs font-semibold">
                    Ranking Degradation Across Severities (ROC-AUC vs PR-AUC)
                  </div>
                  <PlotlyChart
                    theme={theme}
                    height={270}
                    data={families.map((fam, idx) => {
                      const famRows = allFamiliesAtScenario.filter((r) => r.model_family === fam);
                      const colors = ["#00e5ff", "#8b5cf6", "#10b981"];
                      return {
                        type: "scatter",
                        mode: "lines+markers",
                        name: `${fam.replace("_", " ")} PR-AUC`,
                        x: famRows.map((r) => r.severity_label),
                        y: famRows.map((r) => r.pr_auc),
                        line: { color: colors[idx % colors.length], width: fam === stressFamily ? 3 : 1.8 },
                      };
                    })}
                    layout={{ yaxis: { title: "PR-AUC (Validation Subsample)" }, margin: { l: 55, r: 16, t: 16, b: 56 } }}
                  />
                </div>

                <div className="nx-panel-alt rounded-xl p-3 xl:col-span-6">
                  <div className="nx-heading mb-1 text-xs font-semibold">
                    Calibration Collapse Under Perturbation (ECE-15 &amp; LogLoss)
                  </div>
                  <PlotlyChart
                    theme={theme}
                    height={270}
                    data={[
                      {
                        type: "scatter",
                        mode: "lines+markers",
                        name: "ECE (15 Quantile Bins)",
                        x: activeCurves.map((r) => r.severity_label),
                        y: activeCurves.map((r) => r.ece_quantile15),
                        line: { color: "#f59e0b", width: 2.5 },
                      },
                      {
                        type: "scatter",
                        mode: "lines+markers",
                        name: "LogLoss",
                        x: activeCurves.map((r) => r.severity_label),
                        y: activeCurves.map((r) => r.logloss),
                        yaxis: "y2",
                        line: { color: "#f43f5e", width: 2.5, dash: "dot" },
                      },
                    ]}
                    layout={{
                      yaxis: { title: "ECE-15" },
                      yaxis2: { title: "LogLoss", overlaying: "y", side: "right" },
                      margin: { l: 55, r: 52, t: 16, b: 56 },
                    }}
                  />
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="nx-muted border-b border-slate-700/50 text-[10px] uppercase">
                    <tr>
                      <th className="py-2 pr-3">Severity</th>
                      <th className="py-2 pr-3">PSI Shift</th>
                      <th className="py-2 pr-3">ROC-AUC (Δ vs Base)</th>
                      <th className="py-2 pr-3">PR-AUC (Δ vs Base)</th>
                      <th className="py-2 pr-3">ECE-15 (Δ vs Base)</th>
                      <th className="py-2">Mean Pred vs Prior</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/40">
                    {activeCurves.map((row) => (
                      <tr key={`${row.scenario_id}-${row.severity_idx}`}>
                        <td className="nx-heading py-1.5 pr-3 font-medium">
                          {row.severity_idx === 0 ? `${row.severity_label} (Baseline)` : row.severity_label}
                        </td>
                        <td className="mono-num nx-muted py-1.5 pr-3">{row.psi_shift.toFixed(4)}</td>
                        <td className="mono-num py-1.5 pr-3 text-cyan-400">
                          {row.roc_auc.toFixed(5)} ({row.roc_auc_delta_vs_base >= 0 ? "+" : ""}{row.roc_auc_delta_vs_base.toFixed(5)})
                        </td>
                        <td className="mono-num py-1.5 pr-3 text-violet-400">
                          {row.pr_auc.toFixed(5)} ({row.pr_auc_delta_vs_base >= 0 ? "+" : ""}{row.pr_auc_delta_vs_base.toFixed(5)})
                        </td>
                        <td className="mono-num py-1.5 pr-3 text-amber-400">
                          {row.ece_quantile15.toFixed(5)} ({row.ece_delta_vs_base >= 0 ? "+" : ""}{row.ece_delta_vs_base.toFixed(5)})
                        </td>
                        <td className="mono-num nx-muted py-1.5">
                          {(row.mean_pred * 100).toFixed(2)}% vs {(row.base_rate * 100).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          );
        })()}
      </PanelCard>
      <PanelCard
        title="Codebook Point-Mass Inspector (Finite Value Pools & Safe Harbors)"
        subtitle={`${codebook.privacy_notice} · ${codebook.fdr_method} FDR across ${codebook.point_masses.length} top canonical spikes`}
        badge="GET /api/research/codebook"
        badgeTone="violet"
      >
        <div className="mb-4 flex flex-wrap gap-1.5">
          {codebook.feature_summaries.map((fs) => (
            <button
              key={fs.feature}
              type="button"
              onClick={() => setCodebookFeature(fs.feature)}
              className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                (activeCodebookSummary?.feature ?? codebookFeature) === fs.feature
                  ? "bg-violet-500/20 text-violet-300 ring-1 ring-violet-500/40"
                  : "nx-panel-alt nx-muted"
              }`}
            >
              {fs.feature}
            </button>
          ))}
        </div>

        {activeCodebookSummary && (
          <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
            <div className="nx-panel-alt rounded-xl p-3">
              <div className="nx-muted text-[10px] uppercase">Pool Collision</div>
              <div className="mono-num mt-0.5 text-base font-bold text-cyan-400">
                {activeCodebookSummary.codebook_collision_pct.toFixed(2)}%
              </div>
              <div className="mono-num nx-muted text-[10px]">
                {activeCodebookSummary.train_unique.toLocaleString()} unique values
              </div>
            </div>
            <div className="nx-panel-alt rounded-xl p-3">
              <div className="nx-muted text-[10px] uppercase">Top-20 Mass Coverage</div>
              <div className="mono-num mt-0.5 text-base font-bold text-violet-400">
                {activeCodebookSummary.top20_cumulative_share_pct.toFixed(2)}%
              </div>
              <div className="mono-num nx-muted text-[10px]">
                Mode {activeCodebookSummary.top1_value} ({activeCodebookSummary.top1_share_pct.toFixed(2)}%)
              </div>
            </div>
            <div className="nx-panel-alt rounded-xl p-3">
              <div className="nx-muted text-[10px] uppercase">Integer / Zero Gate</div>
              <div className="mono-num mt-0.5 text-base font-bold text-amber-400">
                {activeCodebookSummary.exact_integer_share_pct.toFixed(2)}%
              </div>
              <div className="mono-num nx-muted text-[10px]">
                Exact zero: {activeCodebookSummary.zero_value_share_pct.toFixed(2)}%
              </div>
            </div>
            <div className="nx-panel-alt rounded-xl p-3">
              <div className="nx-muted text-[10px] uppercase">Orig 20k Exact Match</div>
              <div className="mono-num mt-0.5 text-base font-bold text-emerald-400">
                {activeCodebookSummary.synth_in_orig_exact_pct !== null
                  ? `${activeCodebookSummary.synth_in_orig_exact_pct.toFixed(2)}%`
                  : "N/A"}
              </div>
              <div className="mono-num nx-muted text-[10px]">
                HHI {activeCodebookSummary.hhi_concentration.toFixed(5)}
              </div>
            </div>
          </div>
        )}

        {activePointMasses.length > 0 && (
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <div className="nx-panel-alt rounded-xl p-3 xl:col-span-5">
              <div className="nx-heading mb-1 text-xs font-semibold">
                Top-12 Point-Mass Concentration (Synth vs Orig) &amp; Fraud Rate
              </div>
              <PlotlyChart
                theme={theme}
                height={290}
                data={[
                  {
                    type: "bar",
                    name: "Synth Share (%)",
                    x: activePointMasses.slice(0, 12).map((p) => p.value_label),
                    y: activePointMasses.slice(0, 12).map((p) => p.train_share_pct),
                    marker: { color: "#00e5ff" },
                  },
                  {
                    type: "bar",
                    name: "Orig Share (%)",
                    x: activePointMasses.slice(0, 12).map((p) => p.value_label),
                    y: activePointMasses.slice(0, 12).map((p) => p.orig_share_pct),
                    marker: { color: "#8b5cf6" },
                  },
                  {
                    type: "scatter",
                    mode: "lines+markers",
                    name: "Fraud Rate (%)",
                    yaxis: "y2",
                    x: activePointMasses.slice(0, 12).map((p) => p.value_label),
                    y: activePointMasses.slice(0, 12).map((p) => p.fraud_rate_pct),
                    line: { color: "#f43f5e", width: 2 },
                  },
                ]}
                layout={{
                  barmode: "group",
                  yaxis: { title: "Volume Share (%)" },
                  yaxis2: { title: "Fraud Rate (%)", overlaying: "y", side: "right" },
                  margin: { l: 50, r: 52, t: 16, b: 56 },
                }}
              />
            </div>

            <div className="overflow-x-auto xl:col-span-7">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead className="nx-muted border-b border-slate-700/50 text-[10px] uppercase">
                  <tr>
                    <th className="py-2 pr-2">#</th>
                    <th className="py-2 pr-2">Exact Value</th>
                    <th className="py-2 pr-2">Synth N (%)</th>
                    <th className="py-2 pr-2">Orig Share</th>
                    <th className="py-2 pr-2">Fraud % [95% CI]</th>
                    <th className="py-2 pr-2">FDR q</th>
                    <th className="py-2">Point-Mass Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/40">
                  {activePointMasses.slice(0, 10).map((pm) => (
                    <tr key={`${pm.feature}-${pm.rank_idx}`} className="hover:bg-cyan-500/5">
                      <td className="mono-num nx-muted py-1.5 pr-2">{pm.rank_idx}</td>
                      <td className="mono-num nx-heading py-1.5 pr-2 font-semibold">{pm.value_label}</td>
                      <td className="mono-num py-1.5 pr-2">
                        {pm.train_count.toLocaleString()} ({pm.train_share_pct.toFixed(2)}%)
                      </td>
                      <td className="mono-num nx-muted py-1.5 pr-2">{pm.orig_share_pct.toFixed(2)}%</td>
                      <td className="mono-num py-1.5 pr-2 text-rose-400">
                        {pm.fraud_rate_pct.toFixed(2)}% [{pm.wilson_ci_low_pct.toFixed(2)}, {pm.wilson_ci_high_pct.toFixed(2)}]
                      </td>
                      <td className="mono-num nx-muted py-1.5 pr-2">
                        {pm.fdr_q_value < 0.0001 ? "<1e-4" : pm.fdr_q_value.toFixed(4)}
                      </td>
                      <td className="py-1.5 text-[11px]">
                        <span className="rounded-full bg-violet-500/15 px-2 py-0.5 font-medium text-violet-300">
                          {pm.point_mass_tag}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </PanelCard>
    </div>
  );
}
