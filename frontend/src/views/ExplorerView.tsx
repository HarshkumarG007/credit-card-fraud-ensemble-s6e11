import { useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PanelCard, StatTile } from "../components/PanelCard";
import type { EdaResponse } from "../types";

interface ExplorerViewProps {
  eda: EdaResponse;
}

type DriftMetric = "norm_wasserstein_std" | "ks_stat" | "psi_orig_vs_synth" | "jsd_bits";

export function ExplorerView({ eda }: ExplorerViewProps) {
  const {
    track1_dataset_forensics: t1,
    track2_distribution_science: t2,
    track3_orig_vs_synth: t3,
    track4_feature_relationships: t4,
  } = eda;

  const [driftMetric, setDriftMetric] = useState<DriftMetric>("norm_wasserstein_std");
  const quantileKeys = Object.keys(t2.quantile_curves_15);
  const [selectedQuantileFeature, setSelectedQuantileFeature] = useState<string>(
    quantileKeys[0] ?? "merchant_risk_score",
  );

  const numericDrift = useMemo(() => {
    return t3.per_feature_divergence
      .filter((d) => d.type === "numeric")
      .map((d) => ({
        feature: d.feature,
        value: Number(d[driftMetric] ?? 0),
        ks_test_vs_train_stat: Number(d.ks_test_vs_train_stat ?? 0),
        synth_in_orig_exact_pct: Number(d.synth_in_orig_exact_pct ?? 0),
      }))
      .sort((a, b) => b.value - a.value);
  }, [t3.per_feature_divergence, driftMetric]);

  const activeQuantileCurve = t2.quantile_curves_15[selectedQuantileFeature] ?? [];
  const topMi = t4.target_mutual_information.slice(0, 12);

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-800/80 pb-5">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
          Tracks 1–4 · Forensics, Codebooks & Generative Shift
        </span>
        <h2 className="mt-1 text-2xl font-bold tracking-tight text-white">
          Data Explorer & Synthetic Generator Reverse Engineering
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Comparing credit_card_fraud_2026.csv ({t1.n_orig.toLocaleString()} rows) vs. competition synthetic data ({t1.n_train.toLocaleString()} train / {t1.n_test.toLocaleString()} test)
        </p>
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Missing / Exact Duplicates"
          value={`${t1.missing_cells_train} / ${t1.exact_24col_dups_train}`}
          detail={`0 NaNs across 999,944 rows · ${t1.exact_24col_test_in_train} train/test exact collisions`}
          accent="text-emerald-300"
        />
        <StatTile
          label="Train-vs-Test Covariate Shift"
          value="0.00215 KS"
          detail="Max numeric PSI < 0.00014 · Adversarial AUC 0.500631"
          accent="text-cyan-300"
        />
        <StatTile
          label="Orig -> Synth Copula Shift"
          value={t3.copula_spearman_frobenius_num_flag.toFixed(4)}
          detail={`Frobenius Δ · Max |Δrho| = ${t3.max_abs_spearman_shift.toFixed(4)} (hours vs velocity)`}
          accent="text-amber-300"
        />
        <StatTile
          label="Fraud Prevalence Shift"
          value={`${t3.orig_fraud_rate_pct.toFixed(3)}% -> ${t3.synth_fraud_rate_pct.toFixed(3)}%`}
          detail="cvv_retry=2 surged 16.14% -> 41.73% (+25.59 pp)"
          accent="text-rose-300"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Orig (20k) vs Synthetic (700k) Feature Divergence"
          subtitle="Quantifies generator distortion by feature alongside zero train-vs-test drift"
          badge="Track 3 Reverse Engineering"
          badgeTone="amber"
          className="xl:col-span-7"
        >
          <div className="mb-3 flex flex-wrap gap-1.5">
            {(
              [
                ["norm_wasserstein_std", "Norm 1-Wasserstein"],
                ["ks_stat", "KS Statistic"],
                ["psi_orig_vs_synth", "Orig vs Synth PSI"],
                ["jsd_bits", "Jensen-Shannon (bits)"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setDriftMetric(k)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                  driftMetric === k
                    ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-500/40"
                    : "bg-slate-900 text-slate-400 hover:bg-slate-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={numericDrift} layout="vertical" margin={{ top: 4, right: 20, left: 15, bottom: 4 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={145} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number) => [v.toFixed(4), driftMetric]}
                />
                <Bar dataKey="value" fill="#f59e0b" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="Target Mutual Information Ranking"
          subtitle={`Non-linear Shannon dependency (n = ${t4.mi_sample_size.toLocaleString()} stratified subsample)`}
          badge="Track 4"
          className="xl:col-span-5"
        >
          <div className="h-[345px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topMi} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={140} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(v: number) => [v.toFixed(5), "MI (bits)"]}
                />
                <Bar dataKey="mi_bits" fill="#06b6d4" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="15-Quantile Empirical Fraud Escalation Curves"
          subtitle="Non-parametric risk step-functions & Wilson uncertainty bands"
          badge="Track 2"
          badgeTone="emerald"
          className="xl:col-span-7"
        >
          <div className="mb-3 flex flex-wrap gap-1.5">
            {quantileKeys.map((feat) => (
              <button
                key={feat}
                type="button"
                onClick={() => setSelectedQuantileFeature(feat)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                  selectedQuantileFeature === feat
                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40"
                    : "bg-slate-900 text-slate-400 hover:bg-slate-800"
                }`}
              >
                {feat}
              </button>
            ))}
          </div>

          <div className="h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={activeQuantileCurve} margin={{ top: 8, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 10 }} interval={1} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0b1120", borderColor: "#334155", borderRadius: "8px", fontSize: "12px" }}
                  formatter={(val: number, name: string) => [`${val.toFixed(3)}%`, name]}
                />
                <Area type="monotone" dataKey="ci_high_pct" stroke="none" fill="#10b981" fillOpacity={0.14} name="95% CI High" />
                <Area type="monotone" dataKey="fraud_rate_pct" stroke="#10b981" strokeWidth={2.5} fill="#10b981" fillOpacity={0.22} name="Observed Fraud %" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="Safe Harbors & Structural Synthesizer Artifacts"
          subtitle="Verified boundary conditions across all 699,960 transactions"
          badge="Track 1 Forensics"
          className="xl:col-span-5"
        >
          <div className="space-y-2.5">
            {t1.structural_invariants.map((inv) => (
              <div key={inv.name} className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="mono-num text-xs font-semibold text-cyan-300">{inv.condition}</span>
                  <span className="mono-num text-xs font-bold text-white">
                    {inv.fraud_rate_pct.toFixed(3)}% fraud
                  </span>
                </div>
                <div className="mt-1 flex flex-wrap justify-between text-[11px] text-slate-400">
                  <span>
                    {inv.fraud_count.toLocaleString()} / {inv.count.toLocaleString()} rows ({inv.share_pct.toFixed(2)}%)
                  </span>
                  <span>OR = {inv.odds_ratio.toFixed(4)}</span>
                </div>
              </div>
            ))}
          </div>
        </PanelCard>
      </div>

      <PanelCard
        title="Finite Synthetic Codebook Repetition & Strong Copula Edges"
        subtitle="Unique pool sizes across 999,944 combined train+test transactions"
        badge="DISC-01 Proof"
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="overflow-x-auto lg:col-span-7">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3">Feature</th>
                  <th className="py-2 pr-3">Combined Unique</th>
                  <th className="py-2 pr-3">Collision Rate</th>
                  <th className="py-2 pr-3">Skewness</th>
                  <th className="py-2">Uni ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {t2.numeric_distributions.map((nd) => (
                  <tr key={nd.feature} className="hover:bg-slate-900/40">
                    <td className="py-2 pr-3 font-medium text-slate-200">{nd.feature}</td>
                    <td className="mono-num py-2 pr-3 text-slate-300">{nd.combined_unique.toLocaleString()}</td>
                    <td className="mono-num py-2 pr-3 text-emerald-300">{nd.codebook_collision_pct.toFixed(3)}%</td>
                    <td className="mono-num py-2 pr-3 text-slate-400">{nd.skewness.toFixed(2)}</td>
                    <td className="mono-num py-2 text-cyan-300">
                      {nd.univariate_roc_auc.toFixed(4)} ({nd.auc_sign})
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="lg:col-span-5">
            <h4 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Top Copula & Contingency Feature Edges
            </h4>
            <div className="space-y-2">
              {t4.strong_feature_edges.slice(0, 7).map((edge) => (
                <div
                  key={`${edge.source}-${edge.target}`}
                  className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-900/50 px-3 py-2 text-xs"
                >
                  <div className="truncate pr-2 text-slate-200">
                    {edge.source} <span className="text-slate-500">↔</span> {edge.target}
                  </div>
                  <div className="mono-num shrink-0 text-right">
                    <span className="font-semibold text-indigo-300">{edge.signed_r.toFixed(3)}</span>
                    <span className="ml-2 text-[10px] text-slate-500">{edge.metric}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </PanelCard>
    </div>
  );
}
