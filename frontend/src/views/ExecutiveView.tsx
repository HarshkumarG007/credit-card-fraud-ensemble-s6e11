import { useMemo, useState } from "react";
import { CheckCircle2, Filter, Layers, XCircle, AlertTriangle } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PanelCard, StatTile } from "../components/PanelCard";
import type { DiscoveriesResponse, OverviewResponse } from "../types";

interface ExecutiveViewProps {
  overview: OverviewResponse;
  discoveries: DiscoveriesResponse;
}

const FAMILY_COLORS: Record<string, string> = {
  LightGBM: "#06b6d4",
  "XGBoost CUDA": "#818cf8",
  "CatBoost GPU": "#f59e0b",
  "Spline-GAM LR": "#10b981",
  "TabM (Kaggle T4)": "#ec4899",
  "PyTorch Neural Net": "#a855f7",
};

export function ExecutiveView({ overview, discoveries }: ExecutiveViewProps) {
  const [familyFilter, setFamilyFilter] = useState<string>("ALL");
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [registryTab, setRegistryTab] = useState<"discoveries" | "tests" | "ensembles">("discoveries");

  const { slot1, best_single, surrogate } = overview.kpis;
  const families = useMemo(
    () => ["ALL", ...Array.from(new Set(overview.models.map((m) => m.family)))],
    [overview.models],
  );

  const filteredModels = useMemo(() => {
    const base = familyFilter === "ALL" ? overview.models : overview.models.filter((m) => m.family === familyFilter);
    return base.slice(0, 14);
  }, [overview.models, familyFilter]);

  const filteredDiscoveries = useMemo(() => {
    if (statusFilter === "CONFIRMED") {
      return discoveries.discoveries.filter(
        (d) => d.validation_result.includes("Confirmed") && !d.validation_result.startsWith("Rejected"),
      );
    }
    if (statusFilter === "REJECTED") {
      return discoveries.discoveries.filter((d) => d.validation_result.includes("Rejected"));
    }
    return discoveries.discoveries;
  }, [discoveries.discoveries, statusFilter]);

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div>
          <span className="text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
            Executive Research Brief · 12-Track Excavation
          </span>
          <h2 className="mt-1 text-2xl font-bold tracking-tight text-white">
            Credit Card Fraud Intelligence & Ensemble Overview
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            699,960 train transactions (1.6700% prior) · 299,984 test rows · 20,000 original benchmark · Six-family rank-logit stacking
          </p>
        </div>
        <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2 text-xs text-slate-300">
          <Layers className="h-4 w-4 text-cyan-400" />
          <span className="mono-num">
            {discoveries.discoveries.length} Discovery Records · {discoveries.fdr_meta.n_hypotheses_tested} BH-FDR Tests
          </span>
        </div>
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Slot 1 Ensemble ROC-AUC"
          value={slot1.roc_auc.toFixed(6)}
          detail={`Public LB 0.94960 · +${((slot1.roc_auc - best_single.roc_auc) * 10000).toFixed(2)} bps vs ${best_single.model}`}
          accent="text-cyan-300"
        />
        <StatTile
          label="Imbalanced PR-AUC"
          value={slot1.pr_auc.toFixed(6)}
          detail={`${slot1.pr_auc_lift_vs_random.toFixed(2)}x lift over random 1.6700% prior`}
          accent="text-emerald-300"
        />
        <StatTile
          label="Probability Calibration"
          value={slot1.brier_score.toFixed(6)}
          detail={`Brier Score · LogLoss ${slot1.logloss.toFixed(6)} (slope 0.9991)`}
          accent="text-indigo-300"
        />
        <StatTile
          label="Local Surrogate Simulator"
          value={surrogate.validation.surrogate_oof_auc.toFixed(6)}
          detail={`Spearman r=${surrogate.validation.spearman_vs_slot1.toFixed(4)} vs Slot 1 [Simulation]`}
          accent="text-amber-300"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Level-1 Model Registry Leaderboard"
          subtitle="Top models ranked by 5-fold stratified OOF ROC-AUC across all 6 algorithmic families"
          badge={`${overview.models.length} Evaluated Models`}
          className="xl:col-span-7"
        >
          <div className="mb-3 flex flex-wrap items-center gap-1.5">
            <Filter className="mr-1 h-3.5 w-3.5 text-slate-400" />
            {families.map((fam) => (
              <button
                key={fam}
                type="button"
                onClick={() => setFamilyFilter(fam)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  familyFilter === fam
                    ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                    : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                }`}
              >
                {fam}
              </button>
            ))}
          </div>

          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={filteredModels}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
              >
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0.935, 0.9505]}
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  tickFormatter={(v: number) => v.toFixed(3)}
                />
                <YAxis
                  type="category"
                  dataKey="model"
                  width={150}
                  tick={{ fill: "#cbd5e1", fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0b1120",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                  formatter={(value: number) => [value.toFixed(6), "OOF ROC-AUC"]}
                />
                <Bar dataKey="oof_auc" radius={[0, 4, 4, 0]}>
                  {filteredModels.map((entry) => (
                    <Cell
                      key={entry.model}
                      fill={FAMILY_COLORS[entry.family] ?? "#64748b"}
                      fillOpacity={0.9}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard
          title="Stage 2 Stacker Weight Allocation (Slot 1)"
          subtitle="Deduplicated (r <= 0.999) Rank-Logit Ridge C=0.10 spanning 6 diverse families"
          badge="PR-AUC 0.526712"
          badgeTone="emerald"
          className="xl:col-span-5"
        >
          <div className="space-y-2.5">
            {overview.ensembles.slice(0, 6).map((ens, idx) => (
              <div
                key={ens.strategy}
                className={`rounded-lg border p-3 ${
                  idx === 0
                    ? "border-cyan-500/40 bg-cyan-500/10"
                    : "border-slate-800 bg-slate-900/60"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs font-semibold text-slate-100">{ens.strategy}</span>
                  <span className="mono-num text-xs font-bold text-cyan-300">
                    {ens.nested_oof_auc.toFixed(6)}
                  </span>
                </div>
                <div className="mt-1 flex items-center justify-between text-[11px] text-slate-400">
                  <span>LogLoss: {ens.nested_logloss ? ens.nested_logloss.toFixed(6) : "—"}</span>
                  <span className="text-emerald-300">
                    {ens.delta_vs_best_single !== null
                      ? `+${(ens.delta_vs_best_single * 10000).toFixed(2)} bps vs best single`
                      : "Baseline"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </PanelCard>
      </div>

      <PanelCard
        title="Formal Scientific Discovery Registry & Hypothesis Audit"
        subtitle="Strict pre-registered hypothesis validation with Benjamini-Hochberg FDR control and explicit negative findings"
        badge={`${discoveries.fdr_meta.fdr_method} Adjusted`}
        badgeTone="indigo"
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex gap-2">
            {(
              [
                ["discoveries", `Discovery Cards (${discoveries.discoveries.length})`],
                ["tests", `FDR Test Battery (${discoveries.statistical_tests.length})`],
                ["ensembles", `Ensemble Benchmarks (${overview.ensembles.length})`],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setRegistryTab(key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                  registryTab === key
                    ? "bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-500/40"
                    : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {registryTab === "discoveries" && (
            <div className="flex gap-1.5">
              {(["ALL", "CONFIRMED", "REJECTED"] as const).map((st) => (
                <button
                  key={st}
                  type="button"
                  onClick={() => setStatusFilter(st)}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                    statusFilter === st
                      ? "bg-slate-700 text-white"
                      : "bg-slate-900 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {st}
                </button>
              ))}
            </div>
          )}
        </div>

        {registryTab === "discoveries" && (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {filteredDiscoveries.map((d) => {
              const isRejected = d.validation_result.startsWith("Rejected");
              const isMixed = d.validation_result.includes("/") && d.validation_result.includes("Rejected");
              return (
                <article
                  key={d.id}
                  className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/60 p-4"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <span className="mono-num text-[11px] font-semibold text-cyan-400">
                        {d.id} · {d.track}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          isRejected
                            ? "bg-rose-500/15 text-rose-300"
                            : isMixed
                            ? "bg-amber-500/15 text-amber-300"
                            : "bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {isRejected ? (
                          <XCircle className="h-3 w-3" />
                        ) : isMixed ? (
                          <AlertTriangle className="h-3 w-3" />
                        ) : (
                          <CheckCircle2 className="h-3 w-3" />
                        )}
                        {d.validation_result}
                      </span>
                    </div>
                    <h4 className="mt-1.5 text-sm font-semibold text-white">{d.title}</h4>
                    <p className="mt-2 text-xs leading-relaxed text-slate-300">
                      <span className="font-semibold text-slate-200">Evidence:</span> {d.statistical_evidence}
                    </p>
                    <p className="mt-1.5 text-xs text-cyan-200/90">
                      <span className="font-semibold text-cyan-300">Effect Size:</span> {d.effect_size}
                    </p>
                  </div>
                  <div className="mt-3 border-t border-slate-800/80 pt-2.5 text-[11px] text-slate-400">
                    <div>
                      <span className="font-semibold text-slate-300">Sample:</span> {d.sample_size} ·{" "}
                      <span className="font-semibold text-slate-300">Method:</span> {d.methodology}
                    </div>
                    <div className="mt-1 text-slate-500">
                      <span className="font-semibold text-slate-400">Caveat:</span> {d.limitations}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {registryTab === "tests" && (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[780px] text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3">ID</th>
                  <th className="py-2 pr-3">Hypothesis</th>
                  <th className="py-2 pr-3">Test</th>
                  <th className="py-2 pr-3">Statistic</th>
                  <th className="py-2 pr-3">FDR q-Value</th>
                  <th className="py-2 pr-3">Effect Size</th>
                  <th className="py-2">Outcome</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {discoveries.statistical_tests.map((st) => (
                  <tr key={st.id} className="hover:bg-slate-900/50">
                    <td className="mono-num py-2.5 pr-3 font-semibold text-cyan-300">{st.id}</td>
                    <td className="py-2.5 pr-3 text-slate-200">{st.title}</td>
                    <td className="py-2.5 pr-3 text-slate-400">{st.test_name}</td>
                    <td className="mono-num py-2.5 pr-3 text-slate-200">{st.statistic.toFixed(3)}</td>
                    <td className="mono-num py-2.5 pr-3 text-slate-300">
                      {st.fdr_q_value === 0 ? "< 1e-300" : st.fdr_q_value.toExponential(2)}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-300">{st.effect_size}</td>
                    <td className="py-2.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          st.outcome.startsWith("Rejected")
                            ? "bg-rose-500/15 text-rose-300"
                            : st.outcome.startsWith("Partially")
                            ? "bg-amber-500/15 text-amber-300"
                            : "bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {st.outcome}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {registryTab === "ensembles" && (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3">Rank</th>
                  <th className="py-2 pr-3">Strategy</th>
                  <th className="py-2 pr-3">Nested OOF AUC</th>
                  <th className="py-2 pr-3">Nested LogLoss</th>
                  <th className="py-2">Lift vs Best Single</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {overview.ensembles.map((ens, i) => (
                  <tr key={ens.strategy} className="hover:bg-slate-900/50">
                    <td className="mono-num py-2 pr-3 text-slate-400">#{i + 1}</td>
                    <td className="py-2 pr-3 font-medium text-slate-100">{ens.strategy}</td>
                    <td className="mono-num py-2 pr-3 text-cyan-300">{ens.nested_oof_auc.toFixed(6)}</td>
                    <td className="mono-num py-2 pr-3 text-slate-300">
                      {ens.nested_logloss ? ens.nested_logloss.toFixed(6) : "—"}
                    </td>
                    <td className="mono-num py-2 text-emerald-300">
                      {ens.delta_vs_best_single !== null ? `${(ens.delta_vs_best_single * 10000).toFixed(2)} bps` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </PanelCard>
    </div>
  );
}
