import { useMemo, useState } from "react";
import { AlertTriangle, ArrowUpRight, Filter, FlaskConical, GitCompare, X } from "lucide-react";
import { api } from "../api";
import { PanelCard, StatTile } from "../components/PanelCard";
import { PlotlyChart } from "../components/PlotlyChart";
import type {
  ExperimentAutopsyRecord,
  ExperimentCompareResponse,
  ExperimentsAutopsyResponse,
  ThemeMode,
} from "../types";

interface ExperimentAutopsyViewProps {
  data: ExperimentsAutopsyResponse;
  theme: ThemeMode;
  onJumpDiscovery: (id: string) => void;
}

const SCOPE_LABELS: Record<string, string> = {
  all: "All Evaluation Scopes",
  "5fold_oof": "5-Fold Stratified OOF",
  fold0_probe: "Fold-0 Exploratory Probes",
  cross_domain_transfer: "20k Orig -> 700k Comp Transfer",
};

const DECISION_BADGE: Record<string, string> = {
  Adopted: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  Superseded: "border-cyan-500/40 bg-cyan-500/15 text-cyan-300",
  Baseline: "border-slate-500/40 bg-slate-500/15 text-slate-300",
  Rejected: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  "Failed alternative": "border-amber-500/40 bg-amber-500/15 text-amber-300",
};

const DECISION_COLOR: Record<string, string> = {
  Adopted: "#10b981",
  Superseded: "#00e5ff",
  Baseline: "#94a3b8",
  Rejected: "#f43f5e",
  "Failed alternative": "#f59e0b",
};

export function ExperimentAutopsyView({ data, theme, onJumpDiscovery }: ExperimentAutopsyViewProps) {
  const [scopeFilter, setScopeFilter] = useState<string>("all");
  const [decisionFilter, setDecisionFilter] = useState<string>("ALL");
  const [stageFilter, setStageFilter] = useState<string>("ALL");
  const [search, setSearch] = useState<string>("");
  const [selectedExp, setSelectedExp] = useState<ExperimentAutopsyRecord | null>(data.experiments[0] ?? null);
  const [compareIds, setCompareIds] = useState<string[]>(() =>
    data.experiments.slice(0, 2).map((e) => e.experiment_id),
  );
  const [compareModal, setCompareModal] = useState<ExperimentCompareResponse | null>(null);
  const [comparing, setComparing] = useState(false);

  const toggleCompareId = (id: string) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length >= 4 ? [...prev.slice(1), id] : [...prev, id],
    );
  };

  const openComparison = async () => {
    if (compareIds.length < 2) return;
    setComparing(true);
    try {
      const res = await api.compareExperiments(compareIds);
      setCompareModal(res);
    } catch {
      const matched = data.experiments.filter((e) => compareIds.includes(e.experiment_id));
      const scopes = Array.from(new Set(matched.map((e) => e.eval_scope)));
      setCompareModal({
        compared_count: matched.length,
        scopes_present: scopes,
        scope_mismatch_warning:
          scopes.length > 1
            ? `Mixed evaluation scopes (${scopes.join(", ")}): never equate Fold-0 probes directly against 5-fold OOF.`
            : null,
        experiments: matched,
      });
    } finally {
      setComparing(false);
    }
  };

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return data.experiments.filter((exp) => {
      if (scopeFilter !== "all" && exp.eval_scope !== scopeFilter) return false;
      if (decisionFilter !== "ALL" && exp.decision !== decisionFilter) return false;
      if (stageFilter !== "ALL" && exp.track_stage !== stageFilter) return false;
      if (
        q &&
        !exp.experiment_name.toLowerCase().includes(q) &&
        !exp.hypothesis.toLowerCase().includes(q) &&
        !exp.decision_cause.toLowerCase().includes(q) &&
        !exp.source_file.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [data.experiments, scopeFilter, decisionFilter, stageFilter, search]);

  const activeExp = useMemo(() => {
    if (selectedExp && filtered.some((e) => e.experiment_id === selectedExp.experiment_id)) {
      return selectedExp;
    }
    return filtered[0] ?? null;
  }, [filtered, selectedExp]);

  const nonBaselineChartRows = useMemo(
    () =>
      filtered
        .filter((e) => e.decision !== "Baseline")
        .slice(0, 28),
    [filtered],
  );

  return (
    <div className="space-y-6">
      <header className="border-b border-slate-700/40 pb-4">
        <span className="mono-num text-[11px] font-semibold uppercase tracking-widest text-violet-400">
          ENV 07 · EXPERIMENT AUTOPSY LAB (UNIFIED DUCKDB / PARQUET LEDGER)
        </span>
        <h2 className="font-display nx-heading mt-1 text-2xl font-bold tracking-tight">
          Hypothesis &rarr; Metric Delta &rarr; Causal Post-Mortem ({data.total_experiments} Controlled Runs)
        </h2>
        <div className="mt-3 flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-300">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <p>
            <strong>Scope Separation Guardrail:</strong>{" "}
            <span className="mono-num">{data.scope_counts["5fold_oof"] ?? 0}</span> full{" "}
            <strong>5-Fold Stratified OOF</strong> ablations are explicitly separated from{" "}
            <span className="mono-num">{data.scope_counts["fold0_probe"] ?? 0}</span> fast{" "}
            <strong>Fold-0 Exploratory Probes</strong> and{" "}
            <span className="mono-num">{data.scope_counts["cross_domain_transfer"] ?? 0}</span>{" "}
            cross-domain transfer checks. Every delta compares strictly against its recorded baseline anchor.
          </p>
        </div>
      </header>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <StatTile
          label="Indexed Experiments"
          value={String(data.total_experiments)}
          detail={`Across ${data.source_files.length} JSON artifacts`}
          tone="cyan"
        />
        <StatTile
          label="Rejected Signals"
          value={String(data.decision_counts["Rejected"] ?? 0)}
          detail="Documented negative CV/probe deltas"
          tone="coral"
        />
        <StatTile
          label="Failed Alternatives"
          value={String(data.decision_counts["Failed alternative"] ?? 0)}
          detail="Standalone weak linear / shifted models"
          tone="amber"
        />
        <StatTile
          label="Adopted Breakthroughs"
          value={String(data.decision_counts["Adopted"] ?? 0)}
          detail="Promoted to production OOF bank"
          tone="emerald"
        />
        <StatTile
          label="Positive-Class Loss"
          value={data.residual_summary.pos_loss_share_pct != null ? `${data.residual_summary.pos_loss_share_pct.toFixed(1)}%` : "UNAVAILABLE"}
          detail={data.residual_summary.pos_mean_ll != null ? `mean pos logloss ${data.residual_summary.pos_mean_ll.toFixed(3)}` : "mean pos logloss UNAVAILABLE"}
          tone="violet"
        />
      </div>

      <PanelCard
        title="Filter Normalized Experiment Evidence Ledger"
        subtitle="Query DuckDB-unified experiments_autopsy table by evaluation scope, stage, decision, or causal text"
        badge={data.engine}
        badgeTone="cyan"
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
          <label className="block text-[11px]">
            <span className="nx-muted mb-1 flex items-center gap-1">
              <Filter className="h-3 w-3" /> Evaluation Scope
            </span>
            <select
              aria-label="Filter Evaluation Scope"
              value={scopeFilter}
              onChange={(e) => setScopeFilter(e.target.value)}
              className="nx-panel-alt nx-heading w-full rounded-lg px-2.5 py-2 text-xs outline-none focus:border-cyan-400"
            >
              {Object.entries(SCOPE_LABELS).map(([k, lbl]) => (
                <option key={k} value={k}>{lbl}</option>
              ))}
            </select>
          </label>

          <label className="block text-[11px]">
            <span className="nx-muted mb-1 block">Epistemic Decision</span>
            <select
              aria-label="Filter Experiment Decision"
              value={decisionFilter}
              onChange={(e) => setDecisionFilter(e.target.value)}
              className="nx-panel-alt nx-heading w-full rounded-lg px-2.5 py-2 text-xs outline-none focus:border-cyan-400"
            >
              <option value="ALL">All Decisions ({data.total_experiments})</option>
              {Object.entries(data.decision_counts).map(([k, cnt]) => (
                <option key={k} value={k}>
                  {k} ({cnt})
                </option>
              ))}
            </select>
          </label>

          <label className="block text-[11px]">
            <span className="nx-muted mb-1 block">Research Track Stage</span>
            <select
              aria-label="Filter Research Track Stage"
              value={stageFilter}
              onChange={(e) => setStageFilter(e.target.value)}
              className="nx-panel-alt nx-heading w-full rounded-lg px-2.5 py-2 text-xs outline-none focus:border-cyan-400"
            >
              <option value="ALL">All Stages ({data.track_stages.length})</option>
              {data.track_stages.map((st) => (
                <option key={st} value={st}>{st}</option>
              ))}
            </select>
          </label>

          <label className="block text-[11px]">
            <span className="nx-muted mb-1 block">Search Hypothesis / Cause / File</span>
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="e.g., GroupB, orig, sparse_ohe, TE..."
              className="nx-panel-alt nx-heading w-full rounded-lg px-3 py-2 text-xs outline-none placeholder:text-slate-500 focus:border-cyan-400"
            />
          </label>
        </div>
      </PanelCard>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Observed ROC-AUC Delta vs Baseline Anchor (bps)"
          subtitle="Showing non-baseline experiments matching filters (1 bp = 0.0001 ROC-AUC)"
          badge={`${nonBaselineChartRows.length} Plotted`}
          badgeTone="violet"
          className="xl:col-span-7"
        >
          {nonBaselineChartRows.length > 0 ? (
            <PlotlyChart
              theme={theme}
              height={400}
              data={[
                {
                  type: "bar",
                  orientation: "h",
                  y: nonBaselineChartRows
                    .slice()
                    .reverse()
                    .map((r) => `${r.experiment_id}: ${r.experiment_name}`),
                  x: nonBaselineChartRows
                    .slice()
                    .reverse()
                    .map((r) => Number((r.metric_delta * 10000).toFixed(2))),
                  marker: {
                    color: nonBaselineChartRows
                      .slice()
                      .reverse()
                      .map((r) => DECISION_COLOR[r.decision] ?? "#94a3b8"),
                  },
                  text: nonBaselineChartRows
                    .slice()
                    .reverse()
                    .map((r) => `${r.metric_delta >= 0 ? "+" : ""}${(r.metric_delta * 10000).toFixed(2)} bps (${r.eval_scope})`),
                  hoverinfo: "text+y",
                },
              ]}
              layout={{
                xaxis: { title: "ROC-AUC Delta vs Baseline (bps)", zeroline: true },
                margin: { l: 210, r: 20, t: 12, b: 42 },
              }}
            />
          ) : (
            <div className="nx-muted py-16 text-center text-xs">No non-baseline experiments match the active filter.</div>
          )}
        </PanelCard>

        <PanelCard
          title={activeExp ? `${activeExp.experiment_id} · Causal Autopsy Dossier` : "Select an Experiment"}
          subtitle={activeExp ? `${activeExp.track_stage} · Source: reports/${activeExp.source_file}` : ""}
          badge={activeExp?.decision}
          badgeTone={activeExp?.decision === "Adopted" ? "emerald" : activeExp?.decision === "Rejected" ? "coral" : "amber"}
          className="xl:col-span-5"
        >
          {activeExp ? (
            <div className="space-y-3 text-xs">
              <div className="nx-panel-alt rounded-xl p-3">
                <div className="nx-muted text-[10px] font-semibold uppercase tracking-wider">Tested Hypothesis</div>
                <p className="nx-heading mt-1 leading-relaxed">{activeExp.hypothesis}</p>
              </div>

              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                <div className="nx-panel-alt rounded-xl p-2.5">
                  <div className="nx-muted text-[10px]">Eval Scope</div>
                  <div className="mono-num nx-heading mt-0.5 font-semibold">{activeExp.eval_scope}</div>
                </div>
                <div className="nx-panel-alt rounded-xl p-2.5">
                  <div className="nx-muted text-[10px]">Candidate AUC</div>
                  <div className="mono-num mt-0.5 font-bold text-cyan-400">{activeExp.candidate_auc.toFixed(6)}</div>
                </div>
                <div className="nx-panel-alt rounded-xl p-2.5">
                  <div className="nx-muted text-[10px]">Delta vs {activeExp.baseline_ref}</div>
                  <div
                    className={`mono-num mt-0.5 font-bold ${
                      activeExp.metric_delta > 0 ? "text-emerald-400" : activeExp.metric_delta < 0 ? "text-rose-400" : "nx-muted"
                    }`}
                  >
                    {activeExp.metric_delta >= 0 ? "+" : ""}
                    {activeExp.metric_delta.toFixed(6)}
                  </div>
                </div>
              </div>

              <div className="nx-panel-alt rounded-xl p-3">
                <div className="nx-muted text-[10px] font-semibold uppercase tracking-wider">
                  Intervention & Scope Change
                </div>
                <p className="nx-heading mt-1 font-mono text-[11px]">{activeExp.change_summary}</p>
              </div>

              <div className="rounded-xl border border-violet-500/30 bg-violet-500/10 p-3">
                <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-violet-300">
                  <GitCompare className="h-3.5 w-3.5" />
                  Statistical Cause &amp; Epistemic Decision
                </div>
                <p className="nx-heading mt-1 leading-relaxed">{activeExp.decision_cause}</p>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                {activeExp.linked_test_id && (
                  <span className="mono-num rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2 py-1 text-[11px] text-cyan-300">
                    Test Ref: {activeExp.linked_test_id}
                  </span>
                )}
                {activeExp.linked_discovery_id && (
                  <button
                    type="button"
                    onClick={() => onJumpDiscovery(activeExp.linked_discovery_id)}
                    className="mono-num inline-flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-[11px] font-semibold text-violet-300 hover:bg-violet-500/25"
                  >
                    Inspect {activeExp.linked_discovery_id}
                    <ArrowUpRight className="h-3 w-3" />
                  </button>
                )}
                {activeExp.runtime_sec !== null && (
                  <span className="mono-num nx-muted ml-auto text-[11px]">Runtime: {activeExp.runtime_sec}s</span>
                )}
              </div>
            </div>
          ) : (
            <div className="nx-muted py-12 text-center text-xs">No experiment selected.</div>
          )}
        </PanelCard>
      </div>

      <PanelCard
        title="Full Normalized Experiment Ledger"
        subtitle="Select 2–4 runs for Side-by-Side Comparison or click any row to inspect Hypothesis, Evidence, and Causal Post-Mortem"
        badge={`${filtered.length} Shown`}
        badgeTone="cyan"
        action={
          <button
            type="button"
            disabled={compareIds.length < 2 || comparing}
            onClick={() => void openComparison()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-violet-500/45 bg-violet-500/20 px-3 py-1.5 text-xs font-semibold text-violet-300 transition hover:bg-violet-500/30 disabled:opacity-50"
          >
            <GitCompare className="h-3.5 w-3.5" />
            {comparing ? "Loading Comparison..." : `Compare Experiments (${compareIds.length})`}
          </button>
        }
      >
        <div className="max-h-96 overflow-x-auto overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="nx-muted nx-panel sticky top-0 border-b border-slate-700/60 uppercase">
              <tr>
                <th className="py-2 pr-2">Cmp</th>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Experiment</th>
                <th className="py-2 pr-3">Scope</th>
                <th className="py-2 pr-3">Baseline Ref</th>
                <th className="py-2 pr-3">Candidate AUC</th>
                <th className="py-2 pr-3">Observed Delta</th>
                <th className="py-2 pr-3">Decision</th>
                <th className="py-2">Artifact Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/40">
              {filtered.map((exp) => {
                const isSel = activeExp?.experiment_id === exp.experiment_id;
                const isChecked = compareIds.includes(exp.experiment_id);
                return (
                  <tr
                    key={exp.experiment_id}
                    onClick={() => setSelectedExp(exp)}
                    className={`cursor-pointer transition hover:bg-cyan-500/10 ${isSel ? "bg-cyan-500/15" : ""}`}
                  >
                    <td className="py-2 pr-2" onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        aria-label={`Select ${exp.experiment_id} for comparison`}
                        checked={isChecked}
                        onChange={() => toggleCompareId(exp.experiment_id)}
                        className="accent-violet-400"
                      />
                    </td>
                    <td className="mono-num py-2 pr-3 font-semibold text-cyan-400">{exp.experiment_id}</td>
                    <td className="nx-heading py-2 pr-3 font-medium">{exp.experiment_name}</td>
                    <td className="mono-num nx-muted py-2 pr-3 text-[11px]">{exp.eval_scope}</td>
                    <td className="mono-num nx-muted py-2 pr-3 text-[11px]">{exp.baseline_ref}</td>
                    <td className="mono-num nx-heading py-2 pr-3">{exp.candidate_auc.toFixed(6)}</td>
                    <td
                      className={`mono-num py-2 pr-3 font-semibold ${
                        exp.metric_delta > 0 ? "text-emerald-400" : exp.metric_delta < 0 ? "text-rose-400" : "nx-muted"
                      }`}
                    >
                      {exp.metric_delta >= 0 ? "+" : ""}
                      {exp.metric_delta.toFixed(6)}
                    </td>
                    <td className="py-2 pr-3">
                      <span
                        className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                          DECISION_BADGE[exp.decision] ?? DECISION_BADGE.Baseline
                        }`}
                      >
                        {exp.decision}
                      </span>
                    </td>
                    <td className="mono-num nx-muted py-2 text-[11px]">{exp.source_file}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </PanelCard>

      <PanelCard
        title="High-Loss Residual Audit Subgroups (error_and_exact_te_probe.json)"
        subtitle={`Positive class accounts for ${(data.residual_summary.pos_loss_share_pct ?? 72.58).toFixed(2)}% of global logloss (mean ${data.residual_summary.pos_mean_ll?.toFixed(4)} vs neg ${data.residual_summary.neg_mean_ll?.toFixed(4)})`}
        badge="Top 10 Error Pockets"
        badgeTone="amber"
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="nx-muted border-b border-slate-700/50 uppercase">
              <tr>
                <th className="py-2 pr-3">Rank</th>
                <th className="py-2 pr-3">Feature</th>
                <th className="py-2 pr-3">Exact Value Bucket</th>
                <th className="py-2 pr-3">Count n</th>
                <th className="py-2 pr-3">Empirical Fraud %</th>
                <th className="py-2 pr-3">Mean Pred %</th>
                <th className="py-2 pr-3">Mean LogLoss</th>
                <th className="py-2">Loss vs Global</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/40">
              {data.error_subgroups.slice(0, 10).map((b) => (
                <tr key={`${b.rank}-${b.feature}-${b.bucket}`}>
                  <td className="mono-num py-1.5 pr-3 text-amber-400">#{b.rank}</td>
                  <td className="nx-heading py-1.5 pr-3 font-medium">{b.feature}</td>
                  <td className="mono-num nx-heading py-1.5 pr-3">{b.bucket}</td>
                  <td className="mono-num nx-muted py-1.5 pr-3">{b.n.toLocaleString()}</td>
                  <td className="mono-num py-1.5 pr-3 text-rose-400">{(b.fraud_rate * 100).toFixed(2)}%</td>
                  <td className="mono-num py-1.5 pr-3 text-cyan-400">{(b.mean_pred * 100).toFixed(2)}%</td>
                  <td className="mono-num nx-heading py-1.5 pr-3">{b.mean_ll.toFixed(4)}</td>
                  <td className="mono-num py-1.5 font-semibold text-amber-400">{b.loss_ratio_vs_global.toFixed(2)}x</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="nx-muted mt-3 flex items-center gap-1.5 text-[11px]">
          <FlaskConical className="h-3.5 w-3.5 text-cyan-400" />
          <span>Notice these exact high-loss codebook buckets (`merchant_risk_score`, `cvv_retry_count == 2`, `hours_since_last_txn`) directly motivated View-D Exact TE!</span>
        </div>
      </PanelCard>

      {compareModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label="Experiment Side-by-Side Comparison"
        >
          <div className="nx-panel max-h-[88vh] w-full max-w-5xl overflow-y-auto rounded-2xl p-6 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-700/50 pb-3">
              <div>
                <span className="mono-num text-[10px] font-semibold uppercase tracking-widest text-violet-400">
                  NEXUS V2.1 · SIDE-BY-SIDE EXPERIMENT COMPARISON
                </span>
                <h3 className="font-display nx-heading text-lg font-bold">
                  Comparing {compareModal.compared_count} Controlled Runs
                </h3>
              </div>
              <button
                type="button"
                aria-label="Close Experiment Comparison"
                onClick={() => setCompareModal(null)}
                className="nx-muted hover:nx-heading rounded-lg p-1.5"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {compareModal.scope_mismatch_warning && (
              <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-500/45 bg-rose-500/15 p-3 text-xs text-rose-300">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <div>
                  <strong>Evaluation Scope Mismatch Guardrail:</strong> {compareModal.scope_mismatch_warning}
                </div>
              </div>
            )}

            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
              {compareModal.experiments.map((exp) => (
                <div key={exp.experiment_id} className="nx-panel-alt flex flex-col justify-between rounded-xl p-4 text-xs">
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="mono-num font-bold text-cyan-400">{exp.experiment_id}</span>
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                          DECISION_BADGE[exp.decision] ?? DECISION_BADGE.Baseline
                        }`}
                      >
                        {exp.decision}
                      </span>
                    </div>
                    <div className="nx-heading font-semibold">{exp.experiment_name}</div>
                    <div className="mono-num rounded bg-slate-900/50 px-2 py-1 text-[10px] text-amber-300">
                      Scope: {exp.eval_scope}
                    </div>
                    <div className="space-y-1 text-[11px]">
                      <div className="flex justify-between">
                        <span className="nx-muted">Baseline Ref:</span>
                        <span className="mono-num nx-heading">{exp.baseline_ref}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="nx-muted">Candidate AUC:</span>
                        <span className="mono-num text-cyan-400">{exp.candidate_auc.toFixed(6)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="nx-muted">Delta:</span>
                        <span className={`mono-num font-bold ${exp.metric_delta >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                          {exp.metric_delta >= 0 ? "+" : ""}
                          {exp.metric_delta.toFixed(6)}
                        </span>
                      </div>
                    </div>
                    <div className="border-t border-slate-700/40 pt-2 text-[11px]">
                      <span className="nx-muted block text-[10px] uppercase">Hypothesis</span>
                      <p className="nx-heading mt-0.5 leading-snug">{exp.hypothesis}</p>
                    </div>
                    <div className="border-t border-slate-700/40 pt-2 text-[11px]">
                      <span className="nx-muted block text-[10px] uppercase">Cause / Decision</span>
                      <p className="nx-heading mt-0.5 leading-snug">{exp.decision_cause}</p>
                    </div>
                  </div>
                  <div className="mono-num nx-muted mt-3 border-t border-slate-700/40 pt-2 text-[10px]">
                    {exp.source_file} {exp.linked_discovery_id ? `· ${exp.linked_discovery_id}` : ""}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
