import { useMemo, useState } from "react";
import { ArrowLeft, Bookmark, BookmarkCheck, Download, GitCompare, Search, X } from "lucide-react";
import { api } from "../api";
import { EpistemicBadge, PanelCard } from "../components/PanelCard";
import { PlotlyChart } from "../components/PlotlyChart";
import type {
  ArchetypesResponse,
  DiscoveriesResponse,
  DiscoveryRecord,
  EdaResponse,
  EpistemicStatus,
  ForensicsXaiResponse,
  ThemeMode,
} from "../types";

interface DiscoveryEngineViewProps {
  discoveries: DiscoveriesResponse;
  eda: EdaResponse;
  archetypes: ArchetypesResponse;
  forensics: ForensicsXaiResponse;
  theme: ThemeMode;
  bookmarks: string[];
  onToggleBookmark: (id: string) => void;
  focusedId: string | null;
  onFocusDiscovery: (id: string | null) => void;
}

const EPISTEMIC_TABS: Array<"ALL" | EpistemicStatus> = [
  "ALL",
  "Validated",
  "Exploratory",
  "Rejected",
  "Inconclusive",
];

function DiscoveryEvidencePlot({
  discovery,
  eda,
  archetypes,
  forensics,
  theme,
}: {
  discovery: DiscoveryRecord;
  eda: EdaResponse;
  archetypes: ArchetypesResponse;
  forensics: ForensicsXaiResponse;
  theme: ThemeMode;
}) {
  const kind = discovery.evidence_view_type;

  if (kind === "codebooks") {
    const nums = [...eda.track2_distribution_science.numeric_distributions]
      .sort((a, b) => a.train_unique - b.train_unique)
      .slice(0, 10);
    return (
      <PlotlyChart
        theme={theme}
        height={320}
        data={[
          {
            type: "bar",
            orientation: "h",
            y: nums.map((r) => `${r.feature} (${r.combined_unique.toLocaleString()})`),
            x: nums.map((r) => r.codebook_collision_pct),
            marker: { color: "#10b981" },
            name: "Collision % across 999,944 rows",
          },
        ]}
        layout={{
          title: { text: "Finite Codebook Value Repetition Across 999,944 Rows", font: { size: 12 } },
          xaxis: { title: "Collision Rate (%)", range: [94, 100.3] },
          margin: { l: 170, r: 20, t: 36, b: 42 },
        }}
      />
    );
  }

  if (kind === "orig_vs_synth_drift") {
    const divs = eda.track3_orig_vs_synth.per_feature_divergence.filter((d) => d.type === "numeric");
    return (
      <PlotlyChart
        theme={theme}
        height={320}
        data={[
          {
            type: "bar",
            name: "Orig vs Synth nWD",
            x: divs.map((d) => d.feature),
            y: divs.map((d) => d.norm_wasserstein_std ?? 0),
            marker: { color: "#f59e0b" },
          },
          {
            type: "bar",
            name: "Train vs Test KS D",
            x: divs.map((d) => d.feature),
            y: divs.map((d) => d.ks_test_vs_train_stat ?? 0),
            marker: { color: "#00e5ff" },
          },
        ]}
        layout={{
          title: { text: "Orig (20k) vs Synth (700k) Drift vs Zero Train/Test Shift", font: { size: 12 } },
          barmode: "group",
          margin: { l: 50, r: 20, t: 36, b: 95 },
        }}
      />
    );
  }

  if (kind === "glm_interactions") {
    const pairs = eda.track6_feature_interactions.pairwise_glm_interactions;
    return (
      <PlotlyChart
        theme={theme}
        height={320}
        data={[
          {
            type: "bar",
            name: "Observed P(1,1) %",
            x: pairs.map((p) => p.pair),
            y: pairs.map((p) => p.observed_11_pct),
            marker: { color: "#00e5ff" },
          },
          {
            type: "bar",
            name: "Additive Log-Odds Expected %",
            x: pairs.map((p) => p.pair),
            y: pairs.map((p) => p.additive_logodds_expected_11_pct),
            marker: { color: "#8b5cf6" },
          },
        ]}
        layout={{
          title: { text: "Exact Closed-Form 2×2×2 Haldane-Anscombe Interaction Saturation", font: { size: 12 } },
          barmode: "group",
          margin: { l: 50, r: 20, t: 36, b: 110 },
        }}
      />
    );
  }

  if (kind === "archetype_isoforest") {
    const dec = archetypes.track5_fraud_archetypes.isolation_forest_deciles;
    return (
      <PlotlyChart
        theme={theme}
        height={320}
        data={[
          {
            type: "bar",
            x: dec.map((d) => `Decile ${d.decile}`),
            y: dec.map((d) => d.fraud_rate_pct),
            marker: { color: dec.map((d) => (d.decile >= 9 ? "#f43f5e" : "#8b5cf6")) },
            name: "Fraud Rate %",
          },
        ]}
        layout={{
          title: { text: `IsolationForest Anomaly Deciles (AUC=${archetypes.track5_fraud_archetypes.isolation_forest_auc.toFixed(4)} vs Supervised 0.9494)`, font: { size: 12 } },
          yaxis: { title: "Empirical Fraud Rate (%)" },
        }}
      />
    );
  }

  if (kind === "collision_ceiling") {
    const conf = forensics.track7_error_forensics.label_conflict_resolutions;
    return (
      <PlotlyChart
        theme={theme}
        height={320}
        data={[
          {
            type: "scatter",
            mode: "lines+markers",
            name: "Resolution Max AUC",
            x: conf.map((c) => c.resolution),
            y: conf.map((c) => c.resolution_empirical_max_auc),
            line: { color: "#10b981", width: 2.5 },
          },
          {
            type: "bar",
            name: "% Rows in Conflict Buckets",
            x: conf.map((c) => c.resolution),
            y: conf.map((c) => c.conflict_row_pct),
            yaxis: "y2",
            marker: { color: "#f59e0b", opacity: 0.45 },
          },
        ]}
        layout={{
          title: { text: "Multi-Resolution Hash Collisions vs Empirical Resolution Ceiling", font: { size: 12 } },
          yaxis: { title: "Ceiling ROC-AUC", range: [0.999, 1.0001] },
          yaxis2: { title: "Conflict Rows %", overlaying: "y", side: "right" },
        }}
      />
    );
  }

  if (kind === "vel0_neural_lift" || kind === "regime_complementarity") {
    const targetReg =
      kind === "vel0_neural_lift"
        ? forensics.track9_model_disagreement.regime_auc_comparison.find((r) => r.regime.includes("Velocity == 0.0"))
        : forensics.track9_model_disagreement.regime_auc_comparison[0];
    if (targetReg) {
      const fams = ["Slot1_Ensemble", "lgb_vd_3seed", "xgb_vd_3seed", "cat_vd_3seed", "spline_gam_vd", "tabm_ple", "nn_emb_ve"] as const;
      return (
        <PlotlyChart
          theme={theme}
          height={320}
          data={[
            {
              type: "bar",
              x: fams,
              y: fams.map((f) => targetReg[f]),
              marker: { color: fams.map((f) => (f === "tabm_ple" || f === "nn_emb_ve" ? "#8b5cf6" : "#00e5ff")) },
            },
          ]}
          layout={{
            title: { text: `Six-Family ROC-AUC Inside Regime: ${targetReg.regime}`, font: { size: 12 } },
            yaxis: { range: [0.915, 0.952] },
          }}
        />
      );
    }
  }

  if (kind === "flag5_inconclusive" || kind === "safe_harbors") {
    const stack = eda.track6_feature_interactions.risk_flag_stacking;
    return (
      <PlotlyChart
        theme={theme}
        height={320}
        data={[
          {
            type: "scatter",
            mode: "lines+markers",
            name: "Empirical Fraud %",
            x: stack.map((s) => `${s.active_flags} Flags (n=${s.count.toLocaleString()})`),
            y: stack.map((s) => s.fraud_rate_pct),
            error_y: {
              type: "data",
              symmetric: false,
              array: stack.map((s) => s.ci_high_pct - s.fraud_rate_pct),
              arrayminus: stack.map((s) => s.fraud_rate_pct - s.ci_low_pct),
            },
            line: { color: "#f59e0b", width: 2.5 },
          },
        ]}
        layout={{
          title: { text: "Binary Red-Flag Escalation & Exact 95% Wilson Uncertainty Intervals", font: { size: 12 } },
          yaxis: { title: "Fraud Rate (%)" },
        }}
      />
    );
  }

  // Fallback exact quantitative chart for precision/null discoveries using structural invariants or shifts
  const invs = eda.track1_dataset_forensics.structural_invariants;
  return (
    <PlotlyChart
      theme={theme}
      height={320}
      data={[
        {
          type: "bar",
          x: invs.map((i) => i.name),
          y: invs.map((i) => i.fraud_rate_pct),
          marker: { color: "#00e5ff" },
        },
      ]}
      layout={{
        title: { text: "Verified Structural Regimes & Boundary Fraud Rates", font: { size: 12 } },
        yaxis: { title: "Empirical Fraud Rate (%)" },
      }}
    />
  );
}

export function DiscoveryEngineView({
  discoveries,
  eda,
  archetypes,
  forensics,
  theme,
  bookmarks,
  onToggleBookmark,
  focusedId,
  onFocusDiscovery,
}: DiscoveryEngineViewProps) {
  const [epistemicFilter, setEpistemicFilter] = useState<"ALL" | EpistemicStatus>("ALL");
  const [searchTerm, setSearchTerm] = useState("");
  const [compareOpen, setCompareOpen] = useState(false);

  const focused = useMemo(
    () => discoveries.discoveries.find((d) => d.id === focusedId) ?? null,
    [discoveries.discoveries, focusedId],
  );

  const filtered = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    return discoveries.discoveries.filter((d) => {
      const okStatus = epistemicFilter === "ALL" || d.epistemic_status === epistemicFilter;
      const okQuery =
        !q ||
        d.id.toLowerCase().includes(q) ||
        d.title.toLowerCase().includes(q) ||
        d.track.toLowerCase().includes(q) ||
        d.statistical_evidence.toLowerCase().includes(q);
      return okStatus && okQuery;
    });
  }, [discoveries.discoveries, epistemicFilter, searchTerm]);

  const bookmarkedItems = useMemo(
    () => discoveries.discoveries.filter((d) => bookmarks.includes(d.id)),
    [discoveries.discoveries, bookmarks],
  );

  const counts = useMemo(() => {
    const m: Record<string, number> = { ALL: discoveries.discoveries.length };
    for (const s of ["Validated", "Exploratory", "Rejected", "Inconclusive"]) {
      m[s] = discoveries.discoveries.filter((d) => d.epistemic_status === s).length;
    }
    return m;
  }, [discoveries.discoveries]);

  if (focused) {
    const isSaved = bookmarks.includes(focused.id);
    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-700/40 pb-4">
          <button
            type="button"
            onClick={() => onFocusDiscovery(null)}
            className="nx-panel-alt nx-heading inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold hover:border-cyan-400/50"
          >
            <ArrowLeft className="h-3.5 w-3.5 text-cyan-400" />
            Back to Discovery Engine
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onToggleBookmark(focused.id)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                isSaved
                  ? "border-violet-500/50 bg-violet-500/20 text-violet-300"
                  : "nx-panel-alt nx-muted hover:nx-heading"
              }`}
            >
              {isSaved ? <BookmarkCheck className="h-3.5 w-3.5" /> : <Bookmark className="h-3.5 w-3.5" />}
              {isSaved ? "Bookmarked" : "Bookmark Finding"}
            </button>

            <a
              href={api.exportReportUrl("markdown", [focused.id])}
              download
              className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-cyan-300 hover:bg-cyan-500/25"
            >
              <Download className="h-3.5 w-3.5" />
              Export Brief (.md)
            </a>
          </div>
        </div>

        <div className="nx-panel rounded-2xl p-6">
          <div className="flex flex-wrap items-center gap-3">
            <span className="mono-num text-xs font-bold text-cyan-400">{focused.id}</span>
            <EpistemicBadge status={focused.epistemic_status} />
            <span className="nx-muted text-xs">{focused.track}</span>
          </div>
          <h2 className="font-display nx-heading mt-2 text-2xl font-bold">{focused.title}</h2>
          <p className="nx-muted mt-2 text-sm">{focused.hypothesis}</p>

          <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="nx-panel-alt rounded-xl p-4 text-xs leading-relaxed">
              <div className="font-semibold text-cyan-400">Statistical Evidence Trail</div>
              <p className="nx-heading mt-1.5">{focused.statistical_evidence}</p>
              <div className="mt-3 font-semibold text-emerald-400">Measured Effect Size</div>
              <p className="nx-heading mt-1">{focused.effect_size}</p>
            </div>

            <div className="nx-panel-alt rounded-xl p-4 text-xs leading-relaxed">
              <div className="font-semibold text-violet-400">Methodology & Sample Scope</div>
              <p className="nx-heading mt-1.5">{focused.methodology}</p>
              <p className="mono-num nx-muted mt-1">Sample: {focused.sample_size}</p>
              <div className="mt-3 font-semibold text-amber-400">Limitations & Causal Scope</div>
              <p className="nx-muted mt-1">{focused.limitations}</p>
            </div>
          </div>

          <div className="mt-6 rounded-xl border border-slate-700/40 p-3">
            <DiscoveryEvidencePlot
              discovery={focused}
              eda={eda}
              archetypes={archetypes}
              forensics={forensics}
              theme={theme}
            />
          </div>

          <div className="nx-panel-alt mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl px-4 py-2.5 text-xs">
            <span className="nx-muted">Validation Verdict: <strong className="nx-heading">{focused.validation_result}</strong></span>
            <code className="mono-num text-[11px] text-cyan-400">{focused.reproducibility}</code>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-700/40 pb-4">
        <div>
          <span className="mono-num text-[11px] font-semibold uppercase tracking-widest text-violet-400">
            ENV 02 · INTELLIGENCE DISCOVERY ENGINE
          </span>
          <h2 className="font-display nx-heading mt-1 text-2xl font-bold tracking-tight">
            Machine-Discovered Findings, Evidence Trails & Epistemic Audit
          </h2>
          <p className="nx-muted mt-1 text-xs">
            Every discovery links statistical tests, effect sizes, limitations, interactive verification plots, bookmarks & report export
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={bookmarks.length === 0}
            onClick={() => setCompareOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-violet-500/40 bg-violet-500/15 px-3 py-2 text-xs font-semibold text-violet-300 disabled:opacity-45"
          >
            <GitCompare className="h-3.5 w-3.5" />
            Compare ({bookmarks.length})
          </button>

          {(["markdown", "json", "csv"] as const).map((fmt) => (
            <a
              key={fmt}
              href={api.exportReportUrl(fmt, bookmarks.length > 0 ? bookmarks : undefined)}
              download
              className="nx-panel-alt nx-heading inline-flex items-center gap-1 rounded-xl px-3 py-2 text-xs font-semibold hover:border-cyan-400/40"
            >
              <Download className="h-3.5 w-3.5 text-cyan-400" />
              .{fmt === "markdown" ? "md" : fmt}
            </a>
          ))}
        </div>
      </header>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {EPISTEMIC_TABS.map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setEpistemicFilter(tab)}
              className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                epistemicFilter === tab
                  ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40"
                  : "nx-panel-alt nx-muted hover:nx-heading"
              }`}
            >
              {tab} ({counts[tab] ?? 0})
            </button>
          ))}
        </div>

        <div className="nx-panel-alt flex items-center gap-2 rounded-xl px-3 py-1.5">
          <Search className="h-3.5 w-3.5 text-slate-400" />
          <input
            type="text"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Filter findings by track or evidence..."
            className="nx-heading w-56 bg-transparent text-xs outline-none placeholder:text-slate-500"
          />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {filtered.map((d) => {
          const isSaved = bookmarks.includes(d.id);
          return (
            <article key={d.id} className="nx-panel flex flex-col justify-between rounded-2xl p-5">
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <span className="mono-num text-[11px] font-bold text-cyan-400">
                      {d.id} · {d.track}
                    </span>
                    <div className="mt-1.5">
                      <EpistemicBadge status={d.epistemic_status} />
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => onToggleBookmark(d.id)}
                    aria-label={`Bookmark ${d.id}`}
                    className={`rounded-lg border p-1.5 transition ${
                      isSaved
                        ? "border-violet-500/50 bg-violet-500/20 text-violet-300"
                        : "nx-panel-alt nx-muted hover:nx-heading"
                    }`}
                  >
                    {isSaved ? <BookmarkCheck className="h-4 w-4" /> : <Bookmark className="h-4 w-4" />}
                  </button>
                </div>

                <h3 className="font-display nx-heading mt-2.5 text-base font-bold">{d.title}</h3>
                <p className="nx-muted mt-2 text-xs leading-relaxed">{d.statistical_evidence}</p>
                <p className="mt-2 text-xs font-semibold text-cyan-400">Effect: {d.effect_size}</p>
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-700/40 pt-3">
                <span className="mono-num nx-muted text-[11px]">{d.sample_size}</span>
                <button
                  type="button"
                  onClick={() => onFocusDiscovery(d.id)}
                  className="rounded-lg bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-300 ring-1 ring-cyan-500/35 hover:bg-cyan-500/25"
                >
                  Open Investigation →
                </button>
              </div>
            </article>
          );
        })}
      </div>

      <PanelCard
        title="Benjamini-Hochberg Multiple-Testing Statistical Ledger"
        subtitle={`${discoveries.fdr_meta.n_hypotheses_tested} formally controlled tests preventing spurious findings`}
        badge={discoveries.fdr_meta.fdr_method}
        badgeTone="emerald"
      >
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead>
              <tr className="nx-muted border-b border-slate-700/40 text-[11px] uppercase">
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Hypothesis Tested</th>
                <th className="py-2 pr-3">Method</th>
                <th className="py-2 pr-3">FDR q-Value</th>
                <th className="py-2 pr-3">Effect Size</th>
                <th className="py-2">Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/40">
              {discoveries.statistical_tests.map((st) => (
                <tr key={st.id} className="hover:bg-cyan-500/5">
                  <td className="mono-num py-2 pr-3 font-semibold text-cyan-400">{st.id}</td>
                  <td className="nx-heading py-2 pr-3">{st.title}</td>
                  <td className="nx-muted py-2 pr-3">{st.test_name}</td>
                  <td className="mono-num py-2 pr-3">
                    {st.fdr_q_value === 0 ? "< 1e-300" : st.fdr_q_value.toExponential(2)}
                  </td>
                  <td className="nx-muted py-2 pr-3">{st.effect_size}</td>
                  <td className="py-2 font-medium text-emerald-400">{st.outcome}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </PanelCard>

      {compareOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label="Discovery Side-by-Side Comparison"
        >
          <div className="nx-panel max-h-[85vh] w-full max-w-5xl overflow-y-auto rounded-2xl p-6 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-700/40 pb-3">
              <h3 className="font-display nx-heading text-base font-bold">
                Side-by-Side Discovery Comparison ({bookmarkedItems.length})
              </h3>
              <button
                type="button"
                onClick={() => setCompareOpen(false)}
                className="nx-muted hover:nx-heading rounded p-1"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
              {bookmarkedItems.map((item) => (
                <div key={item.id} className="nx-panel-alt space-y-2 rounded-xl p-4 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="mono-num font-bold text-cyan-400">{item.id}</span>
                    <EpistemicBadge status={item.epistemic_status} />
                  </div>
                  <div className="nx-heading font-semibold">{item.title}</div>
                  <div className="text-emerald-400">Effect: {item.effect_size}</div>
                  <div className="nx-muted">{item.statistical_evidence}</div>
                  <div className="border-t border-slate-700/40 pt-2 text-[11px] text-amber-400">
                    Caveat: {item.limitations}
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
