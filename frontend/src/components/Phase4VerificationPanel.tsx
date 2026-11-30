import { useState } from "react";
import { RefreshCw, ShieldAlert, ShieldCheck } from "lucide-react";
import { ProvenancePill } from "./ProvenancePill";
import type {
  V2DataStatus,
  V2ReleaseGateStatus,
  V2ServiceBenchmarkMetrics,
  V2VerificationResponse,
} from "../types/v2";

function fmtNum(val: number | undefined | null, digits = 6): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "n/a";
  return val.toFixed(digits);
}

function fmtCi(ci: number[] | undefined): string {
  if (!ci || ci.length !== 2) return "n/a";
  return `[${ci[0].toFixed(6)}, ${ci[1].toFixed(6)}]`;
}

function gatePillClass(status: V2ReleaseGateStatus): string {
  switch (status) {
    case "PASS":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "CONDITIONAL":
    case "PENDING_PHASE6":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    default:
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
  }
}

function BenchmarkServiceCard({
  title,
  metrics,
}: {
  title: string;
  metrics: V2ServiceBenchmarkMetrics;
}) {
  const errCount = metrics.concurrent_burst?.unexpected_errors_count ?? 0;
  const f503 = metrics.concurrent_burst?.status_counts?.["503"] ?? 0;
  return (
    <div className="nx-panel-alt rounded-2xl p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="nx-heading text-sm font-semibold">{title}</h3>
          <p className="mono-num nx-muted text-[11px]">
            {metrics.uvicorn_app} · workers={metrics.workers}
          </p>
        </div>
        <span
          className={`mono-num rounded-lg border px-2 py-0.5 text-[11px] font-semibold ${
            metrics.free_tier_verdict === "ELIGIBLE_WITH_HEADROOM"
              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              : "border-amber-500/40 bg-amber-500/15 text-amber-300"
          }`}
        >
          {metrics.free_tier_verdict}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 text-xs">
        <div className="rounded-xl border border-slate-700/40 p-2.5">
          <div className="nx-muted text-[10px]">Idle RSS</div>
          <div className="mono-num nx-heading mt-0.5 font-semibold">{metrics.startup_idle_rss_mb.toFixed(2)} MiB</div>
        </div>
        <div className="rounded-xl border border-slate-700/40 p-2.5">
          <div className="nx-muted text-[10px]">Cold First Score RSS</div>
          <div className="mono-num nx-heading mt-0.5 font-semibold">{metrics.cold_first_score_rss_mb.toFixed(2)} MiB</div>
        </div>
        <div className="rounded-xl border border-slate-700/40 p-2.5">
          <div className="nx-muted text-[10px]">Peak Burst RSS</div>
          <div className="mono-num mt-0.5 font-bold text-cyan-400">{metrics.peak_concurrent_rss_mb.toFixed(2)} MiB</div>
        </div>
        <div className="rounded-xl border border-slate-700/40 p-2.5">
          <div className="nx-muted text-[10px]">512 MiB Headroom</div>
          <div className="mono-num nx-heading mt-0.5 font-semibold">{metrics.headroom_under_512_mb.toFixed(2)} MiB</div>
        </div>
        <div className="rounded-xl border border-slate-700/40 p-2.5">
          <div className="nx-muted text-[10px]">Cold / Warm p95</div>
          <div className="mono-num nx-heading mt-0.5 font-semibold">
            {metrics.cold_first_score_ms.toFixed(1)} / {metrics.warm_sequential_score_latency.p95_ms.toFixed(2)} ms
          </div>
        </div>
        <div className="rounded-xl border border-slate-700/40 p-2.5">
          <div className="nx-muted text-[10px]">Burst Errors / 503</div>
          <div className="mono-num nx-heading mt-0.5 font-semibold">
            {errCount} err / {f503} refused
          </div>
        </div>
      </div>

      <p className="nx-muted text-[11px]">
        {metrics.free_tier_note} (Retention vs cold: {metrics.rss_retention_after_cold_mb >= 0 ? "+" : ""}
        {metrics.rss_retention_after_cold_mb.toFixed(2)} MiB · Throughput {metrics.concurrent_burst.throughput_rps.toFixed(1)} req/s)
      </p>
    </div>
  );
}

export function Phase4VerificationPanel({
  data,
  loading,
  error,
  latencyMs,
  onReload,
}: {
  data: V2VerificationResponse | null;
  loading: boolean;
  error: string | null;
  latencyMs: number | null;
  onReload: () => void;
}) {
  const [expandedModel, setExpandedModel] = useState<string | null>("Slot1_F1_Pruned_RankLogit");

  if (error) {
    return (
      <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-300">
        <span>Phase 4 verification UNAVAILABLE: {error}</span>
        <button
          type="button"
          onClick={onReload}
          className="rounded-lg border border-rose-400/50 bg-rose-500/20 px-3 py-1.5 text-xs font-semibold text-rose-100"
        >
          Retry Verification
        </button>
      </div>
    );
  }

  if (loading && !data) {
    return (
      <div className="nx-panel rounded-2xl p-6 text-xs nx-muted">
        Loading Phase 4 reproducibility audit, concurrency RSS benchmarks, and Mode A readiness...
      </div>
    );
  }

  if (!data) return null;

  const repro = data.reproducibility;
  const bench = data.benchmarks;
  const modeA = data.mode_a_readiness;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <ProvenancePill
            status={data.data_status as V2DataStatus}
            source={data.provenance.source}
            compact
          />
          {modeA && (
            <span className="mono-num rounded-lg border border-rose-500/40 bg-rose-500/15 px-2.5 py-1 text-[11px] font-semibold text-rose-300">
              Mode A FULL_ENSEMBLE: {modeA.mode_a_status} ({modeA.checkpoint_files_found.length}/{modeA.fold_estimators_required_for_mode_a})
            </span>
          )}
          <span className="mono-num nx-muted">
            {latencyMs !== null ? `${latencyMs.toFixed(0)} ms` : "pending"}
          </span>
        </div>
        <button
          type="button"
          onClick={onReload}
          className="nx-panel-alt nx-heading inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold hover:border-cyan-400/50"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Verification
        </button>
      </div>

      <section className="nx-panel rounded-2xl p-4 space-y-3">
        <div className="flex items-center gap-2 text-xs font-semibold nx-heading">
          <ShieldCheck className="h-4 w-4 text-cyan-400" />
          Phase 4 Release Gates &amp; Option A1 Exit Criteria
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {data.release_gates.map((gate) => (
            <div key={gate.gate_id} className="nx-panel-alt rounded-xl p-3 space-y-1 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="nx-heading font-semibold">{gate.area}</span>
                <span className={`mono-num rounded-md border px-2 py-0.5 text-[10px] font-bold ${gatePillClass(gate.status)}`}>
                  {gate.status}
                </span>
              </div>
              <p className="nx-heading">{gate.summary}</p>
              {gate.blocking_detail && <p className="nx-muted text-[11px]">{gate.blocking_detail}</p>}
            </div>
          ))}
        </div>
      </section>

      {repro && (
        <section className="nx-panel rounded-2xl p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="nx-heading text-sm font-semibold">
                Phase 4B Independent OOF Reproducibility Audit
              </h3>
              <p className="mono-num nx-muted text-[11px]">
                {repro.dataset_rows_verified.toLocaleString()} rows ({repro.dataset_positives_verified.toLocaleString()} fraud) ·{" "}
                {repro.exact_match_count} exact / {repro.rounding_delta_count} rounding / {repro.discrepancy_count} discrepancy ·{" "}
                Spearman vs Slot 1 = {fmtNum(repro.surrogate_concordance.spearman_rho_vs_slot1, 6)}
              </p>
            </div>
          </div>

          {repro.discrepancies.length > 0 && (
            <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200 space-y-1">
              <div className="flex items-center gap-1.5 font-semibold">
                <ShieldAlert className="h-4 w-4 text-amber-400" />
                Openly Recorded Metric Discrepancies ({repro.discrepancies.length})
              </div>
              {repro.discrepancies.map((d, idx) => (
                <div key={idx} className="space-y-0.5">
                  <div className="mono-num">
                    {d.model_id} · {d.metric}: computed {d.computed} vs reported {d.reported ?? "n/a"} (|delta|={d.abs_delta})
                  </div>
                  <div className="text-[11px] text-amber-300/90">
                    {d.source_report}: {d.note}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-700/50 nx-muted">
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">ROC-AUC</th>
                  <th className="py-2 pr-3">PR-AUC</th>
                  <th className="py-2 pr-3">LogLoss</th>
                  <th className="py-2 pr-3">Brier</th>
                  <th className="py-2 pr-3">ECE-15</th>
                  <th className="py-2">Bootstrap / H-M 95% CI</th>
                </tr>
              </thead>
              <tbody>
                {repro.audited_models.map((m) => {
                  const isOpen = expandedModel === m.model_id;
                  const ciText = m.uncertainty.roc_auc_bootstrap_ci95
                    ? `Boot ${fmtCi(m.uncertainty.roc_auc_bootstrap_ci95)}`
                    : `H-M ${fmtCi(m.uncertainty.hanley_mcneil_auc_ci95)}`;
                  return (
                    <tr key={m.model_id} className="border-b border-slate-800/40">
                      <td className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => setExpandedModel(isOpen ? null : m.model_id)}
                          className={`mono-num text-left font-semibold hover:underline ${isOpen ? "text-cyan-400" : "nx-heading"}`}
                        >
                          {m.model_id} {isOpen ? "[-]" : "[+folds]"}
                        </button>
                      </td>
                      <td className="mono-num py-2 pr-3 font-semibold text-cyan-400">{fmtNum(m.pooled.roc_auc, 6)}</td>
                      <td className="mono-num py-2 pr-3 nx-heading">{fmtNum(m.pooled.pr_auc, 6)}</td>
                      <td className="mono-num py-2 pr-3 nx-muted">{fmtNum(m.pooled.logloss, 6)}</td>
                      <td className="mono-num py-2 pr-3 nx-muted">{fmtNum(m.pooled.brier_score, 6)}</td>
                      <td className="mono-num py-2 pr-3 nx-muted">{fmtNum(m.pooled.ece_quantile15, 6)}</td>
                      <td className="mono-num py-2 text-[11px] nx-muted">{ciText}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {expandedModel && (
            <div className="nx-panel-alt rounded-xl p-3 space-y-2">
              <div className="mono-num nx-heading text-xs font-semibold">
                5-Fold Stability &amp; Calibration Breakdown — {expandedModel}
              </div>
              <div className="overflow-x-auto">
                <table className="mono-num w-full border-collapse text-left text-[11px]">
                  <thead>
                    <tr className="border-b border-slate-700/50 nx-muted">
                      <th className="py-1.5 pr-3">Fold</th>
                      <th className="py-1.5 pr-3">Rows</th>
                      <th className="py-1.5 pr-3">ROC-AUC</th>
                      <th className="py-1.5 pr-3">PR-AUC</th>
                      <th className="py-1.5 pr-3">ECE-15</th>
                      <th className="py-1.5 pr-3">Slope</th>
                      <th className="py-1.5">Intercept</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(repro.audited_models.find((x) => x.model_id === expandedModel)?.folds ?? []).map((f) => (
                      <tr key={f.fold} className="border-b border-slate-800/40">
                        <td className="py-1.5 pr-3 nx-heading">F{f.fold}</td>
                        <td className="py-1.5 pr-3 nx-muted">{f.n_samples.toLocaleString()}</td>
                        <td className="py-1.5 pr-3 text-cyan-400">{fmtNum(f.roc_auc, 6)}</td>
                        <td className="py-1.5 pr-3 nx-heading">{fmtNum(f.pr_auc, 6)}</td>
                        <td className="py-1.5 pr-3 nx-muted">{fmtNum(f.ece_quantile15, 6)}</td>
                        <td className="py-1.5 pr-3 nx-muted">{fmtNum(f.cal_slope, 4)}</td>
                        <td className="py-1.5 nx-muted">{fmtNum(f.cal_intercept, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {bench && (
        <section className="nx-panel rounded-2xl p-4 space-y-3">
          <div>
            <h3 className="nx-heading text-sm font-semibold">
              Phase 4C Latency &amp; Sustained Concurrency RSS Benchmarks
            </h3>
            <p className="mono-num nx-muted text-[11px]">
              Platform {String(bench.environment.platform ?? "unknown")} · Python {String(bench.environment.python_version ?? "")} · Workers=1
            </p>
          </div>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <BenchmarkServiceCard title="Clean-Room Inference API" metrics={bench.clean_room_api} />
            {bench.workbench_api && (
              <BenchmarkServiceCard title="Workbench Analytical API" metrics={bench.workbench_api} />
            )}
          </div>
        </section>
      )}

      {modeA && (
        <section className="nx-panel rounded-2xl p-4 space-y-2 border border-rose-500/30">
          <div className="mono-num text-xs font-semibold text-rose-300">
            Phase 4D Mode A Full Ensemble Blocking Prerequisites ({modeA.mode_a_status})
          </div>
          <ul className="list-disc pl-5 space-y-1 text-xs nx-muted">
            {modeA.blocking_gates.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
