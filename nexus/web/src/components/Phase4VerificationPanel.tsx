import { useState } from "react";
import { DataStatusBadge, UnavailablePanel, WidgetCard } from "../design/Primitives";
import type { V2ReleaseGateStatus, V2ServiceBenchmarkMetrics, V2VerificationResponse } from "../types/v2";

function fmtNum(val: number | undefined | null, digits = 6): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "n/a";
  return val.toFixed(digits);
}

function fmtCi(ci: number[] | undefined): string {
  if (!ci || ci.length !== 2) return "n/a";
  return `[${ci[0].toFixed(6)}, ${ci[1].toFixed(6)}]`;
}

function gateBadgeColor(status: V2ReleaseGateStatus): { border: string; text: string; bg: string } {
  switch (status) {
    case "PASS":
      return { border: "rgba(16,185,129,0.45)", text: "#34d399", bg: "rgba(16,185,129,0.10)" };
    case "CONDITIONAL":
    case "PENDING_PHASE6":
      return { border: "rgba(245,158,11,0.45)", text: "#fbbf24", bg: "rgba(245,158,11,0.10)" };
    default:
      return { border: "rgba(244,63,94,0.45)", text: "#fb7185", bg: "rgba(244,63,94,0.10)" };
  }
}

function ServiceBenchmarkCard({
  label,
  metrics,
}: {
  label: string;
  metrics: V2ServiceBenchmarkMetrics;
}) {
  const errCount = metrics.concurrent_burst?.unexpected_errors_count ?? 0;
  const f503 = metrics.concurrent_burst?.status_counts?.["503"] ?? 0;
  return (
    <div
      className="min-w-0 rounded-xl p-4 space-y-3"
      style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 flex-1">
          <h3 className="text-sm font-semibold break-words [overflow-wrap:anywhere]" style={{ fontFamily: "var(--nx-font-display)" }}>
            {label}
          </h3>
          <p className="text-[11px] nx-mono break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-text-2)" }}>
            {metrics.uvicorn_app} · workers={metrics.workers}
          </p>
        </div>
        <span
          className="nx-mono rounded-md px-2 py-0.5 text-[11px] font-semibold break-words [overflow-wrap:anywhere]"
          style={{
            border: "1px solid var(--nx-line)",
            color: metrics.free_tier_verdict === "ELIGIBLE_WITH_HEADROOM" ? "#34d399" : "#fbbf24",
          }}
        >
          {metrics.free_tier_verdict}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 text-xs">
        <div className="min-w-0 rounded-lg p-2" style={{ border: "1px solid var(--nx-line)" }}>
          <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>Idle RSS</div>
          <div className="nx-mono font-semibold">{metrics.startup_idle_rss_mb.toFixed(2)} MiB</div>
        </div>
        <div className="min-w-0 rounded-lg p-2" style={{ border: "1px solid var(--nx-line)" }}>
          <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>Cold Score RSS</div>
          <div className="nx-mono font-semibold">{metrics.cold_first_score_rss_mb.toFixed(2)} MiB</div>
        </div>
        <div className="min-w-0 rounded-lg p-2" style={{ border: "1px solid var(--nx-line)" }}>
          <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>Peak Burst RSS</div>
          <div className="nx-mono font-semibold" style={{ color: "var(--nx-cyan)" }}>
            {metrics.peak_concurrent_rss_mb.toFixed(2)} MiB
          </div>
        </div>
        <div className="min-w-0 rounded-lg p-2" style={{ border: "1px solid var(--nx-line)" }}>
          <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>512 MiB Headroom</div>
          <div className="nx-mono font-semibold">{metrics.headroom_under_512_mb.toFixed(2)} MiB</div>
        </div>
        <div className="min-w-0 rounded-lg p-2" style={{ border: "1px solid var(--nx-line)" }}>
          <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>Cold / Warm p95</div>
          <div className="nx-mono font-semibold">
            {metrics.cold_first_score_ms.toFixed(1)} / {metrics.warm_sequential_score_latency.p95_ms.toFixed(2)} ms
          </div>
        </div>
        <div className="min-w-0 rounded-lg p-2" style={{ border: "1px solid var(--nx-line)" }}>
          <div className="text-[10px] uppercase" style={{ color: "var(--nx-text-2)" }}>Burst Errors / 503s</div>
          <div className="nx-mono font-semibold">
            {errCount} err / {f503} fail-closed
          </div>
        </div>
      </div>

      <p className="text-[11px] break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-text-2)" }}>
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
      <UnavailablePanel
        title="Phase 4 Scientific Verification Unavailable"
        question="Do independently audited OOF predictions, concurrency RSS traces, and Mode A gates verify?"
        source="/api/v2/governance/verification"
        reason={error}
        onRetry={onReload}
      />
    );
  }

  if (loading && !data) {
    return (
      <WidgetCard
        title="Phase 4 Audit & Benchmarks"
        question="Loading independent reproducibility audit, RSS concurrency traces, and Mode A readiness..."
        source="/api/v2/governance/verification"
      >
        <p className="text-xs nx-mono" style={{ color: "var(--nx-text-2)" }}>
          Reading reproducibility_audit.json and benchmark_phase4.json...
        </p>
      </WidgetCard>
    );
  }

  if (!data) return null;

  const repro = data.reproducibility;
  const bench = data.benchmarks;
  const modeA = data.mode_a_readiness;

  return (
    <div className="space-y-6">
      <WidgetCard
        title="Phase 4 Release Gates & Option A1 Boundary"
        question="Which runtime guarantees are verified vs conditional or strictly disabled under Option A1?"
        source="/api/v2/governance/verification"
        status={data.provenance.data_status}
        evidenceNote={`Option ${data.option} · Dataset ${data.provenance.dataset_version} · ${latencyMs !== null ? `${latencyMs.toFixed(0)} ms` : "pending"}`}
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <DataStatusBadge status={data.data_status} />
            {modeA && (
              <span className="min-w-0 nx-mono break-words [overflow-wrap:anywhere]" style={{ color: "var(--nx-rose)" }}>
                FULL_ENSEMBLE: {modeA.mode_a_status} ({modeA.checkpoint_files_found.length}/{modeA.fold_estimators_required_for_mode_a} checkpoints)
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onReload}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 font-medium"
            style={{ border: "1px solid var(--nx-line)" }}
          >
            Refresh Verification
          </button>
        </div>

        <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
          {data.release_gates.map((gate) => {
            const c = gateBadgeColor(gate.status);
            return (
              <div
                key={gate.gate_id}
                className="min-w-0 rounded-xl p-3 space-y-1 text-xs break-words [overflow-wrap:anywhere]"
                style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="min-w-0 font-semibold break-words [overflow-wrap:anywhere]">{gate.area}</span>
                  <span
                    className="nx-mono rounded px-2 py-0.5 text-[10px] font-bold break-words [overflow-wrap:anywhere]"
                    style={{ border: `1px solid ${c.border}`, color: c.text, backgroundColor: c.bg }}
                  >
                    {gate.status}
                  </span>
                </div>
                <p style={{ color: "var(--nx-text-1)" }}>{gate.summary}</p>
                {gate.blocking_detail && (
                  <p className="text-[11px]" style={{ color: "var(--nx-text-2)" }}>
                    {gate.blocking_detail}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </WidgetCard>

      {repro && (
        <WidgetCard
          title="Phase 4B Independent Scientific Reproducibility Audit"
          question="Do frozen OOF vectors reproduce canonical 5-fold ROC-AUC, PR-AUC, LogLoss, Brier & ECE without retraining?"
          source="nexus/registry/reproducibility_audit.json"
          status="DERIVED"
          evidenceNote={`Rows ${repro.dataset_rows_verified.toLocaleString()} (${repro.dataset_positives_verified.toLocaleString()} fraud) · ${repro.exact_match_count} exact / ${repro.rounding_delta_count} rounding / ${repro.discrepancy_count} discrepancy · Concordance rho=${fmtNum(repro.surrogate_concordance.spearman_rho_vs_slot1, 6)}`}
        >
          {repro.discrepancies.length > 0 && (
            <div
              className="mb-4 min-w-0 rounded-xl p-3 text-xs space-y-1 break-words [overflow-wrap:anywhere]"
              style={{ border: "1px solid rgba(245,158,11,0.45)", backgroundColor: "rgba(245,158,11,0.08)" }}
            >
              <div className="font-semibold" style={{ color: "#fbbf24" }}>
                Openly Recorded Discrepancies ({repro.discrepancies.length})
              </div>
              {repro.discrepancies.map((d, idx) => (
                <div key={idx} className="space-y-0.5">
                  <div className="nx-mono">
                    {d.model_id} · {d.metric}: computed {d.computed} vs reported {d.reported ?? "n/a"} (|delta|={d.abs_delta})
                  </div>
                  <div className="text-[11px]" style={{ color: "var(--nx-text-2)" }}>
                    Source: {d.source_report} — {d.note}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="text-[11px] uppercase" style={{ borderBottom: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}>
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
                    <tr key={m.model_id} style={{ borderBottom: "1px solid var(--nx-line)" }}>
                      <td className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => setExpandedModel(isOpen ? null : m.model_id)}
                          className="nx-focus min-h-[44px] text-left font-semibold nx-mono hover:underline"
                          style={{ color: isOpen ? "var(--nx-cyan)" : "var(--nx-text-1)" }}
                        >
                          {m.model_id} {isOpen ? "[-]" : "[+folds]"}
                        </button>
                      </td>
                      <td className="py-2 pr-3 nx-mono font-semibold" style={{ color: "var(--nx-cyan)" }}>
                        {fmtNum(m.pooled.roc_auc, 6)}
                      </td>
                      <td className="py-2 pr-3 nx-mono">{fmtNum(m.pooled.pr_auc, 6)}</td>
                      <td className="py-2 pr-3 nx-mono">{fmtNum(m.pooled.logloss, 6)}</td>
                      <td className="py-2 pr-3 nx-mono">{fmtNum(m.pooled.brier_score, 6)}</td>
                      <td className="py-2 pr-3 nx-mono">{fmtNum(m.pooled.ece_quantile15, 6)}</td>
                      <td className="py-2 nx-mono text-[11px]" style={{ color: "var(--nx-text-2)" }}>
                        {ciText}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {expandedModel && (
            <div className="mt-4 rounded-xl p-3 space-y-2" style={{ border: "1px solid var(--nx-line)" }}>
              <div className="text-xs font-semibold nx-mono">
                5-Fold Stability &amp; Calibration Breakdown — {expandedModel}
              </div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[11px] nx-mono">
                  <thead>
                    <tr style={{ borderBottom: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}>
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
                      <tr key={f.fold} style={{ borderBottom: "1px solid var(--nx-line)" }}>
                        <td className="py-1.5 pr-3">F{f.fold}</td>
                        <td className="py-1.5 pr-3">{f.n_samples.toLocaleString()}</td>
                        <td className="py-1.5 pr-3">{fmtNum(f.roc_auc, 6)}</td>
                        <td className="py-1.5 pr-3">{fmtNum(f.pr_auc, 6)}</td>
                        <td className="py-1.5 pr-3">{fmtNum(f.ece_quantile15, 6)}</td>
                        <td className="py-1.5 pr-3">{fmtNum(f.cal_slope, 4)}</td>
                        <td className="py-1.5">{fmtNum(f.cal_intercept, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </WidgetCard>
      )}

      {bench && (
        <WidgetCard
          title="Phase 4C Latency & Sustained Concurrency RSS Benchmarks"
          question="How do cold start, warm sequential scoring, and 8-thread concurrency RSS compare against 512 MiB ceilings?"
          source="nexus/registry/benchmark_phase4.json"
          status="DERIVED"
          evidenceNote={`Platform ${String(bench.environment.platform ?? "unknown")} · Python ${String(bench.environment.python_version ?? "")} · Workers=1`}
        >
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <ServiceBenchmarkCard label="Clean-Room Inference API" metrics={bench.clean_room_api} />
            {bench.workbench_api && (
              <ServiceBenchmarkCard label="Workbench Analytical API" metrics={bench.workbench_api} />
            )}
          </div>
        </WidgetCard>
      )}

      {modeA && (
        <WidgetCard
          title="Phase 4D Mode A Full Ensemble Readiness (Disabled Option A1)"
          question="What exact serialized artifacts and runtime parity checks are missing before FULL_ENSEMBLE can unlock?"
          source="/api/v2/governance/verification"
          status="UNAVAILABLE"
          evidenceNote={`Status ${modeA.mode_a_status} · ${modeA.checkpoint_files_found.length} of ${modeA.fold_estimators_required_for_mode_a} checkpoints on disk · silent_fallback_permitted=${String(modeA.silent_fallback_permitted)}`}
        >
          <ul className="list-disc pl-5 space-y-1 text-xs" style={{ color: "var(--nx-text-2)" }}>
            {modeA.blocking_gates.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </WidgetCard>
      )}
    </div>
  );
}
