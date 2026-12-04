import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Disc, HelpCircle, Info, RefreshCw, ShieldAlert, Table2, XCircle } from "lucide-react";
import type { DiscoveryStatus } from "./tokens";
import type { DataStatus } from "../types/bundle";

export function StatusChip({ status }: { status: DiscoveryStatus }) {
  const cfg: Record<
    DiscoveryStatus,
    { icon: React.ReactNode; colorVar: string; ariaLabel: string }
  > = {
    Validated: {
      icon: <CheckCircle2 size={14} aria-hidden="true" />,
      colorVar: "var(--nx-emerald)",
      ariaLabel: "Status: Validated",
    },
    Exploratory: {
      icon: <Disc size={14} aria-hidden="true" />,
      colorVar: "var(--nx-cyan)",
      ariaLabel: "Status: Exploratory",
    },
    Rejected: {
      icon: <XCircle size={14} aria-hidden="true" />,
      colorVar: "var(--nx-rose)",
      ariaLabel: "Status: Rejected",
    },
    Inconclusive: {
      icon: <HelpCircle size={14} aria-hidden="true" />,
      colorVar: "var(--nx-amber)",
      ariaLabel: "Status: Inconclusive",
    },
  };
  const item = cfg[status];
  return (
    <span
      aria-label={item.ariaLabel}
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium"
      style={{
        color: item.colorVar,
        border: `1px solid ${item.colorVar}`,
        backgroundColor: "var(--nx-glass)",
      }}
    >
      {item.icon}
      <span>{status}</span>
    </span>
  );
}

export interface WidgetCardProps {
  title: string;
  question: string;
  source: string;
  evidenceNote?: string;
  status?: DataStatus;
  children: React.ReactNode;
}

export function WidgetCard({ title, question, source, evidenceNote, status, children }: WidgetCardProps) {
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <section
      aria-label={title}
      className="nx-surface min-w-0 rounded-xl p-4 shadow-sm"
    >
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2 border-b pb-2.5" style={{ borderColor: "var(--nx-line)" }}>
        <div className="min-w-0 flex-1">
          <h2 className="text-base font-semibold break-words [overflow-wrap:anywhere]" style={{ fontFamily: "var(--nx-font-display)" }}>
            {title}
          </h2>
          <p className="mt-0.5 text-xs" style={{ color: "var(--nx-text-2)" }}>
            <strong className="font-medium" style={{ color: "var(--nx-text-1)" }}>Question:</strong> {question}
          </p>
        </div>

        <div className="relative flex flex-wrap items-center gap-2">
          {status && <DataStatusBadge status={status} />}
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            aria-expanded={open}
            className="nx-focus inline-flex min-h-[44px] items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium"
            style={{
              backgroundColor: "var(--nx-glass)",
              border: "1px solid var(--nx-line)",
              color: "var(--nx-cyan)",
            }}
          >
            <Info size={14} aria-hidden="true" />
            <span>Evidence</span>
          </button>

          {open && (
            <div
              role="dialog"
              aria-label={`Evidence metadata for ${title}`}
              className="nx-surface absolute right-0 z-20 mt-1.5 w-72 max-w-[calc(100vw-2rem)] rounded-lg p-3 text-xs shadow-lg"
            >
              <div className="flex items-center justify-between">
                <p className="font-semibold" style={{ color: "var(--nx-cyan)" }}>
                  Artifact Provenance
                </p>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  aria-label="Close evidence metadata"
                  className="nx-focus min-h-[44px] min-w-[44px] rounded px-2 text-xs"
                  style={{ color: "var(--nx-text-2)" }}
                >
                  Close
                </button>
              </div>
              <p className="mt-1 break-all nx-mono" style={{ color: "var(--nx-text-1)" }}>
                Source: {source}
              </p>
              <p className="mt-1.5" style={{ color: "var(--nx-text-2)" }}>
                {evidenceNote ?? "Aggregate statistics only (every cell enforces n >= 50). Synthetic benchmark; association, not causation."}
              </p>
            </div>
          )}
        </div>
      </div>

      <div className="min-w-0">{children}</div>

      <footer className="mt-3 flex flex-wrap items-center justify-between gap-2 pt-2 text-[11px]" style={{ borderTop: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}>
        <span className="min-w-0 nx-mono break-words [overflow-wrap:anywhere]">Source: {source}</span>
        <span>n &gt;= 50 enforced</span>
      </footer>
    </section>
  );
}

export function DataStatusBadge({ status }: { status: DataStatus }) {
  const cfg: Record<DataStatus, { colorVar: string; label: string }> = {
    REAL: { colorVar: "var(--nx-emerald)", label: "REAL" },
    DERIVED: { colorVar: "var(--nx-emerald)", label: "DERIVED" },
    SIMULATED: { colorVar: "var(--nx-amber)", label: "SIMULATED" },
    DEMO: { colorVar: "var(--nx-amber)", label: "DEMO" },
    STALE: { colorVar: "var(--nx-amber)", label: "STALE" },
    UNAVAILABLE: { colorVar: "var(--nx-rose)", label: "UNAVAILABLE" },
  };
  const item = cfg[status];
  return (
    <span
      data-data-status={status}
      className="inline-flex items-center rounded px-2 py-0.5 text-[11px] font-semibold tracking-wide nx-mono"
      style={{
        color: item.colorVar,
        border: `1px solid ${item.colorVar}`,
        backgroundColor: "var(--nx-glass)",
      }}
    >
      {item.label}
    </span>
  );
}

export function SimulationBanner({ surrogateAuc }: { surrogateAuc?: number | null }) {
  const aucText =
    typeof surrogateAuc === "number" && Number.isFinite(surrogateAuc)
      ? `(${surrogateAuc.toFixed(6)} reference OOF AUC)`
      : "(awaiting API surrogate reference AUC)";
  return (
    <div
      role="note"
      aria-label="Simulation disclaimer"
      className="flex items-start gap-3 rounded-xl p-3.5 text-sm"
      style={{
        backgroundColor: "rgba(245, 158, 11, 0.12)",
        border: "1px solid var(--nx-amber)",
        color: "var(--nx-text-1)",
      }}
    >
      <ShieldAlert size={20} className="mt-0.5 shrink-0" style={{ color: "var(--nx-amber)" }} aria-hidden="true" />
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <span
            className="rounded px-2 py-0.5 text-xs font-bold tracking-wider nx-mono"
            style={{ backgroundColor: "var(--nx-amber)", color: "var(--nx-on-accent)" }}
          >
            SIMULATION
          </span>
          <DataStatusBadge status="SIMULATED" />
          <span className="font-semibold">Transparent Additive Surrogate Only — Not the 45-Model Stack</span>
        </div>
        <p className="mt-1 text-xs" style={{ color: "var(--nx-text-2)" }}>
          Outputs derive strictly from user-supplied hypothetical scenarios over a raw-feature Spline-GAM table {aucText}.
          Not real customer transactions and never an automated fraud decision system.
        </p>
      </div>
    </div>
  );
}

export function UnavailablePanel({
  title,
  question,
  source,
  reason,
  onRetry,
}: {
  title: string;
  question: string;
  source: string;
  reason: string;
  onRetry?: () => void;
}) {
  return (
    <WidgetCard title={title} question={question} source={source}>
      <div
        role="alert"
        className="flex flex-col gap-3 rounded-xl p-4 text-xs"
        style={{
          backgroundColor: "rgba(244, 63, 94, 0.08)",
          border: "1px solid var(--nx-rose)",
          color: "var(--nx-text-1)",
        }}
      >
        <div className="flex flex-wrap items-center gap-2">
          <AlertTriangle size={16} style={{ color: "var(--nx-rose)" }} aria-hidden="true" />
          <DataStatusBadge status="UNAVAILABLE" />
          <span className="font-semibold">Verified data unavailable (mock fallback disabled)</span>
        </div>
        <p className="nx-mono" style={{ color: "var(--nx-text-2)" }}>
          {reason}
        </p>
        {onRetry && (
          <div>
            <button
              type="button"
              onClick={onRetry}
              className="nx-focus inline-flex min-h-[44px] items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium"
              style={{ border: "1px solid var(--nx-line)", color: "var(--nx-cyan)", backgroundColor: "var(--nx-glass)" }}
            >
              <RefreshCw size={14} aria-hidden="true" />
              <span>Retry API Fetch</span>
            </button>
          </div>
        )}
      </div>
    </WidgetCard>
  );
}

export function DataTableToggle<T extends object>({
  caption,
  columns,
  rows,
}: {
  caption: string;
  columns: { key: keyof T; label: string }[];
  rows: T[];
}) {
  const [showTable, setShowTable] = useState(true);

  return (
    <div className="mt-2">
      <button
        type="button"
        onClick={() => setShowTable((v) => !v)}
        className="nx-focus inline-flex min-h-[44px] items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs"
        style={{ border: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}
      >
        <Table2 size={14} aria-hidden="true" />
        <span>{showTable ? "Hide" : "Show"} accessible data table ({rows.length} rows)</span>
      </button>

      {showTable && (
        <div className="mt-2 overflow-x-auto rounded-lg" style={{ border: "1px solid var(--nx-line)" }}>
          <table className="w-full border-collapse text-left text-xs">
            <caption className="sr-only">{caption}</caption>
            <thead>
              <tr style={{ backgroundColor: "var(--nx-glass)", color: "var(--nx-text-2)" }}>
                {columns.map((c) => (
                  <th key={String(c.key)} className="px-3 py-2 font-medium">
                    {c.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, idx) => (
                <tr key={idx} style={{ borderTop: "1px solid var(--nx-line)" }}>
                  {columns.map((c) => (
                    <td key={String(c.key)} className="px-3 py-1.5 nx-mono">
                      {String(r[c.key] ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
