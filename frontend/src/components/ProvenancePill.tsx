import type { ProvenanceEnvelope, V2DataStatus } from "../types/v2";

const PILL_STYLES: Record<
  V2DataStatus,
  { border: string; bg: string; text: string; dot: string; label: string }
> = {
  REAL: {
    border: "border-emerald-500/40",
    bg: "bg-emerald-500/15",
    text: "text-emerald-400",
    dot: "bg-emerald-400",
    label: "REAL",
  },
  DERIVED: {
    border: "border-cyan-500/40",
    bg: "bg-cyan-500/15",
    text: "text-cyan-400",
    dot: "bg-cyan-400",
    label: "DERIVED",
  },
  SIMULATED: {
    border: "border-violet-500/40",
    bg: "bg-violet-500/15",
    text: "text-violet-400",
    dot: "bg-violet-400",
    label: "SIMULATED",
  },
  DEMO: {
    border: "border-amber-500/40",
    bg: "bg-amber-500/15",
    text: "text-amber-400",
    dot: "bg-amber-400",
    label: "DEMO",
  },
  STALE: {
    border: "border-amber-500/40",
    bg: "bg-amber-500/15",
    text: "text-amber-400",
    dot: "bg-amber-400",
    label: "STALE",
  },
  UNAVAILABLE: {
    border: "border-rose-500/40",
    bg: "bg-rose-500/15",
    text: "text-rose-400",
    dot: "bg-rose-400",
    label: "UNAVAILABLE",
  },
};

export function ProvenancePill({
  status,
  source,
  compact = false,
}: {
  status: V2DataStatus;
  source?: string | null;
  compact?: boolean;
}) {
  const style = PILL_STYLES[status] ?? PILL_STYLES.UNAVAILABLE;
  return (
    <span
      aria-label={`Data status: ${style.label}`}
      className={`mono-num inline-flex max-w-full items-center gap-1.5 rounded-full border ${style.border} ${style.bg} ${style.text} ${
        compact ? "px-2 py-0.5 text-[10px]" : "px-2.5 py-1 text-[11px]"
      } font-semibold`}
      title={source ? `Source: ${source}` : undefined}
    >
      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${style.dot}`} />
      <span className="shrink-0">{style.label}</span>
      {source && !compact && (
        <span className="min-w-0 max-w-[190px] truncate font-normal opacity-80">· {source}</span>
      )}
    </span>
  );
}

export function ProvenanceBanner({
  provenance,
  note,
}: {
  provenance?: ProvenanceEnvelope | null;
  note?: string;
}) {
  if (!provenance) return null;
  return (
    <div className="nx-panel-alt flex flex-wrap items-center justify-between gap-2 rounded-xl px-3.5 py-2 text-[11px]">
      <div className="flex flex-wrap items-center gap-2">
        <ProvenancePill status={provenance.data_status} source={provenance.source} />
        <span className="mono-num nx-muted">
          Dataset {provenance.dataset_version} · Model {provenance.model_version}
        </span>
      </div>
      <div className="mono-num nx-muted flex flex-wrap items-center gap-2 text-[10px]">
        {provenance.sample_count !== null && (
          <span>n={provenance.sample_count.toLocaleString()}</span>
        )}
        {provenance.generated_at && <span>Generated {provenance.generated_at}</span>}
        {note && <span className="text-cyan-400">{note}</span>}
      </div>
    </div>
  );
}
