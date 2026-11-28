import type { ReactNode } from "react";

interface PanelCardProps {
  title: string;
  subtitle?: string;
  badge?: string;
  badgeTone?: "cyan" | "emerald" | "amber" | "rose" | "indigo";
  children: ReactNode;
  className?: string;
}

const BADGE_CLASSES: Record<NonNullable<PanelCardProps["badgeTone"]>, string> = {
  cyan: "border-cyan-500/30 bg-cyan-500/10 text-cyan-300",
  emerald: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  amber: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  rose: "border-rose-500/30 bg-rose-500/10 text-rose-300",
  indigo: "border-indigo-500/30 bg-indigo-500/10 text-indigo-300",
};

export function PanelCard({
  title,
  subtitle,
  badge,
  badgeTone = "cyan",
  children,
  className = "",
}: PanelCardProps) {
  return (
    <section
      className={`rounded-xl border border-slate-800/80 bg-[#0f172a]/90 p-5 shadow-lg shadow-black/30 backdrop-blur-sm ${className}`}
    >
      <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-slate-100">{title}</h3>
          {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {badge && (
          <span
            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${BADGE_CLASSES[badgeTone]}`}
          >
            {badge}
          </span>
        )}
      </div>
      {children}
    </section>
  );
}

interface StatTileProps {
  label: string;
  value: string;
  detail: string;
  accent?: string;
}

export function StatTile({ label, value, detail, accent = "text-cyan-300" }: StatTileProps) {
  return (
    <div className="rounded-xl border border-slate-800/80 bg-[#0f172a]/90 p-4 shadow-md shadow-black/20">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className={`mono-num mt-1.5 text-2xl font-bold tracking-tight ${accent}`}>{value}</div>
      <div className="mt-1 text-xs text-slate-400">{detail}</div>
    </div>
  );
}
