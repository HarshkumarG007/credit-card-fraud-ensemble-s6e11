import type { ReactNode } from "react";
import { CheckCircle2, Compass, HelpCircle, XCircle } from "lucide-react";
import type { EpistemicStatus } from "../types";

interface PanelCardProps {
  title: string;
  subtitle?: string;
  badge?: string;
  badgeTone?: "cyan" | "violet" | "emerald" | "amber" | "coral";
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}

const BADGE_CLASSES: Record<NonNullable<PanelCardProps["badgeTone"]>, string> = {
  cyan: "border-cyan-500/35 bg-cyan-500/10 text-cyan-400",
  violet: "border-violet-500/35 bg-violet-500/10 text-violet-400",
  emerald: "border-emerald-500/35 bg-emerald-500/10 text-emerald-400",
  amber: "border-amber-500/35 bg-amber-500/10 text-amber-400",
  coral: "border-rose-500/35 bg-rose-500/10 text-rose-400",
};

export function PanelCard({
  title,
  subtitle,
  badge,
  badgeTone = "cyan",
  action,
  children,
  className = "",
}: PanelCardProps) {
  return (
    <section className={`nx-panel rounded-2xl p-5 shadow-lg shadow-black/20 ${className}`}>
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="font-display nx-heading text-sm font-semibold tracking-wide">{title}</h3>
          {subtitle && <p className="nx-muted mt-0.5 text-xs leading-relaxed">{subtitle}</p>}
        </div>
        <div className="flex items-center gap-2">
          {badge && (
            <span
              className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${BADGE_CLASSES[badgeTone]}`}
            >
              {badge}
            </span>
          )}
          {action}
        </div>
      </div>
      {children}
    </section>
  );
}

interface StatTileProps {
  label: string;
  value: string;
  detail: string;
  tone?: "cyan" | "violet" | "emerald" | "amber" | "coral";
}

const TILE_ACCENTS: Record<NonNullable<StatTileProps["tone"]>, string> = {
  cyan: "text-cyan-400",
  violet: "text-violet-400",
  emerald: "text-emerald-400",
  amber: "text-amber-400",
  coral: "text-rose-400",
};

export function StatTile({ label, value, detail, tone = "cyan" }: StatTileProps) {
  return (
    <div className="nx-panel rounded-2xl p-4 shadow-md shadow-black/15">
      <div className="nx-muted text-[11px] font-semibold uppercase tracking-wider">{label}</div>
      <div className={`mono-num mt-1.5 text-2xl font-bold tracking-tight ${TILE_ACCENTS[tone]}`}>{value}</div>
      <div className="nx-muted mt-1 text-xs">{detail}</div>
    </div>
  );
}

const EPISTEMIC_META: Record<
  EpistemicStatus,
  { cls: string; icon: typeof CheckCircle2 }
> = {
  Validated: {
    cls: "border-emerald-500/35 bg-emerald-500/15 text-emerald-400",
    icon: CheckCircle2,
  },
  Exploratory: {
    cls: "border-violet-500/35 bg-violet-500/15 text-violet-400",
    icon: Compass,
  },
  Rejected: {
    cls: "border-rose-500/35 bg-rose-500/15 text-rose-400",
    icon: XCircle,
  },
  Inconclusive: {
    cls: "border-amber-500/35 bg-amber-500/15 text-amber-400",
    icon: HelpCircle,
  },
};

export function EpistemicBadge({ status }: { status: EpistemicStatus }) {
  const meta = EPISTEMIC_META[status] ?? EPISTEMIC_META.Validated;
  const Icon = meta.icon;
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${meta.cls}`}>
      <Icon className="h-3 w-3" />
      {status}
    </span>
  );
}
