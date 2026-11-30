import { useEffect, useState } from "react";
import {
  Activity,
  Bookmark,
  BrainCircuit,
  Compass,
  Cpu,
  FileCheck2,
  FlaskConical,
  GitCompare,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Moon,
  X,
} from "lucide-react";
import type {
  DiscoveryRecord,
  HealthResponse,
  MotionMode,
  NexusEnvironment,
  ThemeMode,
} from "../types";
import type { V2HealthResponse } from "../types/v2";
import { ProvenancePill } from "./ProvenancePill";

interface CommandDockProps {
  activeEnv: NexusEnvironment;
  onSelectEnv: (env: NexusEnvironment) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  motionMode: MotionMode;
  onCycleMotion: () => void;
  health: HealthResponse | null;
  v2Health?: V2HealthResponse | null;
  v2LatencyMs?: number | null;
  bookmarkCount: number;
  discoveries: DiscoveryRecord[];
  onJumpDiscovery: (id: string) => void;
}

export const ENV_NAV: Array<{
  id: NexusEnvironment;
  code: string;
  label: string;
  sub: string;
  icon: typeof Activity;
}> = [
  { id: "entry", code: "00", label: "Intelligence Core", sub: "3D Signal Core", icon: Sparkles },
  { id: "command", code: "01", label: "Command Center", sub: "Models & Diversity", icon: Activity },
  { id: "discoveries", code: "02", label: "Discovery Engine", sub: "Investigate & Export", icon: FlaskConical },
  { id: "autopsy", code: "07", label: "Autopsy Lab", sub: "Experiments & Causes", icon: GitCompare },
  { id: "dataset", code: "03", label: "Data & DuckDB Lab", sub: "Shift & 3D Copula", icon: Compass },
  { id: "archetypes", code: "04", label: "Archetype & Failures", sub: "3D Terrain & XAI", icon: BrainCircuit },
  { id: "ensemble", code: "05", label: "Ensemble & ROI", sub: "Calibration & Queue", icon: Cpu },
  { id: "sandbox", code: "06", label: "Live Simulation", sub: "Surrogate & Recourse", icon: SlidersHorizontal },
  { id: "trust", code: "08", label: "Trust & Governance", sub: "Cards, Quality & Audit", icon: FileCheck2 },
];

export function CommandDock({
  activeEnv,
  onSelectEnv,
  theme,
  onToggleTheme,
  motionMode,
  onCycleMotion,
  health,
  v2Health = null,
  v2LatencyMs = null,
  bookmarkCount,
  discoveries,
  onJumpDiscovery,
}: CommandDockProps) {
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [query, setQuery] = useState("");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      } else if (e.key === "Escape") {
        setPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const qLower = query.trim().toLowerCase();
  const matchedDiscoveries = discoveries.filter(
    (d) =>
      d.id.toLowerCase().includes(qLower) ||
      d.title.toLowerCase().includes(qLower) ||
      d.epistemic_status.toLowerCase().includes(qLower),
  );

  return (
    <>
      <header className="nx-panel sticky top-0 z-40 border-b px-4 py-3 sm:px-6">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => onSelectEnv("entry")}
              className="flex items-center gap-2.5 text-left"
            >
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-500/40 bg-cyan-500/15 text-cyan-400">
                <ShieldCheck className="h-5 w-5" />
              </div>
              <div>
                <div className="font-display nx-heading flex items-center gap-2 text-sm font-bold tracking-wider">
                  NEXUS <span className="text-cyan-400">//</span> FRAUD INTELLIGENCE
                </div>
                <div className="nx-muted text-[10px] tracking-wide">
                  See the patterns. Understand the risk. Reveal the unseen.
                </div>
              </div>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              aria-label="Open Command Search"
              className="nx-panel-alt nx-muted hover:nx-heading flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs transition"
            >
              <Search className="h-3.5 w-3.5 text-cyan-400" />
              <span className="hidden sm:inline">Search Envs & Discoveries</span>
              <kbd className="mono-num rounded border border-slate-600/40 px-1.5 py-0.5 text-[10px]">Ctrl+K</kbd>
            </button>

            <button
              type="button"
              onClick={() => onSelectEnv("discoveries")}
              className="nx-panel-alt flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-violet-400 hover:border-violet-500/40"
              title="Bookmarked Discoveries"
            >
              <Bookmark className="h-3.5 w-3.5" />
              <span className="mono-num">{bookmarkCount}</span>
            </button>

            <button
              type="button"
              onClick={onCycleMotion}
              className="nx-panel-alt nx-muted hover:nx-heading rounded-lg px-2.5 py-1.5 text-[11px] font-medium"
              title="Cycle 3D & Motion Accessibility Mode"
            >
              {motionMode === "full" ? "3D: Full" : motionMode === "reduced" ? "Motion: Reduced" : "2D: WebGL Safe"}
            </button>

            <button
              type="button"
              onClick={onToggleTheme}
              aria-label="Toggle Light/Dark Research Theme"
              className="nx-panel-alt nx-muted hover:nx-heading flex h-8 w-8 items-center justify-center rounded-lg"
            >
              {theme === "dark" ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-violet-500" />}
            </button>

            {v2Health && (
              <div className="hidden items-center gap-2 xl:flex">
                <ProvenancePill
                  status={v2Health.provenance.data_status}
                  compact
                />
                <span className="mono-num nx-muted text-[10px]">
                  {v2LatencyMs !== null ? `${v2LatencyMs.toFixed(0)}ms` : ""} · {v2Health.artifact_integrity} · FULL_ENSEMBLE:{v2Health.full_ensemble_status}
                </span>
              </div>
            )}

            <div className="hidden items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-400 xl:flex">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span>
                {health?.duckdb_unified ? "Unified DuckDB" : health?.duckdb_ready ? "DuckDB+Parquet" : "SQLite"} · Raw Blocked
              </span>
            </div>
          </div>
        </div>

        <nav
          aria-label="NEXUS Environments"
          className="mx-auto mt-3 flex max-w-[1440px] gap-1.5 overflow-x-auto pb-0.5"
        >
          {ENV_NAV.map((env) => {
            const Icon = env.icon;
            const active = env.id === activeEnv;
            return (
              <button
                key={env.id}
                type="button"
                onClick={() => onSelectEnv(env.id)}
                className={`flex shrink-0 items-center gap-2 rounded-xl border px-3 py-2 text-left transition-all ${
                  active
                    ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-300 shadow-sm shadow-cyan-500/15"
                    : "border-transparent hover:border-slate-700/60 hover:bg-slate-800/30 nx-muted"
                }`}
              >
                <Icon className={`h-3.5 w-3.5 shrink-0 ${active ? "text-cyan-400" : "opacity-70"}`} />
                <div>
                  <div className="flex items-center gap-1.5 text-xs font-semibold leading-none">
                    <span className="mono-num text-[10px] opacity-65">{env.code}</span>
                    <span className={active ? "nx-heading" : ""}>{env.label}</span>
                  </div>
                </div>
              </button>
            );
          })}
        </nav>
      </header>

      {paletteOpen && (
        <div
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 px-4 pt-24 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label="NEXUS Command Palette"
        >
          <div className="nx-panel w-full max-w-xl rounded-2xl p-4 shadow-2xl">
            <div className="flex items-center gap-2 border-b border-slate-700/50 pb-3">
              <Search className="h-4 w-4 text-cyan-400" />
              <input
                type="text"
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Jump to environment or discovery (e.g., DISC-10, Validated, Sandbox)..."
                className="nx-heading w-full bg-transparent text-sm outline-none placeholder:text-slate-500"
              />
              <button
                type="button"
                onClick={() => setPaletteOpen(false)}
                aria-label="Close Command Palette"
                className="nx-muted hover:nx-heading rounded p-1"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-3 max-h-80 space-y-1.5 overflow-y-auto">
              <div className="nx-muted px-2 text-[10px] font-semibold uppercase tracking-wider">Environments</div>
              {ENV_NAV.filter((e) => e.label.toLowerCase().includes(qLower) || e.sub.toLowerCase().includes(qLower)).map(
                (env) => (
                  <button
                    key={env.id}
                    type="button"
                    onClick={() => {
                      onSelectEnv(env.id);
                      setPaletteOpen(false);
                    }}
                    className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-xs hover:bg-cyan-500/10"
                  >
                    <span className="nx-heading font-medium">
                      <span className="mono-num mr-2 text-cyan-400">{env.code}</span>
                      {env.label}
                    </span>
                    <span className="nx-muted text-[11px]">{env.sub}</span>
                  </button>
                ),
              )}

              <div className="nx-muted mt-3 px-2 pt-2 text-[10px] font-semibold uppercase tracking-wider">
                Discovery Investigations
              </div>
              {matchedDiscoveries.slice(0, 8).map((d) => (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => {
                    onJumpDiscovery(d.id);
                    setPaletteOpen(false);
                  }}
                  className="flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-xs hover:bg-violet-500/10"
                >
                  <span className="nx-heading truncate">
                    <span className="mono-num mr-2 font-semibold text-violet-400">{d.id}</span>
                    {d.title}
                  </span>
                  <span className="shrink-0 text-[10px] text-cyan-400">{d.epistemic_status}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
