import { lazy, useEffect, useRef } from "react";
import {
  ArrowRight,
  BrainCircuit,
  Compass,
  FlaskConical,
  Moon,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
} from "lucide-react";
import gsap from "gsap";
import { Core2DFallback } from "../components/FallbackVisuals";
import { ProvenancePill } from "../components/ProvenancePill";
import { WebGLGuard } from "../components/WebGLGuard";
import type { V2HealthResponse } from "../types/v2";
import type {
  ArchetypesResponse,
  HealthResponse,
  MotionMode,
  NexusEnvironment,
  OverviewResponse,
  SpatialResponse,
  ThemeMode,
} from "../types";

const LazyIntelligenceCore = lazy(() => import("../components/three/IntelligenceCoreCanvas"));

interface CinematicEntryViewProps {
  overview: OverviewResponse;
  spatial: SpatialResponse;
  archetypes: ArchetypesResponse;
  health: HealthResponse | null;
  v2Health?: V2HealthResponse | null;
  v2LatencyMs?: number | null;
  v2HealthError?: string | null;
  onRetryV2Health?: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  motionMode: MotionMode;
  onCycleMotion: () => void;
  onEnterEnv: (env: NexusEnvironment) => void;
}

export function CinematicEntryView({
  overview,
  spatial,
  archetypes,
  health,
  v2Health = null,
  v2LatencyMs = null,
  v2HealthError = null,
  onRetryV2Health,
  theme,
  onToggleTheme,
  motionMode,
  onCycleMotion,
  onEnterEnv,
}: CinematicEntryViewProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const { slot1 } = overview.kpis;
  const epistemic = overview.discovery_counts.epistemic;

  useEffect(() => {
    if (motionMode !== "full" || !rootRef.current) return;
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const ctx = gsap.context(() => {
      gsap.from(".nx-hero-stagger", {
        y: 18,
        opacity: 0,
        duration: 0.6,
        stagger: 0.09,
        ease: "power3.out",
      });
      gsap.from(".nx-pillar-card", {
        y: 12,
        duration: 0.4,
        stagger: 0.06,
        ease: "power2.out",
      });
    }, rootRef);
    return () => ctx.revert();
  }, [motionMode]);

  return (
    <div ref={rootRef} className="mx-auto max-w-[1440px] px-4 py-5 sm:px-8">
      {/* Uncluttered Minimal Landing Header (Distinct from Analytical Command Dock) */}
      <header className="mb-8 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-500/40 bg-cyan-500/15 text-cyan-400">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="font-display nx-heading text-sm font-bold tracking-[0.16em]">
              NEXUS <span className="text-cyan-400">//</span> FRAUD INTELLIGENCE
            </div>
            <div className="nx-muted text-[11px]">See the patterns. Understand the risk. Reveal the unseen.</div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="hidden items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] font-medium text-emerald-400 sm:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            <span className="mono-num">
              {health?.duckdb_ready ? "DuckDB+Parquet Active" : "SQLite Active"} · Raw Data Isolated
            </span>
          </div>
          <ProvenancePill
            status={v2Health?.provenance?.data_status ?? (v2HealthError ? "UNAVAILABLE" : "DERIVED")}
            compact
          />
          {v2LatencyMs !== null && (
            <span className="mono-num nx-muted hidden text-[11px] sm:inline">
              {v2LatencyMs.toFixed(0)} ms
            </span>
          )}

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
        </div>
      </header>

      {/* Atmospheric Cinema Portal (65% Clarity / 25% 3D Core / 10% Restrained Motion) */}
      <section className="nx-panel relative overflow-hidden rounded-3xl p-6 sm:p-10 lg:p-12">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -top-28 right-8 h-96 w-96 rounded-full bg-cyan-500/10 blur-3xl"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -bottom-28 left-8 h-80 w-80 rounded-full bg-violet-500/10 blur-3xl"
        />

        <div className="relative grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-6">
            <div className="nx-hero-stagger inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3.5 py-1 text-[11px] font-semibold tracking-[0.18em] text-cyan-400">
              FRAUD INTELLIGENCE ENVIRONMENT / 01
            </div>

            <h1 className="nx-hero-stagger font-display nx-heading text-4xl font-bold leading-[1.08] tracking-tight sm:text-5xl lg:text-6xl">
              Beyond the visible signal.
            </h1>

            <p className="nx-hero-stagger nx-muted max-w-xl text-sm leading-relaxed sm:text-base">
              Explore <span className="mono-num nx-heading font-semibold">{slot1.n_samples.toLocaleString()}</span>{" "}
              transactions across <span className="mono-num nx-heading font-semibold">12</span> deep statistical
              investigations, reverse-engineer synthetic codebooks &amp; copula shifts, and interrogate a{" "}
              <span className="mono-num font-semibold text-cyan-400">{slot1.roc_auc.toFixed(6)}</span> six-family
              ensemble (<span className="mono-num font-semibold text-emerald-400">0.94960</span> Public LB).
            </p>

            {/* Primary Liquid-Glass Action Dock */}
            <div className="nx-hero-stagger flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={() => onEnterEnv("command")}
                className="inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-6 py-3.5 text-xs font-bold tracking-wider text-slate-950 shadow-lg shadow-cyan-500/25 transition hover:bg-cyan-300"
              >
                ENTER INTELLIGENCE CENTER
                <ArrowRight className="h-4 w-4" />
              </button>

              <button
                type="button"
                onClick={() => onEnterEnv("discoveries")}
                className="nx-liquid-glass nx-heading inline-flex items-center gap-2 rounded-xl px-4 py-3.5 text-xs font-semibold transition hover:scale-[1.01]"
              >
                <FlaskConical className="h-3.5 w-3.5 text-violet-400" />
                RESEARCH ENGINE
              </button>

              <button
                type="button"
                onClick={() => onEnterEnv("ensemble")}
                className="nx-panel-alt nx-heading inline-flex items-center gap-2 rounded-xl px-4 py-3.5 text-xs font-semibold transition hover:border-emerald-500/50"
              >
                <BrainCircuit className="h-3.5 w-3.5 text-emerald-400" />
                ML SYSTEMS
              </button>

              <button
                type="button"
                onClick={() => onEnterEnv("sandbox")}
                className="nx-panel-alt nx-heading inline-flex items-center gap-2 rounded-xl px-4 py-3.5 text-xs font-semibold transition hover:border-amber-500/50"
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-amber-400" />
                LIVE SIMULATION
              </button>
            </div>

            <div className="nx-hero-stagger grid grid-cols-3 gap-3 border-t border-slate-700/40 pt-5">
              <div>
                <div className="nx-muted text-[10px] font-semibold uppercase tracking-wider">Slot 1 OOF / LB</div>
                <div className="mono-num mt-0.5 text-lg font-bold text-cyan-400">{slot1.roc_auc.toFixed(6)}</div>
                <div className="mono-num nx-muted text-[10px]">PR-AUC {slot1.pr_auc.toFixed(4)}</div>
              </div>
              <div>
                <div className="nx-muted text-[10px] font-semibold uppercase tracking-wider">Epistemic Ledger</div>
                <div className="mono-num mt-0.5 text-lg font-bold text-violet-400">
                  {overview.discovery_counts.total} Findings
                </div>
                <div className="mono-num nx-muted text-[10px]">
                  {epistemic ? `${epistemic.Validated}V · ${epistemic.Exploratory}E · ${epistemic.Rejected}R · ${epistemic.Inconclusive}I` : "BH-FDR"}
                </div>
              </div>
              <div>
                <div className="nx-muted text-[10px] font-semibold uppercase tracking-wider">Surrogate / OLAP</div>
                <div className="mono-num mt-0.5 text-lg font-bold text-emerald-400">
                  {overview.kpis.surrogate.validation.surrogate_oof_auc.toFixed(6)}
                </div>
                <div className="nx-muted text-[10px]">DuckDB + TreeSHAP</div>
              </div>
            </div>

            <div className="nx-hero-stagger nx-panel-alt mt-2 space-y-2 rounded-2xl p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="mono-num text-[10px] font-semibold uppercase tracking-wider text-cyan-400">
                  API v2 Runtime Telemetry &amp; Provenance
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  <ProvenancePill
                    status={v2Health?.provenance?.data_status ?? (v2HealthError ? "UNAVAILABLE" : "DERIVED")}
                    compact
                  />
                  {v2LatencyMs !== null && (
                    <span className="mono-num nx-muted text-[11px]">{v2LatencyMs.toFixed(0)} ms</span>
                  )}
                  <button
                    type="button"
                    onClick={() => onEnterEnv("trust")}
                    className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-semibold text-cyan-300 hover:bg-cyan-500/20"
                  >
                    08 · Governance, Quality &amp; Audit
                  </button>
                </div>
              </div>

              {v2HealthError ? (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-300">
                  <span>API v2 telemetry UNAVAILABLE: {v2HealthError}</span>
                  {onRetryV2Health && (
                    <button
                      type="button"
                      onClick={onRetryV2Health}
                      className="rounded border border-rose-400/50 bg-rose-500/20 px-2 py-0.5 text-[10px] font-semibold text-rose-100"
                    >
                      Retry Telemetry
                    </button>
                  )}
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-2 text-[11px] sm:grid-cols-2">
                  <div className="mono-num nx-muted">
                    Dataset <span className="nx-heading">{v2Health?.dataset_version ?? "s6e11-v1"}</span> · Integrity{" "}
                    <span className={v2Health?.artifact_integrity === "VERIFIED" ? "text-emerald-400" : "text-amber-400"}>
                      {v2Health?.artifact_integrity ?? "PENDING"}
                    </span>
                  </div>
                  <div className="mono-num nx-muted">
                    SHA-256{" "}
                    <span className="nx-heading">
                      {v2Health?.provenance?.artifact_hash ? v2Health.provenance.artifact_hash.slice(0, 12) : "—"}
                    </span>
                    {v2Health?.provenance?.generated_at ? ` · ${v2Health.provenance.generated_at}` : ""}
                  </div>
                  <div className="mono-num nx-muted sm:col-span-2">
                    Modes: <span className="text-violet-400">SURROGATE_LGBM_GAM [SIMULATED]</span> ·{" "}
                    <span className="text-rose-400">
                      FULL_ENSEMBLE [{v2Health?.full_ensemble_status ?? "UNAVAILABLE"} — checkpoints absent]
                    </span>
                  </div>
                </div>
              )}

              <p className="nx-muted text-[11px] leading-relaxed">
                Scientific Boundary: <span className="mono-num text-cyan-400">0.949422</span> ({slot1.n_samples.toLocaleString()} rows) is frozen historical 5-fold OOF research; runtime scoring uses the isolated LGBM+Spline surrogate only.
              </p>
            </div>
          </div>

          <div className="lg:col-span-6">
            <WebGLGuard
              motionMode={motionMode}
              fallback={<Core2DFallback models={spatial.models_3d} />}
            >
              <LazyIntelligenceCore
                features={spatial.feature_nodes_3d}
                models={spatial.models_3d}
                motionMode={motionMode}
                height={460}
              />
            </WebGLGuard>
          </div>
        </div>
      </section>

      {/* Scroll-Triggered Analytical Triad */}
      <section className="nx-pillar-grid mt-6 grid grid-cols-1 gap-4 md:grid-cols-3">
        <button
          type="button"
          onClick={() => onEnterEnv("discoveries")}
          className="nx-pillar-card nx-panel group rounded-2xl p-5 text-left transition hover:border-violet-400/50"
        >
          <div className="flex items-center justify-between">
            <span className="mono-num text-[11px] font-semibold text-violet-400">02 · DISCOVERY ENGINE</span>
            <FlaskConical className="h-4 w-4 text-violet-400" />
          </div>
          <h3 className="font-display nx-heading mt-2 text-base font-bold">Epistemic Evidence Investigations</h3>
          <p className="nx-muted mt-1.5 text-xs leading-relaxed">
            Drill into discrete codebooks, rejected ID/intraday nulls, and exploratory signals with bookmarking, comparison &amp; Markdown/JSON export.
          </p>
        </button>

        <button
          type="button"
          onClick={() => onEnterEnv("dataset")}
          className="nx-pillar-card nx-panel group rounded-2xl p-5 text-left transition hover:border-cyan-400/50"
        >
          <div className="flex items-center justify-between">
            <span className="mono-num text-[11px] font-semibold text-cyan-400">03 · SYNTHETIC FORENSICS</span>
            <Compass className="h-4 w-4 text-cyan-400" />
          </div>
          <h3 className="font-display nx-heading mt-2 text-base font-bold">3D Feature-Copula &amp; DuckDB OLAP</h3>
          <p className="nx-muted mt-1.5 text-xs leading-relaxed">
            Slice 435 aggregated risk cubes via DuckDB over Parquet and inspect Wasserstein &amp; copula drift from 20k original data to 700k synth.
          </p>
        </button>

        <button
          type="button"
          onClick={() => onEnterEnv("archetypes")}
          className="nx-pillar-card nx-panel group rounded-2xl p-5 text-left transition hover:border-emerald-400/50"
        >
          <div className="flex items-center justify-between">
            <span className="mono-num text-[11px] font-semibold text-emerald-400">04 · MANIFOLD &amp; XAI</span>
            <BrainCircuit className="h-4 w-4 text-emerald-400" />
          </div>
          <h3 className="font-display nx-heading mt-2 text-base font-bold">Stealth Fraud Terrain &amp; Haldane GLMs</h3>
          <p className="nx-muted mt-1.5 text-xs leading-relaxed">
            Orbit the 3D archetype terrain showing why IsolationForest misses stealth fraud ({archetypes.track5_fraud_archetypes.isolation_forest_auc.toFixed(4)}) and explore exact geo/category saturation.
          </p>
        </button>
      </section>
    </div>
  );
}
