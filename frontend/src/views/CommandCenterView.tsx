import { lazy, useMemo, useState } from "react";
import { Filter, Layers } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ModelDiversity2DFallback } from "../components/FallbackVisuals";
import { EpistemicBadge, PanelCard, StatTile } from "../components/PanelCard";
import { WebGLGuard } from "../components/WebGLGuard";
import type {
  DiscoveriesResponse,
  ForensicsXaiResponse,
  ModelRegistryEntry,
  MotionMode,
  NexusEnvironment,
  OverviewResponse,
  SpatialResponse,
} from "../types";

const LazyModelDiversity3D = lazy(() => import("../components/three/ModelDiversity3DCanvas"));

interface CommandCenterViewProps {
  overview: OverviewResponse;
  discoveries: DiscoveriesResponse;
  spatial: SpatialResponse;
  forensics: ForensicsXaiResponse;
  motionMode: MotionMode;
  onJumpDiscovery: (id: string) => void;
  onSelectEnv: (env: NexusEnvironment) => void;
}

const FAMILY_COLORS: Record<string, string> = {
  LightGBM: "#06b6d4",
  "XGBoost CUDA": "#60a5fa",
  "CatBoost GPU": "#f59e0b",
  "Spline-GAM LR": "#10b981",
  "TabM (Kaggle T4)": "#ec4899",
  "PyTorch Neural Net": "#8b5cf6",
};

export function CommandCenterView({
  overview,
  discoveries,
  spatial,
  forensics,
  motionMode,
  onJumpDiscovery,
  onSelectEnv,
}: CommandCenterViewProps) {
  const [familyFilter, setFamilyFilter] = useState<string>("ALL");
  const [selectedModel, setSelectedModel] = useState<ModelRegistryEntry | null>(
    spatial.models_3d[0] ?? null,
  );

  const { slot1, best_single, surrogate } = overview.kpis;
  const s1Cal = forensics.track11_calibration_science.model_calibration_profiles.find(
    (m) => m.model === "Slot1_Ensemble",
  );
  const families = useMemo(
    () => ["ALL", ...Array.from(new Set(overview.models.map((m) => m.family)))],
    [overview.models],
  );
  const filteredModels = useMemo(() => {
    const base = familyFilter === "ALL" ? overview.models : overview.models.filter((m) => m.family === familyFilter);
    return base.slice(0, 14);
  }, [overview.models, familyFilter]);

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-700/40 pb-4">
        <div>
          <span className="mono-num text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
            ENV 01 · EXECUTIVE COMMAND CENTER
          </span>
          <h2 className="font-display nx-heading mt-1 text-2xl font-bold tracking-tight">
            System Telemetry, Six-Family Diversity & Research Pulse
          </h2>
        </div>
        <div className="nx-panel-alt flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs">
          <Layers className="h-4 w-4 text-cyan-400" />
          <span className="mono-num nx-heading">
            {overview.models.length} Models · {overview.ensembles.length} Blends · {discoveries.fdr_meta.n_hypotheses_tested} FDR Tests
          </span>
        </div>
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Slot 1 Ensemble ROC-AUC"
          value={slot1.roc_auc.toFixed(6)}
          detail={`Public LB 0.94960 · +${((slot1.roc_auc - best_single.roc_auc) * 10000).toFixed(2)} bps vs ${best_single.model}`}
          tone="cyan"
        />
        <StatTile
          label="Precision-Recall Area"
          value={slot1.pr_auc.toFixed(6)}
          detail={`${slot1.pr_auc_lift_vs_random.toFixed(2)}x lift over ${(slot1.base_rate * 100).toFixed(4)}% prior`}
          tone="emerald"
        />
        <StatTile
          label="Calibrated Brier / LogLoss"
          value={slot1.brier_score.toFixed(6)}
          detail={`LogLoss ${slot1.logloss.toFixed(6)} · Slope ${s1Cal ? s1Cal.cal_slope.toFixed(4) : "—"}`}
          tone="violet"
        />
        <StatTile
          label="Surrogate Simulator Fidelity"
          value={surrogate.validation.surrogate_oof_auc.toFixed(6)}
          detail={`Spearman r = ${surrogate.validation.spearman_vs_slot1.toFixed(4)} vs Slot 1 [Sim Only]`}
          tone="amber"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <PanelCard
          title="Interactive 3D Six-Family Disagreement Space (MDS)"
          subtitle="Classical MDS embedding of all 45 models from real pairwise (1 - Spearman r) divergence · Click any model"
          badge="Spatial Diversity"
          badgeTone="violet"
          className="xl:col-span-6"
        >
          <WebGLGuard
            motionMode={motionMode}
            fallback={<ModelDiversity2DFallback models={spatial.models_3d} />}
          >
            <LazyModelDiversity3D
              models={spatial.models_3d}
              onSelectModel={setSelectedModel}
              motionMode={motionMode}
              height={350}
            />
          </WebGLGuard>

          {selectedModel && (
            <div className="nx-panel-alt mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 text-xs">
              <div>
                <span className="nx-heading font-bold">{selectedModel.model}</span>
                <span className="nx-muted ml-2">({selectedModel.family})</span>
              </div>
              <div className="mono-num flex gap-4">
                <span className="text-cyan-400">OOF {selectedModel.oof_auc.toFixed(6)}</span>
                <span className="text-emerald-400">
                  Slot 1 Wt {((selectedModel.slot1_weight ?? 0)).toFixed(4)}
                </span>
              </div>
            </div>
          )}
        </PanelCard>

        <PanelCard
          title="Level-1 Model Registry Leaderboard"
          subtitle="Filter by algorithmic family across 5 locked StratifiedKFold validation splits"
          badge={`${overview.models.length} Evaluated Models`}
          className="xl:col-span-6"
        >
          <div className="mb-3 flex flex-wrap items-center gap-1.5">
            <Filter className="mr-1 h-3.5 w-3.5 text-slate-400" />
            {families.map((fam) => (
              <button
                key={fam}
                type="button"
                onClick={() => setFamilyFilter(fam)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                  familyFilter === fam
                    ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40"
                    : "nx-panel-alt nx-muted hover:nx-heading"
                }`}
              >
                {fam}
              </button>
            ))}
          </div>

          <div className="h-[345px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={filteredModels} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                <CartesianGrid stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0.935, 0.9505]}
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  tickFormatter={(v: number) => v.toFixed(3)}
                />
                <YAxis type="category" dataKey="model" width={145} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0b1120",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    fontSize: "12px",
                    color: "#e2e8f0",
                  }}
                  formatter={(v: number) => [v.toFixed(6), "OOF ROC-AUC"]}
                />
                <Bar dataKey="oof_auc" radius={[0, 4, 4, 0]}>
                  {filteredModels.map((entry) => (
                    <Cell key={entry.model} fill={FAMILY_COLORS[entry.family] ?? "#64748b"} fillOpacity={0.9} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>
      </div>

      <PanelCard
        title="Discovery Engine Highlights (Click Any Finding to Open Full Investigation)"
        subtitle="Strict four-tier epistemic classification: Validated, Exploratory, Rejected, and Inconclusive"
        action={
          <button
            type="button"
            onClick={() => onSelectEnv("discoveries")}
            className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-1 text-xs font-semibold text-cyan-400 hover:bg-cyan-500/20"
          >
            Open Full Engine ({discoveries.discoveries.length})
          </button>
        }
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
          {discoveries.discoveries.slice(0, 8).map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => onJumpDiscovery(d.id)}
              className="nx-panel-alt group flex flex-col justify-between rounded-xl p-3.5 text-left transition hover:border-cyan-400/50"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="mono-num text-[11px] font-bold text-cyan-400">{d.id}</span>
                  <EpistemicBadge status={d.epistemic_status} />
                </div>
                <h4 className="nx-heading mt-2 line-clamp-2 text-xs font-semibold">{d.title}</h4>
              </div>
              <div className="nx-muted mt-3 text-[11px] group-hover:text-cyan-400">
                {d.effect_size}
              </div>
            </button>
          ))}
        </div>
      </PanelCard>
    </div>
  );
}
