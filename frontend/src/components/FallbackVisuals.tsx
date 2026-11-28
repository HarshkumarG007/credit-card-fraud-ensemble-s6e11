import type { ArchetypeManifoldPoint3D, FeatureEdge3D, FeatureNode3D, ModelRegistryEntry } from "../types";

export function Core2DFallback({ models }: { models: ModelRegistryEntry[] }) {
  const fams = ["LightGBM", "XGBoost CUDA", "CatBoost GPU", "Spline-GAM LR", "TabM (Kaggle T4)", "PyTorch Neural Net"];
  return (
    <div className="nx-panel-alt flex h-[420px] flex-col items-center justify-center rounded-2xl p-6 text-center">
      <svg viewBox="0 0 360 220" className="h-56 w-full max-w-md" role="img" aria-label="6-Family Ensemble Constellation">
        <circle cx="180" cy="110" r="36" fill="rgba(0,229,255,0.12)" stroke="#00e5ff" strokeWidth="1.8" />
        <circle cx="180" cy="110" r="68" fill="none" stroke="rgba(139,92,246,0.35)" strokeDasharray="4 4" />
        <text x="180" y="114" textAnchor="middle" fill="#00e5ff" fontSize="11" fontWeight="700">
          SLOT 1 CORE
        </text>
        {fams.map((fam, idx) => {
          const angle = (idx / fams.length) * Math.PI * 2 - Math.PI / 2;
          const x = 180 + Math.cos(angle) * 92;
          const y = 110 + Math.sin(angle) * 76;
          const m = models.find((x0) => x0.family === fam);
          return (
            <g key={fam}>
              <line x1="180" y1="110" x2={x} y2={y} stroke="rgba(148,163,184,0.4)" strokeWidth="1.2" />
              <circle cx={x} cy={y} r="10" fill="#8b5cf6" fillOpacity="0.85" />
              <text x={x} y={y + 20} textAnchor="middle" fill="currentColor" fontSize="8.5" fontWeight="600">
                {fam.split(" ")[0]} ({m ? m.oof_auc.toFixed(4) : "0.948"})
              </text>
            </g>
          );
        })}
      </svg>
      <p className="nx-muted mt-2 text-xs">
        2D Precision Constellation Active (WebGL disabled or Reduced-Motion Safe Mode)
      </p>
    </div>
  );
}

export function Copula2DFallback({
  nodes,
  edges,
  selectedFeature,
  onSelectFeature,
}: {
  nodes: FeatureNode3D[];
  edges: FeatureEdge3D[];
  selectedFeature: string | null;
  onSelectFeature: (name: string) => void;
}) {
  return (
    <div className="nx-panel-alt h-[380px] overflow-y-auto rounded-2xl p-4">
      <div className="mb-2 text-xs font-semibold text-cyan-400">
        2D Safe Feature-Copula Matrix ({nodes.length} Nodes · {edges.length} Strong Edges)
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {nodes.map((n) => (
          <button
            key={n.feature}
            type="button"
            onClick={() => onSelectFeature(n.feature)}
            className={`rounded-lg border p-2 text-left text-xs transition ${
              selectedFeature === n.feature
                ? "border-cyan-400 bg-cyan-500/15"
                : "border-slate-700/50 hover:border-slate-500"
            }`}
          >
            <div className="nx-heading truncate font-semibold">{n.feature}</div>
            <div className="mono-num nx-muted text-[10px]">
              MI {n.mi_bits.toFixed(4)} · SHAP {n.mean_abs_shap.toFixed(2)}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}

export function Archetype2DFallback({ points }: { points: ArchetypeManifoldPoint3D[] }) {
  const highBins = points.filter((p) => p.fraud_share >= 0.5).length;
  return (
    <div className="nx-panel-alt flex h-[380px] flex-col items-center justify-center rounded-2xl p-6 text-center">
      <div className="font-display text-lg font-bold text-cyan-400">2D Safe Spatial Summary</div>
      <p className="nx-muted mt-2 max-w-md text-xs">
        {points.length} privacy-safe 24×24 manifold bins loaded ({highBins} high-fraud hotspot cells &gt;= 50% share). Switch Motion Mode to Full 3D to orbit the terrain or inspect K-Means / IsoForest quantitative charts below.
      </p>
    </div>
  );
}

export function ModelDiversity2DFallback({ models }: { models: ModelRegistryEntry[] }) {
  return (
    <div className="nx-panel-alt h-[350px] overflow-y-auto rounded-2xl p-4">
      <div className="mb-2 text-xs font-semibold text-violet-400">
        2D MDS Coordinate Projection Table (Top 12 of {models.length} Models)
      </div>
      <div className="space-y-1.5 text-xs">
        {models.slice(0, 12).map((m) => (
          <div key={m.model} className="flex items-center justify-between rounded border border-slate-700/40 px-2.5 py-1.5">
            <span className="nx-heading font-medium">{m.model}</span>
            <span className="mono-num text-cyan-400">AUC {m.oof_auc.toFixed(6)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
