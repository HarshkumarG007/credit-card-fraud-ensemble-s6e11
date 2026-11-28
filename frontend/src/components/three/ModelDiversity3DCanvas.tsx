import { useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import type { ModelRegistryEntry } from "../../types";

interface ModelDiversity3DCanvasProps {
  models: ModelRegistryEntry[];
  onSelectModel?: (model: ModelRegistryEntry) => void;
  height?: number;
}

const FAMILY_COLORS: Record<string, string> = {
  LightGBM: "#00e5ff",
  "XGBoost CUDA": "#60a5fa",
  "CatBoost GPU": "#f59e0b",
  "Spline-GAM LR": "#10b981",
  "TabM (Kaggle T4)": "#ec4899",
  "PyTorch Neural Net": "#8b5cf6",
};

export default function ModelDiversity3DCanvas({
  models,
  onSelectModel,
  height = 350,
}: ModelDiversity3DCanvasProps) {
  const [hovered, setHovered] = useState<string | null>(null);

  return (
    <div style={{ height }} className="relative w-full overflow-hidden rounded-2xl bg-[#040710]/70">
      <Canvas camera={{ position: [6.4, 4.4, 7.2], fov: 46 }} dpr={[1, 1.5]}>
        <ambientLight intensity={0.6} />
        <pointLight position={[8, 8, 8]} intensity={1.1} color="#00e5ff" />
        <pointLight position={[-8, -5, -5]} intensity={0.8} color="#8b5cf6" />
        <gridHelper args={[12, 12, "#1e293b", "#0f172a"]} position={[0, -2.8, 0]} />

        {models.map((m) => {
          const x = m.coord_x ?? 0;
          const y = m.coord_y ?? 0;
          const z = m.coord_z ?? 0;
          const color = FAMILY_COLORS[m.family] ?? "#94a3b8";
          const active = hovered === m.model || Boolean(m.in_slot1);
          const radius = m.in_slot1 ? 0.14 + Math.min(0.18, Math.abs(m.slot1_weight ?? 0) * 0.28) : 0.11;

          return (
            <group key={m.model} position={[x, y, z]}>
              <mesh
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectModel?.(m);
                }}
                onPointerOver={() => setHovered(m.model)}
                onPointerOut={() => setHovered(null)}
              >
                <sphereGeometry args={[hovered === m.model ? radius * 1.35 : radius, 16, 16]} />
                <meshStandardMaterial
                  color={color}
                  emissive={color}
                  emissiveIntensity={active ? 0.85 : 0.2}
                  transparent={!m.in_slot1}
                  opacity={m.in_slot1 ? 1.0 : 0.45}
                />
              </mesh>
              {hovered === m.model && (
                <Html distanceFactor={9} position={[0, radius + 0.18, 0]} center>
                  <div className="pointer-events-none select-none rounded bg-slate-950/95 px-2 py-1 text-[10px] text-white ring-1 ring-cyan-400/50 whitespace-nowrap">
                    <div className="font-bold">{m.model}</div>
                    <div className="mono-num text-cyan-300">
                      AUC {m.oof_auc.toFixed(6)} · Wt {(m.slot1_weight ?? 0).toFixed(3)}
                    </div>
                  </div>
                </Html>
              )}
            </group>
          );
        })}

        <OrbitControls enablePan={false} minDistance={4.2} maxDistance={14} />
      </Canvas>
      <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg bg-slate-950/80 px-2.5 py-1 text-[10px] text-slate-300 ring-1 ring-white/10">
        Classical MDS of 45-Model Pairwise (1 - Spearman r) Disagreement · Orthogonal Neural/GAM Families Stand Apart
      </div>
    </div>
  );
}
