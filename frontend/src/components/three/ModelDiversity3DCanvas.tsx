import { useRef, useState, type ComponentRef } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import type { ModelRegistryEntry, MotionMode } from "../../types";
import {
  CameraPresetToolbar,
  ThreeCameraRig,
  useCameraPresetKeyHandler,
  type CameraCommandState,
  type CameraPresetSpec,
} from "./CameraPresetControls";

interface ModelDiversity3DCanvasProps {
  models: ModelRegistryEntry[];
  onSelectModel?: (model: ModelRegistryEntry) => void;
  motionMode?: MotionMode;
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

const MDS_PRESETS: CameraPresetSpec[] = [
  { id: "orbit", label: "3D MDS Orbit", hotkey: "1", description: "Default oblique disagreement view", position: [6.4, 4.4, 7.2], target: [0, 0, 0] },
  { id: "top", label: "Top Manifold", hotkey: "2", description: "Orthogonal XY plane from above", position: [0.01, 10.5, 0.01], target: [0, 0, 0] },
  { id: "neural", label: "Neural Cluster", hotkey: "3", description: "Focus Neural & TabM diversity wing", position: [-4.6, 2.8, 5.4], target: [-0.8, 0.2, 0] },
  { id: "side", label: "Side Horizon", hotkey: "4", description: "Horizontal plane view", position: [9.2, 1.1, 0.4], target: [0, 0, 0] },
];

export default function ModelDiversity3DCanvas({
  models,
  onSelectModel,
  motionMode = "full",
  height = 350,
}: ModelDiversity3DCanvasProps) {
  const [hovered, setHovered] = useState<string | null>(null);
  const [activePresetId, setActivePresetId] = useState<string>("orbit");
  const [announcement, setAnnouncement] = useState<string>("Default 3D MDS Orbit view active.");
  const [camCmd, setCamCmd] = useState<CameraCommandState | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const cmdVersion = useRef(0);

  const triggerPreset = (preset: CameraPresetSpec) => {
    cmdVersion.current += 1;
    setActivePresetId(preset.id);
    setAnnouncement(`Camera preset switched to ${preset.label}: ${preset.description}.`);
    setCamCmd({ version: cmdVersion.current, position: preset.position, target: preset.target });
  };

  const triggerZoom = (factor: number) => {
    cmdVersion.current += 1;
    setAnnouncement(factor < 1 ? "Zoomed in 3D MDS view." : "Zoomed out 3D MDS view.");
    setCamCmd({ version: cmdVersion.current, position: [6.4, 4.4, 7.2], target: [0, 0, 0], zoomFactor: factor });
  };

  const triggerOrbit = (azimuthDelta: number, polarDelta: number) => {
    cmdVersion.current += 1;
    setCamCmd({
      version: cmdVersion.current,
      position: [6.4, 4.4, 7.2],
      target: [0, 0, 0],
      azimuthDelta,
      polarDelta,
    });
  };

  const handleKeyDown = useCameraPresetKeyHandler({
    presets: MDS_PRESETS,
    activePresetId,
    onSelectPreset: triggerPreset,
    onZoom: triggerZoom,
    onOrbit: triggerOrbit,
  });

  return (
    <div
      style={{ height }}
      tabIndex={0}
      role="region"
      aria-label="Interactive 3D Six-Family MDS Disagreement Space. Use keys 1 to 4 for camera presets, Arrow keys to orbit, plus and minus to zoom, R to reset."
      onKeyDown={handleKeyDown}
      className="relative w-full overflow-hidden rounded-2xl bg-[#040710]/70 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
    >
      <Canvas camera={{ position: [6.4, 4.4, 7.2], fov: 46 }} dpr={[1, 1.5]}>
        <ThreeCameraRig controlsRef={controlsRef} command={camCmd} motionMode={motionMode} />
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

        <OrbitControls ref={controlsRef} enablePan={false} minDistance={4.2} maxDistance={14} />
      </Canvas>

      <div className="absolute left-2.5 right-2.5 top-2.5 z-10">
        <CameraPresetToolbar
          sceneName="Model Diversity 3D MDS"
          presets={MDS_PRESETS}
          activePresetId={activePresetId}
          announcement={announcement}
          onSelectPreset={triggerPreset}
          onZoom={triggerZoom}
        />
      </div>

      <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg bg-slate-950/80 px-2.5 py-1 text-[10px] text-slate-300 ring-1 ring-white/10">
        Classical MDS (1 - Spearman r) · Keys [1–4] Presets · Arrows Orbit · [+/-] Zoom · [R] Reset
      </div>
    </div>
  );
}
