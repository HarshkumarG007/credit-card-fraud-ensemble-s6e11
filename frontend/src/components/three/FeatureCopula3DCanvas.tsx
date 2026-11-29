import { useMemo, useRef, useState, type ComponentRef } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import type { FeatureEdge3D, FeatureNode3D, MotionMode } from "../../types";
import {
  CameraPresetToolbar,
  ThreeCameraRig,
  useCameraPresetKeyHandler,
  type CameraCommandState,
  type CameraPresetSpec,
} from "./CameraPresetControls";

interface FeatureCopula3DCanvasProps {
  nodes: FeatureNode3D[];
  edges: FeatureEdge3D[];
  selectedFeature: string | null;
  onSelectFeature: (name: string) => void;
  motionMode?: MotionMode;
  height?: number;
}

const DOMAIN_COLORS: Record<string, string> = {
  Monetary: "#f59e0b",
  Velocity: "#00e5ff",
  "Identity & Geo": "#f43f5e",
  "Security & Auth": "#8b5cf6",
  "Merchant & Context": "#10b981",
  "Customer Profile": "#60a5fa",
  Temporal: "#94a3b8",
};

export default function FeatureCopula3DCanvas({
  nodes,
  edges,
  selectedFeature,
  onSelectFeature,
  motionMode = "full",
  height = 380,
}: FeatureCopula3DCanvasProps) {
  const [hovered, setHovered] = useState<string | null>(null);
  const [activePresetId, setActivePresetId] = useState<string>("orbit");
  const [announcement, setAnnouncement] = useState<string>("Feature Copula 3D orbit view active.");
  const [camCmd, setCamCmd] = useState<CameraCommandState | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const cmdVersion = useRef(0);
  const nodeMap = useMemo(() => new Map(nodes.map((n) => [n.feature, n])), [nodes]);

  const activeTargetNode = selectedFeature ? nodeMap.get(selectedFeature) : nodes[0];
  const presets = useMemo<CameraPresetSpec[]>(() => {
    const tx = activeTargetNode?.coord_x ?? 0;
    const ty = activeTargetNode?.coord_y ?? 0;
    const tz = activeTargetNode?.coord_z ?? 0;
    return [
      { id: "orbit", label: "Copula Orbit", hotkey: "1", description: "Default 3D Mutual-Info shell orbit", position: [0, 3.2, 8.8], target: [0, 0, 0] },
      { id: "top", label: "Radial Core", hotkey: "2", description: "Top-down MI concentric shells", position: [0.01, 10.2, 0.01], target: [0, 0, 0] },
      { id: "side", label: "Edge Plane", hotkey: "3", description: "Side cross-section of copula ties", position: [9.4, 0.8, 0.2], target: [0, 0, 0] },
      {
        id: "focus",
        label: "Focus Selected",
        hotkey: "4",
        description: `Zoom near ${activeTargetNode?.feature ?? "selected node"}`,
        position: [tx * 0.65 + 2.8, ty * 0.65 + 1.8, tz * 0.65 + 3.4],
        target: [tx, ty, tz],
      },
    ];
  }, [activeTargetNode]);

  const triggerPreset = (preset: CameraPresetSpec) => {
    cmdVersion.current += 1;
    setActivePresetId(preset.id);
    setAnnouncement(`Copula camera set to ${preset.label}.`);
    setCamCmd({ version: cmdVersion.current, position: preset.position, target: preset.target });
  };

  const triggerZoom = (factor: number) => {
    cmdVersion.current += 1;
    setAnnouncement(factor < 1 ? "Zoomed in Feature Copula 3D view." : "Zoomed out Feature Copula 3D view.");
    setCamCmd({ version: cmdVersion.current, position: [0, 3.2, 8.8], target: [0, 0, 0], zoomFactor: factor });
  };

  const triggerOrbit = (azimuthDelta: number, polarDelta: number) => {
    cmdVersion.current += 1;
    setCamCmd({
      version: cmdVersion.current,
      position: [0, 3.2, 8.8],
      target: [0, 0, 0],
      azimuthDelta,
      polarDelta,
    });
  };

  const handleKeyDown = useCameraPresetKeyHandler({
    presets,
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
      aria-label="Interactive 3D Feature Copula Relationship Graph. Use keys 1 to 4 for camera presets, Arrow keys to orbit, plus and minus to zoom, R to reset."
      onKeyDown={handleKeyDown}
      className="relative w-full overflow-hidden rounded-2xl bg-[#040710]/70 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
    >
      <Canvas camera={{ position: [0, 3.2, 8.8], fov: 48 }} dpr={[1, 1.5]}>
        <ThreeCameraRig controlsRef={controlsRef} command={camCmd} motionMode={motionMode} />
        <ambientLight intensity={0.55} />
        <pointLight position={[8, 8, 6]} intensity={1.2} color="#00e5ff" />
        <pointLight position={[-8, -5, -6]} intensity={0.8} color="#8b5cf6" />

        {edges.map((e) => {
          const a = nodeMap.get(e.source);
          const b = nodeMap.get(e.target);
          if (!a || !b) return null;
          const highlighted =
            selectedFeature === a.feature ||
            selectedFeature === b.feature ||
            hovered === a.feature ||
            hovered === b.feature;
          return (
            <Line
              key={`${e.source}-${e.target}`}
              points={[
                [a.coord_x, a.coord_y, a.coord_z],
                [b.coord_x, b.coord_y, b.coord_z],
              ]}
              color={e.signed_r < 0 ? "#f43f5e" : "#00e5ff"}
              transparent
              opacity={highlighted ? 0.92 : 0.34}
              lineWidth={highlighted ? 2.5 : 1 + e.strength * 2.2}
            />
          );
        })}

        {nodes.map((node) => {
          const isSel = selectedFeature === node.feature || hovered === node.feature;
          const color = DOMAIN_COLORS[node.domain] ?? "#cbd5e1";
          const radius = 0.14 + Math.min(0.24, node.mean_abs_shap * 0.25);
          return (
            <group key={node.feature} position={[node.coord_x, node.coord_y, node.coord_z]}>
              <mesh
                onClick={(ev) => {
                  ev.stopPropagation();
                  onSelectFeature(node.feature);
                }}
                onPointerOver={() => setHovered(node.feature)}
                onPointerOut={() => setHovered(null)}
              >
                <sphereGeometry args={[isSel ? radius * 1.28 : radius, 20, 20]} />
                <meshStandardMaterial
                  color={color}
                  emissive={color}
                  emissiveIntensity={isSel ? 1.1 : 0.4}
                  roughness={0.25}
                />
              </mesh>
              {(isSel || node.mi_bits >= 0.005) && (
                <Html distanceFactor={10} position={[0, radius + 0.18, 0]} center>
                  <div className="pointer-events-none select-none rounded bg-slate-950/90 px-1.5 py-0.5 text-[9px] font-medium text-slate-100 ring-1 ring-cyan-500/35 whitespace-nowrap">
                    {node.feature}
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
          sceneName="Feature Copula 3D"
          presets={presets}
          activePresetId={activePresetId}
          announcement={announcement}
          onSelectPreset={triggerPreset}
          onZoom={triggerZoom}
        />
      </div>

      <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-2 rounded-lg bg-slate-950/80 px-2.5 py-1 text-[10px] text-slate-300 ring-1 ring-white/10">
        <span>Click node · Size = |TreeSHAP| · Keys [1–4] Presets · Arrows Orbit · [+/-] Zoom</span>
      </div>
    </div>
  );
}
