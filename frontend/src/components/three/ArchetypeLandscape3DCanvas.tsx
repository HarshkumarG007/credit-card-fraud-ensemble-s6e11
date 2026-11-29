import { useEffect, useMemo, useRef, useState, type ComponentRef } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { ArchetypeManifoldPoint3D, MotionMode } from "../../types";
import {
  CameraPresetToolbar,
  ThreeCameraRig,
  useCameraPresetKeyHandler,
  type CameraCommandState,
  type CameraPresetSpec,
} from "./CameraPresetControls";

interface ArchetypeLandscape3DCanvasProps {
  points: ArchetypeManifoldPoint3D[];
  archetypeCenters: Array<{ cluster_id: number; label: string; x_mean: number; y_mean: number; count: number }>;
  highlightCluster: string | null;
  motionMode?: MotionMode;
  height?: number;
}

const ARCHETYPE_PRESETS: CameraPresetSpec[] = [
  { id: "iso", label: "Isometric Terrain", hotkey: "1", description: "Default 3D density peak perspective", position: [7.2, 6.2, 7.6], target: [0, 1.0, 0] },
  { id: "top", label: "Top Heat Grid", hotkey: "2", description: "Overhead 24x24 manifold map", position: [0.01, 13.5, 0.01], target: [0, 0, 0] },
  { id: "basin", label: "Stealth Basin", hotkey: "3", description: "Low angle into low-flag stealth clusters", position: [-6.5, 3.6, 6.8], target: [-0.8, 0.8, 0.6] },
  { id: "peaks", label: "High-Flag Peaks", hotkey: "4", description: "Horizon elevation profile", position: [8.8, 2.5, -2.8], target: [0.4, 1.4, 0] },
];

function TerrainColumns({
  points,
  highlightCluster,
}: {
  points: ArchetypeManifoldPoint3D[];
  highlightCluster: string | null;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const dummy = useMemo(() => new THREE.Object3D(), []);
  useEffect(() => {
    const inst = meshRef.current;
    if (!inst) return;
    const color = new THREE.Color();

    points.forEach((pt, idx) => {
      const h = Math.max(0.18, pt.y);
      dummy.position.set(pt.x, h * 0.5, pt.z);
      const footprint = 0.14 + Math.min(0.16, Math.log1p(pt.total_count) * 0.032);
      dummy.scale.set(footprint, h, footprint);
      dummy.updateMatrix();
      inst.setMatrixAt(idx, dummy.matrix);

      const dimmed = highlightCluster && pt.nearest_archetype !== highlightCluster;
      if (dimmed) {
        color.set("#1e293b");
      } else if (pt.fraud_share >= 0.72) {
        color.set("#f43f5e");
      } else if (pt.fraud_share >= 0.50) {
        color.set("#f59e0b");
      } else if (pt.fraud_share >= 0.28) {
        color.set("#8b5cf6");
      } else {
        color.set("#06b6d4");
      }
      inst.setColorAt(idx, color);
    });
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  }, [points, highlightCluster, dummy]);

  if (points.length === 0) return null;

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, points.length]}>
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial roughness={0.3} metalness={0.25} />
    </instancedMesh>
  );
}

export default function ArchetypeLandscape3DCanvas({
  points,
  archetypeCenters,
  highlightCluster,
  motionMode = "full",
  height = 380,
}: ArchetypeLandscape3DCanvasProps) {
  const [activePresetId, setActivePresetId] = useState<string>("iso");
  const [announcement, setAnnouncement] = useState<string>("Isometric 3D Archetype Terrain active.");
  const [camCmd, setCamCmd] = useState<CameraCommandState | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const cmdVersion = useRef(0);

  const triggerPreset = (preset: CameraPresetSpec) => {
    cmdVersion.current += 1;
    setActivePresetId(preset.id);
    setAnnouncement(`Archetype camera switched to ${preset.label}.`);
    setCamCmd({ version: cmdVersion.current, position: preset.position, target: preset.target });
  };

  const triggerZoom = (factor: number) => {
    cmdVersion.current += 1;
    setAnnouncement(factor < 1 ? "Zoomed in Archetype 3D Terrain." : "Zoomed out Archetype 3D Terrain.");
    setCamCmd({ version: cmdVersion.current, position: [7.2, 6.2, 7.6], target: [0, 1.0, 0], zoomFactor: factor });
  };

  const triggerOrbit = (azimuthDelta: number, polarDelta: number) => {
    cmdVersion.current += 1;
    setCamCmd({
      version: cmdVersion.current,
      position: [7.2, 6.2, 7.6],
      target: [0, 1.0, 0],
      azimuthDelta,
      polarDelta,
    });
  };

  const handleKeyDown = useCameraPresetKeyHandler({
    presets: ARCHETYPE_PRESETS,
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
      aria-label="Interactive 3D Fraud Archetype Terrain. Use keys 1 to 4 for camera presets, Arrow keys to orbit, plus and minus to zoom, R to reset."
      onKeyDown={handleKeyDown}
      className="relative w-full overflow-hidden rounded-2xl bg-[#040710]/70 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
    >
      <Canvas camera={{ position: [7.2, 6.2, 7.6], fov: 46 }} dpr={[1, 1.5]}>
        <ThreeCameraRig controlsRef={controlsRef} command={camCmd} motionMode={motionMode} />
        <ambientLight intensity={0.6} />
        <directionalLight position={[6, 12, 6]} intensity={1.1} color="#ffffff" />
        <pointLight position={[-6, 4, -6]} intensity={0.9} color="#8b5cf6" />

        <gridHelper args={[16, 20, "#1e293b", "#0f172a"]} position={[0, 0, 0]} />
        <TerrainColumns points={points} highlightCluster={highlightCluster} />

        {archetypeCenters.map((c) => {
          const x = c.x_mean * 0.16;
          const z = c.y_mean * 0.16;
          return (
            <group key={c.cluster_id} position={[x, 3.6, z]}>
              <Html center distanceFactor={11}>
                <div className="pointer-events-none select-none rounded-md border border-cyan-400/50 bg-slate-950/90 px-2 py-0.5 text-[10px] font-bold text-white shadow-md whitespace-nowrap">
                  <span className="text-cyan-400">A{c.cluster_id}</span> · {c.count.toLocaleString()}
                </div>
              </Html>
            </group>
          );
        })}

        <OrbitControls ref={controlsRef} enablePan={true} minDistance={4} maxDistance={17} maxPolarAngle={Math.PI * 0.48} />
      </Canvas>

      <div className="absolute left-2.5 right-2.5 top-2.5 z-10">
        <CameraPresetToolbar
          sceneName="Archetype Terrain 3D"
          presets={ARCHETYPE_PRESETS}
          activePresetId={activePresetId}
          announcement={announcement}
          onSelectPreset={triggerPreset}
          onZoom={triggerZoom}
        />
      </div>

      <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg bg-slate-950/80 px-2.5 py-1 text-[10px] text-slate-300 ring-1 ring-white/10">
        Height = Fraud Density Peak · Keys [1–4] Presets · Arrows Orbit · [+/-] Zoom · Zero Raw Rows
      </div>
    </div>
  );
}
