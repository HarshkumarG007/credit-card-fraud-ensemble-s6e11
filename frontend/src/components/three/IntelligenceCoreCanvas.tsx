import { useMemo, useRef, useState, type ComponentRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { FeatureNode3D, ModelRegistryEntry, MotionMode } from "../../types";
import {
  CameraPresetToolbar,
  ThreeCameraRig,
  useCameraPresetKeyHandler,
  type CameraCommandState,
  type CameraPresetSpec,
} from "./CameraPresetControls";

const CORE_PRESETS: CameraPresetSpec[] = [
  { id: "orbit", label: "Core Orbit", hotkey: "1", description: "Default oblique six-family constellation", position: [0, 1.8, 6.8], target: [0, 0, 0] },
  { id: "top", label: "Top Lattice", hotkey: "2", description: "Overhead view of outer feature shells", position: [0.01, 7.6, 0.01], target: [0, 0, 0] },
  { id: "equator", label: "Equatorial", hotkey: "3", description: "Level equatorial family orbit", position: [6.8, 0.15, 0.2], target: [0, 0, 0] },
  { id: "close", label: "Core Zoom", hotkey: "4", description: "Inspect central Fresnel geodesic core", position: [2.8, 1.2, 3.6], target: [0, 0, 0] },
];

interface IntelligenceCoreCanvasProps {
  features: FeatureNode3D[];
  models: ModelRegistryEntry[];
  motionMode: MotionMode;
  height?: number;
}

const CORE_VERTEX_SHADER = `
  varying vec3 vNormal;
  varying vec3 vViewPos;
  uniform float uTime;
  void main() {
    vNormal = normalize(normalMatrix * normal);
    vec3 displaced = position + normal * (0.04 * sin(position.x * 4.0 + uTime * 1.6) * cos(position.y * 4.0 + uTime * 1.2));
    vec4 mvPos = modelViewMatrix * vec4(displaced, 1.0);
    vViewPos = -mvPos.xyz;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const CORE_FRAGMENT_SHADER = `
  varying vec3 vNormal;
  varying vec3 vViewPos;
  uniform float uTime;
  void main() {
    vec3 viewDir = normalize(vViewPos);
    float fresnel = pow(1.0 - max(dot(vNormal, viewDir), 0.0), 2.4);
    vec3 cyan = vec3(0.0, 0.898, 1.0);
    vec3 violet = vec3(0.545, 0.361, 0.965);
    float mixWave = 0.5 + 0.5 * sin(uTime * 1.2 + vNormal.y * 2.5);
    vec3 col = mix(violet, cyan, fresnel * 0.75 + mixWave * 0.25);
    gl_FragColor = vec4(col, 0.22 + fresnel * 0.72);
  }
`;

const FAMILY_COLORS: Record<string, string> = {
  LightGBM: "#00e5ff",
  "XGBoost CUDA": "#60a5fa",
  "CatBoost GPU": "#f59e0b",
  "Spline-GAM LR": "#10b981",
  "TabM (Kaggle T4)": "#ec4899",
  "PyTorch Neural Net": "#8b5cf6",
};

function CoreScene({ features, models, animate }: { features: FeatureNode3D[]; models: ModelRegistryEntry[]; animate: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const shaderRef = useRef<THREE.ShaderMaterial>(null);

  const uniforms = useMemo(() => ({ uTime: { value: 0 } }), []);

  // Top representative per model family positioned in wide 3D orbit (non-overlapping labels)
  const familyOrbs = useMemo(() => {
    const fams = ["LightGBM", "XGBoost CUDA", "CatBoost GPU", "Spline-GAM LR", "TabM (Kaggle T4)", "PyTorch Neural Net"];
    const elevations = [0.65, -0.75, 0.9, -0.55, 0.35, -0.95];
    return fams.map((fam, idx) => {
      const m = models.find((x) => x.family === fam);
      const angle = (idx / fams.length) * Math.PI * 2 + 0.42;
      const r = 2.35;
      return {
        family: fam,
        label: fam.replace(" (Kaggle T4)", "").replace(" CUDA", "").replace(" GPU", ""),
        auc: m?.oof_auc ?? null,
        pos: [Math.cos(angle) * r, elevations[idx] ?? 0, Math.sin(angle) * r] as [number, number, number],
        color: FAMILY_COLORS[fam] ?? "#00e5ff",
      };
    });
  }, [models]);

  const featureOrbs = useMemo(() => {
    return features.slice(0, 24).map((f) => ({
      feature: f.feature,
      mi: f.mi_bits,
      pos: [f.coord_x * 0.68, f.coord_y * 0.68, f.coord_z * 0.68] as [number, number, number],
      size: 0.055 + Math.min(0.11, f.mi_bits * 6.5),
    }));
  }, [features]);

  useFrame((_, delta) => {
    if (!animate) return;
    if (shaderRef.current) {
      shaderRef.current.uniforms.uTime.value += delta;
    }
    if (groupRef.current) {
      groupRef.current.rotation.y += delta * 0.14;
    }
  });

  return (
    <>
      <ambientLight intensity={0.45} />
      <pointLight position={[6, 6, 6]} intensity={1.3} color="#00e5ff" />
      <pointLight position={[-6, -4, -5]} intensity={1.1} color="#8b5cf6" />

      <group ref={groupRef}>
        {/* Custom GLSL Fresnel Core */}
        <mesh>
          <icosahedronGeometry args={[1.05, 4]} />
          <shaderMaterial
            ref={shaderRef}
            vertexShader={CORE_VERTEX_SHADER}
            fragmentShader={CORE_FRAGMENT_SHADER}
            uniforms={uniforms}
            transparent
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </mesh>

        {/* Inner wireframe geodesic cage */}
        <mesh>
          <icosahedronGeometry args={[1.18, 1]} />
          <meshBasicMaterial color="#00e5ff" wireframe transparent opacity={0.22} />
        </mesh>

        {/* 6 Family Constellation Orbs */}
        {familyOrbs.map((orb) => (
          <group key={orb.family} position={orb.pos}>
            <mesh>
              <sphereGeometry args={[0.16, 20, 20]} />
              <meshStandardMaterial color={orb.color} emissive={orb.color} emissiveIntensity={0.8} roughness={0.2} />
            </mesh>
            <Line points={[[0, 0, 0], [-orb.pos[0], -orb.pos[1], -orb.pos[2]]]} color={orb.color} transparent opacity={0.35} lineWidth={1.2} />
            <Html distanceFactor={8} position={[0, 0.28, 0]} center>
              <div className="pointer-events-none select-none rounded bg-slate-950/85 px-1.5 py-0.5 text-[9px] font-semibold tracking-wide text-slate-100 ring-1 ring-white/15 whitespace-nowrap">
                {orb.label} <span className="text-cyan-400">{orb.auc !== null ? orb.auc.toFixed(4) : "N/A"}</span>
              </div>
            </Html>
          </group>
        ))}

        {/* 24 Outer Feature Signal Lattice */}
        {featureOrbs.map((fn) => (
          <group key={fn.feature} position={fn.pos}>
            <mesh>
              <sphereGeometry args={[fn.size, 12, 12]} />
              <meshStandardMaterial color="#38bdf8" emissive="#0284c7" emissiveIntensity={0.45} />
            </mesh>
          </group>
        ))}
      </group>
    </>
  );
}

function CoreOrbitControlsWrapper({
  command,
  motionMode,
}: {
  command: CameraCommandState | null;
  motionMode: MotionMode;
}) {
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  return (
    <>
      <ThreeCameraRig controlsRef={controlsRef} command={command} motionMode={motionMode} />
      <OrbitControls ref={controlsRef} enablePan={false} minDistance={4.2} maxDistance={10.5} autoRotate={false} />
    </>
  );
}

export default function IntelligenceCoreCanvas({
  features,
  models,
  motionMode,
  height = 420,
}: IntelligenceCoreCanvasProps) {
  const [activePresetId, setActivePresetId] = useState<string>("orbit");
  const [announcement, setAnnouncement] = useState<string>("Core Orbit view active.");
  const [camCmd, setCamCmd] = useState<CameraCommandState | null>(null);
  const cmdVersion = useRef(0);

  const triggerPreset = (preset: CameraPresetSpec) => {
    cmdVersion.current += 1;
    setActivePresetId(preset.id);
    setAnnouncement(`Intelligence Core camera switched to ${preset.label}.`);
    setCamCmd({ version: cmdVersion.current, position: preset.position, target: preset.target });
  };

  const triggerZoom = (factor: number) => {
    cmdVersion.current += 1;
    setAnnouncement(factor < 1 ? "Zoomed in Intelligence Core." : "Zoomed out Intelligence Core.");
    setCamCmd({ version: cmdVersion.current, position: [0, 1.8, 6.8], target: [0, 0, 0], zoomFactor: factor });
  };

  const triggerOrbit = (azimuthDelta: number, polarDelta: number) => {
    cmdVersion.current += 1;
    setCamCmd({
      version: cmdVersion.current,
      position: [0, 1.8, 6.8],
      target: [0, 0, 0],
      azimuthDelta,
      polarDelta,
    });
  };

  const handleKeyDown = useCameraPresetKeyHandler({
    presets: CORE_PRESETS,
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
      aria-label="Interactive 3D Intelligence Core Constellation. Use keys 1 to 4 for camera presets, Arrow keys to orbit, plus and minus to zoom, R to reset."
      onKeyDown={handleKeyDown}
      className="relative w-full overflow-hidden rounded-2xl focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
    >
      <Canvas camera={{ position: [0, 1.8, 6.8], fov: 46 }} dpr={[1, 1.5]}>
        <CoreScene features={features} models={models} animate={motionMode === "full"} />
        <CoreOrbitControlsWrapper command={camCmd} motionMode={motionMode} />
      </Canvas>
      <div className="absolute left-2.5 right-2.5 top-2.5 z-10">
        <CameraPresetToolbar
          sceneName="Intelligence Core 3D"
          presets={CORE_PRESETS}
          activePresetId={activePresetId}
          announcement={announcement}
          onSelectPreset={triggerPreset}
          onZoom={triggerZoom}
        />
      </div>
      <div className="pointer-events-none absolute bottom-3 left-3 rounded-md bg-slate-950/75 px-2.5 py-1 text-[10px] text-slate-300 ring-1 ring-white/10">
        Drag/Arrows Orbit · Keys [1–4] Presets · [+/-] Zoom · Inner: 6 Families · Outer: 24 Signals
      </div>
    </div>
  );
}
