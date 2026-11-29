import { useEffect, useRef, type KeyboardEvent } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Camera, Focus, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import type { MotionMode } from "../../types";

export interface CameraPresetSpec {
  id: string;
  label: string;
  hotkey: string;
  description: string;
  position: [number, number, number];
  target: [number, number, number];
}

export interface CameraCommandState {
  version: number;
  position: [number, number, number];
  target: [number, number, number];
  zoomFactor?: number;
  azimuthDelta?: number;
  polarDelta?: number;
}

interface OrbitControlsLike {
  target: THREE.Vector3;
  update: () => void;
}

/**
 * R3F internal camera rig controller supporting smooth animated camera transitions
 * and accessible keyboard orbit/zoom adjustments without blocking user mouse dragging.
 */
export function ThreeCameraRig({
  controlsRef,
  command,
  motionMode,
}: {
  controlsRef: { current: OrbitControlsLike | null };
  command: CameraCommandState | null;
  motionMode: MotionMode;
}) {
  const { camera } = useThree();
  const goalPos = useRef<THREE.Vector3 | null>(null);
  const goalTarget = useRef<THREE.Vector3 | null>(null);
  const lastHandledVersion = useRef<number>(0);

  useEffect(() => {
    if (!command || command.version === lastHandledVersion.current) return;
    lastHandledVersion.current = command.version;

    const currentTarget = controlsRef.current?.target
      ? controlsRef.current.target.clone()
      : new THREE.Vector3(...command.target);

    if (command.zoomFactor && command.zoomFactor !== 1) {
      const offset = camera.position.clone().sub(currentTarget);
      const len = THREE.MathUtils.clamp(offset.length() * command.zoomFactor, 2.8, 18.0);
      offset.normalize().multiplyScalar(len);
      goalPos.current = currentTarget.clone().add(offset);
      goalTarget.current = currentTarget;
    } else if (command.azimuthDelta || command.polarDelta) {
      const offset = camera.position.clone().sub(currentTarget);
      const spherical = new THREE.Spherical().setFromVector3(offset);
      spherical.theta += command.azimuthDelta ?? 0;
      spherical.phi = THREE.MathUtils.clamp(spherical.phi + (command.polarDelta ?? 0), 0.2, Math.PI * 0.49);
      const nextOffset = new THREE.Vector3().setFromSpherical(spherical);
      goalPos.current = currentTarget.clone().add(nextOffset);
      goalTarget.current = currentTarget;
    } else {
      goalPos.current = new THREE.Vector3(...command.position);
      goalTarget.current = new THREE.Vector3(...command.target);
    }

    if (motionMode === "reduced" && goalPos.current && goalTarget.current) {
      camera.position.copy(goalPos.current);
      if (controlsRef.current) {
        controlsRef.current.target.copy(goalTarget.current);
        controlsRef.current.update();
      } else {
        camera.lookAt(goalTarget.current);
      }
      goalPos.current = null;
      goalTarget.current = null;
    }
  }, [command, camera, controlsRef, motionMode]);

  useFrame((_, delta) => {
    if (!goalPos.current || !goalTarget.current) return;
    const alpha = Math.min(1, delta * 7.5);
    camera.position.lerp(goalPos.current, alpha);
    if (controlsRef.current) {
      controlsRef.current.target.lerp(goalTarget.current, alpha);
      controlsRef.current.update();
    } else {
      camera.lookAt(goalTarget.current);
    }
    const posDist = camera.position.distanceTo(goalPos.current);
    const tgtDist = controlsRef.current ? controlsRef.current.target.distanceTo(goalTarget.current) : 0;
    if (posDist < 0.025 && tgtDist < 0.025) {
      camera.position.copy(goalPos.current);
      if (controlsRef.current) {
        controlsRef.current.target.copy(goalTarget.current);
        controlsRef.current.update();
      }
      goalPos.current = null;
      goalTarget.current = null;
    }
  });

  return null;
}

/**
 * Accessible keyboard & pointer toolbar for Three.js viewports.
 * Supports 1-4 hotkeys for named presets, R for reset, +/- for zoom, and Arrow keys for orbit.
 */
export function useCameraPresetKeyHandler({
  presets,
  activePresetId,
  onSelectPreset,
  onZoom,
  onOrbit,
}: {
  presets: CameraPresetSpec[];
  activePresetId: string;
  onSelectPreset: (preset: CameraPresetSpec) => void;
  onZoom: (factor: number) => void;
  onOrbit: (azimuthDelta: number, polarDelta: number) => void;
}) {
  return (e: KeyboardEvent<HTMLElement>) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

    const byKey = presets.find((p) => p.hotkey === e.key);
    if (byKey) {
      e.preventDefault();
      onSelectPreset(byKey);
      return;
    }
    if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      if (presets[0]) onSelectPreset(presets[0]);
      return;
    }
    if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      onZoom(0.84);
      return;
    }
    if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      onZoom(1.18);
      return;
    }
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      onOrbit(0.22, 0);
      return;
    }
    if (e.key === "ArrowRight") {
      e.preventDefault();
      onOrbit(-0.22, 0);
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      onOrbit(0, -0.15);
      return;
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      onOrbit(0, 0.15);
      return;
    }
    void activePresetId;
  };
}

export function CameraPresetToolbar({
  sceneName,
  presets,
  activePresetId,
  announcement,
  onSelectPreset,
  onZoom,
}: {
  sceneName: string;
  presets: CameraPresetSpec[];
  activePresetId: string;
  announcement: string;
  onSelectPreset: (preset: CameraPresetSpec) => void;
  onZoom: (factor: number) => void;
}) {
  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-700/60 bg-slate-950/85 px-2.5 py-1.5 backdrop-blur-md"
      role="toolbar"
      aria-label={`${sceneName} 3D Camera Controls`}
    >
      <div className="flex flex-wrap items-center gap-1">
        <span className="mr-1 inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <Camera className="h-3 w-3 text-cyan-400" /> View
        </span>
        {presets.map((p, idx) => {
          const active = activePresetId === p.id;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => onSelectPreset(p)}
              aria-pressed={active}
              title={`${p.description} (Key ${p.hotkey})`}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-medium transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400 ${
                active
                  ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/60"
                  : "bg-slate-900/90 text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              {idx === 0 ? <RotateCcw className="h-2.5 w-2.5" /> : <Focus className="h-2.5 w-2.5 opacity-75" />}
              <span>{p.label}</span>
              <span className="mono-num text-[9px] text-slate-400">[{p.hotkey}]</span>
            </button>
          );
        })}
      </div>

      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={() => onZoom(0.84)}
          aria-label={`Zoom in ${sceneName}`}
          title="Zoom in (+ key)"
          className="rounded-md bg-slate-900/90 p-1 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
        >
          <ZoomIn className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={() => onZoom(1.18)}
          aria-label={`Zoom out ${sceneName}`}
          title="Zoom out (- key)"
          className="rounded-md bg-slate-900/90 p-1 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
        >
          <ZoomOut className="h-3.5 w-3.5" />
        </button>
        <span className="sr-only" aria-live="polite">
          {announcement}
        </span>
      </div>
    </div>
  );
}
