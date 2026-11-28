import { useEffect, useMemo, useRef } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { ArchetypeManifoldPoint3D } from "../../types";

interface ArchetypeLandscape3DCanvasProps {
  points: ArchetypeManifoldPoint3D[];
  archetypeCenters: Array<{ cluster_id: number; label: string; x_mean: number; y_mean: number; count: number }>;
  highlightCluster: string | null;
  height?: number;
}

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
  height = 380,
}: ArchetypeLandscape3DCanvasProps) {
  return (
    <div style={{ height }} className="relative w-full overflow-hidden rounded-2xl bg-[#040710]/70">
      <Canvas camera={{ position: [7.2, 6.2, 7.6], fov: 46 }} dpr={[1, 1.5]}>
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

        <OrbitControls enablePan={true} minDistance={4} maxDistance={17} maxPolarAngle={Math.PI * 0.48} />
      </Canvas>
      <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg bg-slate-950/80 px-2.5 py-1 text-[10px] text-slate-300 ring-1 ring-white/10">
        Height = Fraud Density Peak · Color: Coral (&gt;=72%) · Amber (&gt;=50%) · Violet · Cyan (Low Risk) · Zero Raw Rows
      </div>
    </div>
  );
}
