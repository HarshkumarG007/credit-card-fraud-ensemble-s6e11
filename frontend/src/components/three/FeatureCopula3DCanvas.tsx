import { useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import type { FeatureEdge3D, FeatureNode3D } from "../../types";

interface FeatureCopula3DCanvasProps {
  nodes: FeatureNode3D[];
  edges: FeatureEdge3D[];
  selectedFeature: string | null;
  onSelectFeature: (name: string) => void;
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
  height = 380,
}: FeatureCopula3DCanvasProps) {
  const [hovered, setHovered] = useState<string | null>(null);
  const nodeMap = new Map(nodes.map((n) => [n.feature, n]));

  return (
    <div style={{ height }} className="relative w-full overflow-hidden rounded-2xl bg-[#040710]/70">
      <Canvas camera={{ position: [0, 3.2, 8.8], fov: 48 }} dpr={[1, 1.5]}>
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

        <OrbitControls enablePan={false} minDistance={4.5} maxDistance={14} />
      </Canvas>

      <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-2 rounded-lg bg-slate-950/80 px-2.5 py-1 text-[10px] text-slate-300 ring-1 ring-white/10">
        <span>Click node to inspect · Size = |TreeSHAP| · Cyan/Rose edge = +/- Copula r</span>
      </div>
    </div>
  );
}
