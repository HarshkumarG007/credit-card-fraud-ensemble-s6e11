import React, { useEffect, useRef, useState } from "react";
import type { CameraPresetName } from "./SpatialFrame";

interface OrbitCamera {
  yaw: number;
  pitch: number;
  distance: number;
}

const PRESETS: Record<CameraPresetName, OrbitCamera> = {
  isometric: { yaw: 0.68, pitch: 0.56, distance: 3.15 },
  overhead: { yaw: 0.02, pitch: 1.38, distance: 3.05 },
  side: { yaw: 1.52, pitch: 0.24, distance: 3.15 },
};

const VERTEX_SHADER_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
uniform mat4 uMvp;
out vec3 vNormal;
out vec3 vColor;
void main() {
  vNormal = aNormal;
  vColor = aColor;
  gl_Position = uMvp * vec4(aPosition, 1.0);
}
`;

const FRAGMENT_SHADER_SRC = `#version 300 es
precision mediump float;
in vec3 vNormal;
in vec3 vColor;
uniform vec3 uLightDir;
out vec4 fragColor;
void main() {
  vec3 n = normalize(vNormal);
  float diff = max(dot(n, normalize(uLightDir)), 0.0);
  float shade = 0.42 + 0.58 * diff;
  fragColor = vec4(vColor * shade, 1.0);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("Failed to allocate WebGL2 shader");
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const msg = gl.getShaderInfoLog(shader) || "Shader compilation error";
    gl.deleteShader(shader);
    throw new Error(msg);
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
  const prog = gl.createProgram();
  if (!prog) throw new Error("Failed to create WebGL2 program");
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const msg = gl.getProgramInfoLog(prog) || "Program link error";
    gl.deleteProgram(prog);
    throw new Error(msg);
  }
  return prog;
}

function mulMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}

function perspectiveMat4(fovYRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovYRad / 2.0);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / Math.max(0.1, aspect);
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}

function lookAtOrbitMat4(cam: OrbitCamera): Float32Array {
  const cp = Math.cos(cam.pitch);
  const sp = Math.sin(cam.pitch);
  const cy = Math.cos(cam.yaw);
  const sy = Math.sin(cam.yaw);
  const ex = cam.distance * cp * sy;
  const ey = cam.distance * sp;
  const ez = cam.distance * cp * cy;

  const zx = ex;
  const zy = ey;
  const zz = ez;
  const zLen = Math.hypot(zx, zy, zz) || 1;
  const fx = zx / zLen;
  const fy = zy / zLen;
  const fz = zz / zLen;

  // up = (0, 1, 0); right = normalize(up x z)
  let rx = 1 * fz - 0 * fy;
  let ry = 0 * fx - 0 * fz;
  let rz = 0 * fy - 1 * fx;
  const rLen = Math.hypot(rx, ry, rz) || 1;
  rx /= rLen;
  ry /= rLen;
  rz /= rLen;

  const ux = fy * rz - fz * ry;
  const uy = fz * rx - fx * rz;
  const uz = fx * ry - fy * rx;

  const m = new Float32Array(16);
  m[0] = rx;
  m[1] = ux;
  m[2] = fx;
  m[4] = ry;
  m[5] = uy;
  m[6] = fy;
  m[8] = rz;
  m[9] = uz;
  m[10] = fz;
  m[12] = -(rx * ex + ry * ey + rz * ez);
  m[13] = -(ux * ex + uy * ey + uz * ez);
  m[14] = -(fx * ex + fy * ey + fz * ez);
  m[15] = 1;
  return m;
}

function appendBox(
  outPos: number[],
  outNorm: number[],
  outCol: number[],
  cx: number,
  cyBottom: number,
  cz: number,
  sx: number,
  sy: number,
  sz: number,
  rgb: [number, number, number]
): void {
  const hx = sx * 0.5;
  const hz = sz * 0.5;
  const y0 = cyBottom;
  const y1 = cyBottom + sy;
  const x0 = cx - hx;
  const x1 = cx + hx;
  const z0 = cz - hz;
  const z1 = cz + hz;

  const faces: [number[], number[], number[], number[], number[]][] = [
    // +Y top
    [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0]],
    // +Z front
    [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1]],
    // -Z back
    [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1]],
    // +X right
    [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0]],
    // -X left
    [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0]],
  ];

  for (const [a, b, c, d, n] of faces) {
    const tri = [a, b, c, a, c, d];
    for (const v of tri) {
      outPos.push(v[0], v[1], v[2]);
      outNorm.push(n[0], n[1], n[2]);
      outCol.push(rgb[0], rgb[1], rgb[2]);
    }
  }
}

function lerpColor(t: number): [number, number, number] {
  const k = Math.max(0, Math.min(1, t));
  if (k < 0.5) {
    const u = k * 2;
    return [0.06 + u * 0.08, 0.72 + u * 0.11, 0.51 + u * 0.42];
  }
  const u = (k - 0.5) * 2;
  return [0.14 + u * 0.84, 0.83 - u * 0.39, 0.93 - u * 0.41];
}

interface MeshBuffers {
  vao: WebGLVertexArrayObject;
  vboPos: WebGLBuffer;
  vboNorm: WebGLBuffer;
  vboCol: WebGLBuffer;
  vertexCount: number;
}

function uploadMesh(
  gl: WebGL2RenderingContext,
  pos: number[],
  norm: number[],
  col: number[]
): MeshBuffers {
  const vao = gl.createVertexArray();
  if (!vao) throw new Error("Failed to allocate WebGL2 VAO");
  gl.bindVertexArray(vao);

  const makeAttr = (idx: number, data: number[]): WebGLBuffer => {
    const buf = gl.createBuffer();
    if (!buf) throw new Error("Failed to allocate WebGL2 buffer");
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(idx);
    gl.vertexAttribPointer(idx, 3, gl.FLOAT, false, 0, 0);
    return buf;
  };

  const vboPos = makeAttr(0, pos);
  const vboNorm = makeAttr(1, norm);
  const vboCol = makeAttr(2, col);
  gl.bindVertexArray(null);

  return {
    vao,
    vboPos,
    vboNorm,
    vboCol,
    vertexCount: Math.floor(pos.length / 3),
  };
}

function SpatialCanvasShell({
  sceneName,
  ariaLabel,
  summaryText,
  theme,
  motionMode,
  heightClass = "h-72",
  buildGeometry,
}: {
  sceneName: string;
  ariaLabel: string;
  summaryText: string;
  theme: "dark" | "light";
  motionMode: "full" | "reduced";
  heightClass?: string;
  buildGeometry: () => { pos: number[]; norm: number[]; col: number[] };
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [camera, setCamera] = useState<OrbitCamera>(PRESETS.isometric);
  const [activePreset, setActivePreset] = useState<CameraPresetName>("isometric");
  const cameraRef = useRef(camera);
  cameraRef.current = camera;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
    if (!gl) return;

    const program = createProgram(gl);
    const geom = buildGeometry();
    const mesh = uploadMesh(gl, geom.pos, geom.norm, geom.col);
    const uMvp = gl.getUniformLocation(program, "uMvp");
    const uLightDir = gl.getUniformLocation(program, "uLightDir");

    let rafId = 0;
    let cancelled = false;
    let lastTime = performance.now();

    const syncViewportAndDraw = (now: number) => {
      if (cancelled) return;
      const dt = Math.min(0.05, Math.max(0, (now - lastTime) / 1000));
      lastTime = now;

      if (motionMode === "full") {
        cameraRef.current = { ...cameraRef.current, yaw: cameraRef.current.yaw + dt * 0.16 };
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(160, Math.floor(canvas.clientWidth * dpr));
      const h = Math.max(120, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }

      gl.viewport(0, 0, canvas.width, canvas.height);
      if (theme === "light") {
        gl.clearColor(0.95, 0.97, 0.99, 1.0);
      } else {
        gl.clearColor(0.03, 0.05, 0.10, 1.0);
      }
      gl.enable(gl.DEPTH_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      gl.useProgram(program);
      const proj = perspectiveMat4(Math.PI / 4, canvas.width / canvas.height, 0.1, 30.0);
      const view = lookAtOrbitMat4(cameraRef.current);
      const mvp = mulMat4(proj, view);
      gl.uniformMatrix4fv(uMvp, false, mvp);
      gl.uniform3f(uLightDir, 0.45, 0.85, 0.55);

      gl.bindVertexArray(mesh.vao);
      gl.drawArrays(gl.TRIANGLES, 0, mesh.vertexCount);
      gl.bindVertexArray(null);

      if (motionMode === "full") {
        rafId = requestAnimationFrame(syncViewportAndDraw);
      }
    };

    syncViewportAndDraw(performance.now());
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => syncViewportAndDraw(performance.now())) : null;
    ro?.observe(canvas);

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      ro?.disconnect();
      gl.deleteBuffer(mesh.vboPos);
      gl.deleteBuffer(mesh.vboNorm);
      gl.deleteBuffer(mesh.vboCol);
      gl.deleteVertexArray(mesh.vao);
      gl.deleteProgram(program);
    };
  }, [buildGeometry, theme, motionMode, camera]);

  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 });

  const applyPreset = (name: CameraPresetName) => {
    setActivePreset(name);
    setCamera({ ...PRESETS[name] });
  };

  const nudge = (dYaw: number, dPitch: number) => {
    setCamera((c) => ({
      ...c,
      yaw: c.yaw + dYaw,
      pitch: Math.max(0.15, Math.min(1.48, c.pitch + dPitch)),
    }));
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="nx-mono" style={{ color: "var(--nx-cyan)" }}>
          WebGL2 Spatial Scene · {motionMode === "full" ? "Orbit Active" : "Static Frame"}
        </span>
        <div role="group" aria-label="3D camera angle presets" className="flex flex-wrap gap-1.5">
          {(["isometric", "overhead", "side"] as CameraPresetName[]).map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => applyPreset(p)}
              aria-pressed={activePreset === p}
              className="nx-focus min-h-[44px] rounded-lg px-2.5 py-1 capitalize"
              style={{
                border: "1px solid var(--nx-line)",
                backgroundColor: activePreset === p ? "var(--nx-bg-1)" : "transparent",
                color: activePreset === p ? "var(--nx-cyan)" : "var(--nx-text-2)",
              }}
            >
              {p}
            </button>
          ))}
          <button
            type="button"
            onClick={() => applyPreset("isometric")}
            className="nx-focus min-h-[44px] rounded-lg px-2.5 py-1"
            style={{ border: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}
          >
            Reset View
          </button>
        </div>
      </div>

      <canvas
        ref={canvasRef}
        tabIndex={0}
        role="img"
        aria-label={ariaLabel}
        data-spatial-scene={sceneName}
        className={`nx-focus block w-full rounded-lg ${heightClass} cursor-grab active:cursor-grabbing`}
        style={{ border: "1px solid var(--nx-line)" }}
        onPointerDown={(e) => {
          dragRef.current = { active: true, x: e.clientX, y: e.clientY };
        }}
        onPointerMove={(e) => {
          if (!dragRef.current.active) return;
          const dx = e.clientX - dragRef.current.x;
          const dy = e.clientY - dragRef.current.y;
          dragRef.current = { active: true, x: e.clientX, y: e.clientY };
          nudge(-dx * 0.01, dy * 0.01);
        }}
        onPointerUp={() => {
          dragRef.current.active = false;
        }}
        onPointerLeave={() => {
          dragRef.current.active = false;
        }}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") {
            e.preventDefault();
            nudge(-0.18, 0);
          } else if (e.key === "ArrowRight") {
            e.preventDefault();
            nudge(0.18, 0);
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            nudge(0, 0.12);
          } else if (e.key === "ArrowDown") {
            e.preventDefault();
            nudge(0, -0.12);
          }
        }}
      />
      <p className="text-[11px]" style={{ color: "var(--nx-text-2)" }}>
        {summaryText} Drag or use Arrow keys to adjust orbit; toggle <strong>2D: WebGL Safe</strong> above for SVG mode.
      </p>
    </div>
  );
}

export function SpatialTerrain3D({
  cells,
  theme = "dark",
  motionMode = "reduced",
}: {
  cells: { x: number; y: number; n: number; fraud_rate: number }[];
  theme?: "dark" | "light";
  motionMode?: "full" | "reduced";
}) {
  const buildGeometry = React.useCallback(() => {
    const pos: number[] = [];
    const norm: number[] = [];
    const col: number[] = [];
    const maxRate = Math.max(0.05, ...cells.map((c) => c.fraud_rate));

    // Base slab
    appendBox(pos, norm, col, 0, -0.34, 0, 2.25, 0.06, 2.25, [0.16, 0.22, 0.34]);

    for (const c of cells) {
      const normRate = c.fraud_rate / maxRate;
      const h = 0.08 + normRate * 1.15;
      const gx = ((c.x - 4.5) / 4.5) * 0.92;
      const gz = ((c.y - 4.5) / 4.5) * 0.92;
      appendBox(pos, norm, col, gx, -0.28, gz, 0.16, h, 0.16, lerpColor(normRate));
    }
    return { pos, norm, col };
  }, [cells]);

  return (
    <SpatialCanvasShell
      sceneName="terrain"
      ariaLabel="Interactive 3D fraud archetype risk terrain over aggregated k>=50 cells"
      summaryText={`${cells.length} aggregated cells rendered (all k >= 50).`}
      theme={theme}
      motionMode={motionMode}
      buildGeometry={buildGeometry}
    />
  );
}

export function SpatialFeatureNetwork3D({
  nodes,
  edges,
  theme = "dark",
  motionMode = "reduced",
}: {
  nodes: { name: string; univariate_auc: number }[];
  edges: { feature_a: string; feature_b: string; status: string; log_odds_diff: number }[];
  theme?: "dark" | "light";
  motionMode?: "full" | "reduced";
}) {
  const buildGeometry = React.useCallback(() => {
    const pos: number[] = [];
    const norm: number[] = [];
    const col: number[] = [];
    const topNodes = nodes.slice(0, 12);
    const coords = new Map<string, [number, number, number]>();
    const minAuc = Math.min(0.5, ...topNodes.map((n) => n.univariate_auc));
    const maxAuc = Math.max(minAuc + 0.05, ...topNodes.map((n) => n.univariate_auc));

    appendBox(pos, norm, col, 0, -0.45, 0, 2.3, 0.04, 2.3, [0.14, 0.19, 0.30]);

    topNodes.forEach((n, idx) => {
      const ang = (idx / Math.max(1, topNodes.length)) * Math.PI * 2;
      const r = 0.88;
      const t = (n.univariate_auc - minAuc) / (maxAuc - minAuc);
      const x = Math.cos(ang) * r;
      const z = Math.sin(ang) * r;
      const y = -0.15 + t * 0.72;
      coords.set(n.name, [x, y, z]);
      appendBox(pos, norm, col, x, -0.41, z, 0.14, 0.32 + t * 0.65, 0.14, lerpColor(t));
    });

    edges.slice(0, 18).forEach((e) => {
      const a = coords.get(e.feature_a);
      const b = coords.get(e.feature_b);
      if (!a || !b) return;
      const midX = (a[0] + b[0]) * 0.5;
      const midZ = (a[2] + b[2]) * 0.5;
      const midY = (a[1] + b[1]) * 0.5;
      const bridgeCol: [number, number, number] =
        e.status === "Validated" ? [0.06, 0.72, 0.51] : [0.13, 0.83, 0.93];
      appendBox(pos, norm, col, midX, midY, midZ, 0.08, 0.06, 0.08, bridgeCol);
    });

    return { pos, norm, col };
  }, [nodes, edges]);

  return (
    <SpatialCanvasShell
      sceneName="feature_network"
      ariaLabel="Interactive 3D feature constellation weighted by univariate ROC-AUC"
      summaryText={`${Math.min(12, nodes.length)} features positioned by univariate signal height.`}
      theme={theme}
      motionMode={motionMode}
      buildGeometry={buildGeometry}
    />
  );
}

export function SpatialHeroBackdrop3D({
  theme = "dark",
  motionMode = "reduced",
}: {
  theme?: "dark" | "light";
  motionMode?: "full" | "reduced";
}) {
  const buildGeometry = React.useCallback(() => {
    const pos: number[] = [];
    const norm: number[] = [];
    const col: number[] = [];
    for (let i = -3; i <= 3; i++) {
      for (let j = -3; j <= 3; j++) {
        const dist = Math.hypot(i, j);
        const h = 0.08 + Math.max(0, 1.0 - dist / 4.2) * 0.55;
        appendBox(pos, norm, col, i * 0.28, -0.35, j * 0.28, 0.14, h, 0.14, lerpColor(1.0 - dist / 4.5));
      }
    }
    return { pos, norm, col };
  }, []);

  return (
    <SpatialCanvasShell
      sceneName="hero_manifold"
      ariaLabel="Interactive 3D fraud intelligence spatial manifold preview"
      summaryText="49 aggregated risk lattice columns."
      theme={theme}
      motionMode={motionMode}
      heightClass="h-56"
      buildGeometry={buildGeometry}
    />
  );
}
