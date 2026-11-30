import React, { Component, Suspense, useEffect, useState } from "react";

export type CameraPresetName = "isometric" | "overhead" | "side";

class WebGLErrorBoundary extends Component<
  { fallback: React.ReactNode; onError?: () => void; children: React.ReactNode },
  { hasError: boolean }
> {
  constructor(props: { fallback: React.ReactNode; onError?: () => void; children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  componentDidCatch(): void {
    this.props.onError?.();
  }

  render() {
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

export function detectWebGL2Support(): boolean {
  if (typeof window === "undefined" || typeof document === "undefined") return false;
  if (typeof navigator !== "undefined" && /jsdom/i.test(navigator.userAgent)) return false;
  try {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2");
    if (!gl) return false;
    const ext = gl.getExtension("WEBGL_lose_context");
    ext?.loseContext();
    return true;
  } catch {
    return false;
  }
}

export const LazySpatialTerrain3D = React.lazy(() =>
  import("./SpatialCanvases").then((m) => ({ default: m.SpatialTerrain3D }))
);

export const LazySpatialNetwork3D = React.lazy(() =>
  import("./SpatialCanvases").then((m) => ({ default: m.SpatialFeatureNetwork3D }))
);

export const LazySpatialHero3D = React.lazy(() =>
  import("./SpatialCanvases").then((m) => ({ default: m.SpatialHeroBackdrop3D }))
);

export function SpatialSwitch({
  webglSafe,
  title,
  fallback2d,
  children,
}: {
  webglSafe: boolean;
  title: string;
  fallback2d: React.ReactNode;
  children: React.ReactNode;
}) {
  const [supported, setSupported] = useState(false);
  const [glFailed, setGlFailed] = useState(false);

  useEffect(() => {
    setSupported(detectWebGL2Support());
  }, []);

  const use3D = !webglSafe && supported && !glFailed;

  if (!use3D) {
    return (
      <div data-spatial-mode="2d-safe" aria-label={`${title} 2D safe view`}>
        {fallback2d}
      </div>
    );
  }

  return (
    <WebGLErrorBoundary fallback={fallback2d} onError={() => setGlFailed(true)}>
      <Suspense fallback={fallback2d}>{children}</Suspense>
    </WebGLErrorBoundary>
  );
}
