import { Component, Suspense, type ReactNode } from "react";
import type { MotionMode } from "../types";

export function isWebGLAvailable(): boolean {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return false;
  }
  try {
    const canvas = document.createElement("canvas");
    return Boolean(window.WebGLRenderingContext && (canvas.getContext("webgl2") || canvas.getContext("webgl")));
  } catch {
    return false;
  }
}

interface ErrorBoundaryProps {
  fallback: ReactNode;
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

class CanvasErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

interface WebGLGuardProps {
  motionMode: MotionMode;
  fallback: ReactNode;
  children: ReactNode;
}

export function WebGLGuard({ motionMode, fallback, children }: WebGLGuardProps) {
  if (motionMode === "safe-2d" || !isWebGLAvailable()) {
    return <>{fallback}</>;
  }
  return (
    <CanvasErrorBoundary fallback={fallback}>
      <Suspense fallback={fallback}>{children}</Suspense>
    </CanvasErrorBoundary>
  );
}
