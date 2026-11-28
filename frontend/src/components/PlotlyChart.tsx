import { useEffect, useRef } from "react";
import type { ThemeMode } from "../types";

interface PlotlyChartProps {
  data: Array<Record<string, unknown>>;
  layout?: Record<string, unknown>;
  theme: ThemeMode;
  height?: number;
  className?: string;
}

export function PlotlyChart({ data, layout = {}, theme, height = 310, className = "" }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    let plotlyRef: typeof import("plotly.js-cartesian-dist-min") | null = null;
    const node = containerRef.current;
    if (!node) return;

    void import("plotly.js-cartesian-dist-min")
      .then((mod) => {
        if (!active || !containerRef.current) return;
        plotlyRef = mod;
        const isDark = theme === "dark";
        const baseLayout: Record<string, unknown> = {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(0,0,0,0)",
          font: {
            family: "Inter, system-ui, sans-serif",
            color: isDark ? "#cbd5e1" : "#1e293b",
            size: 11,
          },
          margin: { l: 55, r: 18, t: 24, b: 42 },
          xaxis: {
            gridcolor: isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)",
            zerolinecolor: isDark ? "rgba(148,163,184,0.2)" : "rgba(15,23,42,0.15)",
            ...(typeof layout.xaxis === "object" && layout.xaxis ? layout.xaxis : {}),
          },
          yaxis: {
            gridcolor: isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)",
            zerolinecolor: isDark ? "rgba(148,163,184,0.2)" : "rgba(15,23,42,0.15)",
            ...(typeof layout.yaxis === "object" && layout.yaxis ? layout.yaxis : {}),
          },
          legend: {
            orientation: "h",
            y: -0.2,
            font: { size: 10 },
          },
          ...layout,
          height,
        };
        return mod.react(
          containerRef.current,
          data,
          baseLayout,
          { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] },
        );
      })
      .catch(() => {
        // Silently degrade in minimal test environments without full canvas
      });

    return () => {
      active = false;
      if (plotlyRef && node) {
        try {
          plotlyRef.purge(node);
        } catch {
          // ignore cleanup errors
        }
      }
    };
  }, [data, layout, theme, height]);

  return <div ref={containerRef} style={{ height }} className={`w-full ${className}`} />;
}
