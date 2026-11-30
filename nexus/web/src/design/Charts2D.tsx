export interface UncertaintyPoint {
  name: string;
  oof_auc: number;
  ci_low: number;
  ci_high: number;
  se: number;
}

export function CandidateIntervalPlot({ candidates }: { candidates: UncertaintyPoint[] }) {
  if (candidates.length === 0) {
    return <p className="text-xs" style={{ color: "var(--nx-text-2)" }}>No candidate uncertainty rows available.</p>;
  }
  const lo = Math.min(...candidates.map((c) => c.ci_low)) - 0.0002;
  const hi = Math.max(...candidates.map((c) => c.ci_high)) + 0.0002;
  const span = Math.max(1e-6, hi - lo);
  const toX = (v: number) => 205 + ((v - lo) / span) * 335;
  const height = 40 + candidates.length * 42;

  return (
    <svg
      viewBox={`0 0 560 ${height}`}
      className="w-full"
      role="img"
      aria-label="2D confidence interval plot for final ensemble candidates"
    >
      <line x1="205" y1="16" x2="540" y2="16" stroke="var(--nx-line)" strokeWidth="1" />
      {candidates.map((c, idx) => {
        const y = 38 + idx * 42;
        const x0 = toX(c.ci_low);
        const xMid = toX(c.oof_auc);
        const x1 = toX(c.ci_high);
        const label = c.name.length > 28 ? `${c.name.slice(0, 27)}…` : c.name;
        return (
          <g key={c.name}>
            <text x="8" y={y + 4} fill="var(--nx-text-2)" fontSize="10" fontFamily="monospace">
              <title>{c.name}</title>
              {label}
            </text>
            <line x1={x0} y1={y} x2={x1} y2={y} stroke="var(--nx-cyan)" strokeWidth="2.5" />
            <line x1={x0} y1={y - 6} x2={x0} y2={y + 6} stroke="var(--nx-cyan)" strokeWidth="2" />
            <line x1={x1} y1={y - 6} x2={x1} y2={y + 6} stroke="var(--nx-cyan)" strokeWidth="2" />
            <circle cx={xMid} cy={y} r="5" fill="var(--nx-emerald)" stroke="var(--nx-bg-1)" strokeWidth="1.5" />
          </g>
        );
      })}
      <text x="205" y={height - 6} fill="var(--nx-text-2)" fontSize="9" fontFamily="monospace">
        {lo.toFixed(5)}
      </text>
      <text x="498" y={height - 6} fill="var(--nx-text-2)" fontSize="9" fontFamily="monospace">
        {hi.toFixed(5)}
      </text>
    </svg>
  );
}

export function PruningCurveSvg({
  points,
}: {
  points: { n_models: number; oof_auc: number }[];
}) {
  if (points.length === 0) {
    return <p className="text-xs" style={{ color: "var(--nx-text-2)" }}>No pruning curve points available.</p>;
  }
  const minY = Math.min(...points.map((p) => p.oof_auc)) - 0.0005;
  const maxY = Math.max(...points.map((p) => p.oof_auc)) + 0.0005;
  const spanY = Math.max(1e-6, maxY - minY);
  const w = 480;
  const h = 150;
  const px = (n: number) => 44 + ((n - 1) / Math.max(1, points.length - 1)) * (w - 64);
  const py = (auc: number) => h - 24 - ((auc - minY) / spanY) * (h - 38);
  const poly = points.map((p) => `${px(p.n_models).toFixed(1)},${py(p.oof_auc).toFixed(1)}`).join(" ");
  const best = points.reduce((a, b) => (b.oof_auc > a.oof_auc ? b : a), points[0]);

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full"
      role="img"
      aria-label="2D ensemble clone-pruning curve across model counts"
    >
      <line x1="44" y1="14" x2="44" y2={h - 24} stroke="var(--nx-line)" />
      <line x1="44" y1={h - 24} x2={w - 20} y2={h - 24} stroke="var(--nx-line)" />
      {poly && <polyline fill="none" stroke="var(--nx-cyan)" strokeWidth="2" points={poly} />}
      {best && (
        <g>
          <circle cx={px(best.n_models)} cy={py(best.oof_auc)} r="4.5" fill="var(--nx-emerald)" />
          <text
            x={Math.min(w - 110, px(best.n_models) - 24)}
            y={Math.max(14, py(best.oof_auc) - 8)}
            fill="var(--nx-emerald)"
            fontSize="9"
            fontFamily="monospace"
          >
            peak n={best.n_models} ({best.oof_auc.toFixed(5)})
          </text>
        </g>
      )}
      <text x="44" y={h - 6} fill="var(--nx-text-2)" fontSize="9" fontFamily="monospace">
        1 model
      </text>
      <text x={w - 68} y={h - 6} fill="var(--nx-text-2)" fontSize="9" fontFamily="monospace">
        {points.length} models
      </text>
    </svg>
  );
}

export function CorrelationHeatmapSvg({
  names,
  matrix,
}: {
  names: string[];
  matrix: number[][];
}) {
  const k = Math.min(12, names.length);
  const cell = 20;
  const offset = 46;
  const size = offset + k * cell + 10;

  return (
    <svg
      viewBox={`0 0 ${size} ${size}`}
      className="w-full max-w-xs"
      role="img"
      aria-label="2D pairwise Spearman correlation matrix heatmap"
    >
      {names.slice(0, k).map((name, i) => (
        <g key={name}>
          <text x="4" y={offset + i * cell + 13} fill="var(--nx-text-2)" fontSize="8" fontFamily="monospace">
            {name}
          </text>
          {names.slice(0, k).map((_, j) => {
            const val = matrix[i]?.[j] ?? 0;
            const alpha = Math.max(0.12, Math.min(0.95, (val - 0.75) / 0.25));
            return (
              <rect
                key={`${i}-${j}`}
                x={offset + j * cell}
                y={offset + i * cell}
                width={cell - 2}
                height={cell - 2}
                rx="2"
                fill={`rgba(34, 211, 238, ${alpha.toFixed(2)})`}
              >
                <title>{`${names[i]} vs ${names[j]}: r=${val.toFixed(4)}`}</title>
              </rect>
            );
          })}
        </g>
      ))}
    </svg>
  );
}

export function FeatureNetwork2DSvg({
  nodes,
  edges,
}: {
  nodes: { name: string; univariate_auc: number }[];
  edges: { feature_a: string; feature_b: string; status: string; log_odds_diff: number }[];
}) {
  const topNodes = nodes.slice(0, 12);
  const pos = new Map<string, { x: number; y: number }>();
  topNodes.forEach((n, idx) => {
    const ang = (idx / topNodes.length) * Math.PI * 2 - Math.PI / 2;
    pos.set(n.name, { x: 180 + Math.cos(ang) * 112, y: 145 + Math.sin(ang) * 102 });
  });

  return (
    <svg
      viewBox="0 0 360 290"
      className="w-full max-w-md"
      role="img"
      aria-label="2D feature relationship network graph showing validated solid and exploratory dashed edges"
    >
      {edges.slice(0, 28).map((e, i) => {
        const a = pos.get(e.feature_a);
        const b = pos.get(e.feature_b);
        if (!a || !b) return null;
        const solid = e.status === "Validated";
        return (
          <line
            key={i}
            x1={a.x}
            y1={a.y}
            x2={b.x}
            y2={b.y}
            stroke={solid ? "var(--nx-emerald)" : "var(--nx-cyan)"}
            strokeDasharray={solid ? undefined : "4 3"}
            strokeOpacity={0.65}
            strokeWidth={solid ? 1.8 : 1.1}
          />
        );
      })}
      {topNodes.map((n) => {
        const p = pos.get(n.name)!;
        return (
          <g key={n.name}>
            <circle cx={p.x} cy={p.y} r="7" fill="var(--nx-bg-1)" stroke="var(--nx-violet-400)" strokeWidth="1.8">
              <title>{`${n.name}: univariate AUC=${n.univariate_auc.toFixed(4)}`}</title>
            </circle>
            <text x={p.x} y={p.y + 16} textAnchor="middle" fill="var(--nx-text-2)" fontSize="7.5" fontFamily="monospace">
              {n.name.slice(0, 12)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function TerrainDensityHeatmapSvg({
  cells,
}: {
  cells: { x: number; y: number; n: number; fraud_rate: number }[];
}) {
  const cellPx = 24;
  return (
    <svg
      viewBox="0 0 260 260"
      className="w-full max-w-xs"
      role="img"
      aria-label="2D aggregated fraud archetype density heatmap with cell counts at least 50"
    >
      {cells.map((c, idx) => {
        const alpha = Math.max(0.15, Math.min(0.95, c.fraud_rate * 3.0));
        return (
          <rect
            key={idx}
            x={10 + c.x * cellPx}
            y={10 + c.y * cellPx}
            width={cellPx - 2}
            height={cellPx - 2}
            rx="3"
            fill={`rgba(244, 63, 94, ${alpha.toFixed(2)})`}
          >
            <title>{`Cell (${c.x},${c.y}) n=${c.n} fraud_rate=${(c.fraud_rate * 100).toFixed(2)}%`}</title>
          </rect>
        );
      })}
    </svg>
  );
}

export function ReliabilityCurveSvg({
  points,
}: {
  points: { bin_mid: number; mean_pred: number; observed_rate: number }[];
}) {
  const padL = 42;
  const padB = 26;
  const w = 360;
  const h = 210;
  const px = (x: number) => padL + x * (w - padL - 18);
  const py = (y: number) => h - padB - y * (h - padB - 14);

  const poly = points
    .slice()
    .sort((a, b) => a.mean_pred - b.mean_pred)
    .map((p) => `${px(p.mean_pred).toFixed(1)},${py(p.observed_rate).toFixed(1)}`)
    .join(" ");

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full max-w-lg"
      role="img"
      aria-label="2D reliability calibration curve with ideal diagonal reference"
    >
      <line x1={padL} y1={14} x2={padL} y2={h - padB} stroke="var(--nx-line)" />
      <line x1={padL} y1={h - padB} x2={w - 18} y2={h - padB} stroke="var(--nx-line)" />
      <line
        x1={px(0)}
        y1={py(0)}
        x2={px(1)}
        y2={py(1)}
        stroke="var(--nx-text-2)"
        strokeDasharray="4 4"
        strokeWidth="1.2"
      />
      {poly && <polyline fill="none" stroke="var(--nx-cyan)" strokeWidth="2.2" points={poly} />}
      {points.map((p, i) => (
        <circle key={i} cx={px(p.mean_pred)} cy={py(p.observed_rate)} r="3.2" fill="var(--nx-emerald)">
          <title>{`Bin ${p.bin_mid.toFixed(2)}: predicted=${p.mean_pred.toFixed(4)} observed=${p.observed_rate.toFixed(4)}`}</title>
        </circle>
      ))}
      <text x={padL} y={h - 6} fill="var(--nx-text-2)" fontSize="9" fontFamily="monospace">
        0.0 Predicted
      </text>
      <text x={w - 78} y={h - 6} fill="var(--nx-text-2)" fontSize="9" fontFamily="monospace">
        1.0 Predicted
      </text>
    </svg>
  );
}

export function LogitContributionBars({
  items,
}: {
  items: { feature: string; logit: number }[];
}) {
  const maxAbs = Math.max(0.25, ...items.map((x) => Math.abs(x.logit)));
  return (
    <div className="space-y-1.5" role="list" aria-label="Additive surrogate log-odds contributions">
      {items.map((it) => {
        const pct = Math.min(100, (Math.abs(it.logit) / maxAbs) * 100);
        const positive = it.logit >= 0;
        return (
          <div key={it.feature} role="listitem" className="flex items-center gap-2 text-xs">
            <span className="w-36 shrink-0 truncate nx-mono" style={{ color: "var(--nx-text-2)" }}>
              {it.feature}
            </span>
            <div className="h-3 flex-1 overflow-hidden rounded" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div
                className="h-full rounded"
                style={{
                  width: `${pct.toFixed(1)}%`,
                  backgroundColor: positive ? "var(--nx-rose)" : "var(--nx-emerald)",
                }}
              />
            </div>
            <span
              className="w-16 shrink-0 text-right nx-mono"
              style={{ color: positive ? "var(--nx-rose)" : "var(--nx-emerald)" }}
            >
              {positive ? "+" : ""}
              {it.logit.toFixed(4)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function ShapRankingBars({
  items,
}: {
  items: { feature: string; mean_abs_shap: number; rank: number }[];
}) {
  const top = items.slice().sort((a, b) => a.rank - b.rank).slice(0, 10);
  const maxShap = Math.max(1e-4, ...top.map((x) => x.mean_abs_shap));
  return (
    <div className="space-y-1.5" role="list" aria-label="Out-of-fold TreeSHAP feature attribution ranking">
      {top.map((it) => {
        const pct = Math.min(100, (it.mean_abs_shap / maxShap) * 100);
        return (
          <div key={it.feature} role="listitem" className="flex items-center gap-2 text-xs">
            <span className="w-6 shrink-0 text-right nx-mono" style={{ color: "var(--nx-text-2)" }}>
              #{it.rank}
            </span>
            <span className="w-36 shrink-0 truncate nx-mono" style={{ color: "var(--nx-text-1)" }}>
              {it.feature}
            </span>
            <div className="h-3 flex-1 overflow-hidden rounded" style={{ backgroundColor: "var(--nx-glass)" }}>
              <div
                className="h-full rounded"
                style={{
                  width: `${pct.toFixed(1)}%`,
                  backgroundColor: "var(--nx-cyan)",
                }}
              />
            </div>
            <span className="w-16 shrink-0 text-right nx-mono" style={{ color: "var(--nx-cyan)" }}>
              {it.mean_abs_shap.toFixed(4)}
            </span>
          </div>
        );
      })}
    </div>
  );
}
