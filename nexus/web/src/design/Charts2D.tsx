export interface UncertaintyPoint {
  name: string;
  oof_auc: number;
  ci_low: number;
  ci_high: number;
  se: number;
}

export function CandidateIntervalPlot({ candidates }: { candidates: UncertaintyPoint[] }) {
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
        return (
          <g key={c.name}>
            <text x="8" y={y + 4} fill="var(--nx-text-2)" fontSize="10" fontFamily="monospace">
              {c.name}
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
        <circle key={i} cx={px(p.mean_pred)} cy={py(p.observed_rate)} r="3.2" fill="var(--nx-emerald)" />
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
