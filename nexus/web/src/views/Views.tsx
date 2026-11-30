import { useMemo, useState } from "react";
import { DESIGN_TOKENS, type DiscoveryStatus } from "../design/tokens";
import { CandidateIntervalPlot, LogitContributionBars, ReliabilityCurveSvg } from "../design/Charts2D";
import { DataTableToggle, SimulationBanner, StatusChip, WidgetCard } from "../design/Primitives";
import { MOCK_BUNDLE, type MockDiscoveryRecord } from "../mock/bundleLoader";

export function DesignGalleryView({
  motionMode,
  onToggleMotion,
}: {
  motionMode: "full" | "reduced";
  onToggleMotion: () => void;
}) {
  const statuses: DiscoveryStatus[] = ["Validated", "Exploratory", "Rejected", "Inconclusive"];

  return (
    <div className="space-y-6">
      <WidgetCard
        title="Design Tokens & Accessible Colour Palette"
        question="Do semantic colours and surfaces satisfy WCAG AA >= 4.5:1 contrast?"
        source="nexus/web/src/design/tokens.ts"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs" style={{ color: "var(--nx-text-2)" }}>
            Current motion mode: <strong className="nx-mono">{motionMode}</strong>
          </span>
          <button
            type="button"
            onClick={onToggleMotion}
            className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs font-medium"
            style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}
          >
            Switch Motion Mode ({motionMode === "full" ? "Enable Reduced" : "Enable Full"})
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {DESIGN_TOKENS.map((t) => (
            <div
              key={t.token}
              className="flex items-center gap-3 rounded-lg p-3"
              style={{ border: "1px solid var(--nx-line)", backgroundColor: "var(--nx-glass)" }}
            >
              <div
                className="h-10 w-10 shrink-0 rounded-md"
                style={{ backgroundColor: `var(${t.cssVar})`, border: "1px solid var(--nx-line)" }}
                aria-hidden="true"
              />
              <div className="min-w-0 text-xs">
                <div className="font-semibold nx-mono">{t.token}</div>
                <div style={{ color: "var(--nx-text-2)" }}>
                  Dark {t.hexDark} · Light {t.hexLight}
                </div>
                <div className="text-[11px]" style={{ color: "var(--nx-cyan)" }}>
                  Contrast: {t.contrastOnBg1}
                </div>
              </div>
            </div>
          ))}
        </div>
      </WidgetCard>

      <WidgetCard
        title="Epistemic Status Chips & Structural Primitives"
        question="Does every discovery state pair icon, border, and accessible text?"
        source="nexus/web/src/design/Primitives.tsx"
      >
        <div className="flex flex-wrap gap-3">
          {statuses.map((s) => (
            <StatusChip key={s} status={s} />
          ))}
        </div>
        <div className="mt-4">
          <SimulationBanner />
        </div>
      </WidgetCard>
    </div>
  );
}

export function LandingView({ onNavigate }: { onNavigate: (route: string) => void }) {
  const familySummary = ["LightGBM", "CatBoost", "XGBoost", "Spline-GAM", "TabM", "NeuralNet"];
  return (
    <div className="space-y-6">
      <WidgetCard
        title="NEXUS // Read-Only Research Portal (N1 Mock Skeleton)"
        question="What is NEXUS, and what evidence sits inside the verified bundle?"
        source="nexus/mock/bundle/manifest.json"
        evidenceNote="Reads strictly aggregate tables validated at startup (K_MIN=50, zero row identifiers)."
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="space-y-3">
            <h1 className="text-xl font-semibold" style={{ fontFamily: "var(--nx-font-display)" }}>
              Explore the evidence from 699,960 synthetic credit card transactions
            </h1>
            <p className="text-sm leading-relaxed" style={{ color: "var(--nx-text-2)" }}>
              NEXUS is a read-only scientific companion over the 45-model, six-family S6E11 ensemble
              (`0.949422` nested OOF ROC-AUC). Raw rows remain offline; only gate-verified aggregate
              tables with minimum support `n &gt;= 50` reach the interface.
            </p>
            <div className="flex flex-wrap gap-2 pt-2">
              <button
                type="button"
                onClick={() => onNavigate("/command")}
                className="nx-focus min-h-[44px] rounded-lg px-4 py-2 text-sm font-medium"
                style={{ backgroundColor: "var(--nx-cyan)", color: "#060A12" }}
              >
                Open Command Center
              </button>
              <button
                type="button"
                onClick={() => onNavigate("/design")}
                className="nx-focus min-h-[44px] rounded-lg px-4 py-2 text-sm font-medium"
                style={{ border: "1px solid var(--nx-line)" }}
              >
                Inspect Design Gallery
              </button>
            </div>
          </div>

          <div className="flex flex-col items-center justify-center rounded-xl p-4" style={{ backgroundColor: "var(--nx-glass)", border: "1px solid var(--nx-line)" }}>
            <svg viewBox="0 0 280 200" className="w-full max-w-xs" role="img" aria-label="2D SVG radial diagram of the six model families">
              <circle cx="140" cy="100" r="26" fill="none" stroke="var(--nx-cyan)" strokeWidth="2" />
              <text x="140" y="104" textAnchor="middle" fill="var(--nx-text-1)" fontSize="10" fontFamily="monospace">
                45 Models
              </text>
              {familySummary.map((fam, idx) => {
                const ang = (idx / familySummary.length) * Math.PI * 2 - Math.PI / 2;
                const x = 140 + Math.cos(ang) * 76;
                const y = 100 + Math.sin(ang) * 66;
                return (
                  <g key={fam}>
                    <line x1="140" y1="100" x2={x} y2={y} stroke="var(--nx-line)" strokeWidth="1.5" />
                    <circle cx={x} cy={y} r="14" fill="var(--nx-bg-1)" stroke="var(--nx-violet-400)" strokeWidth="1.5" />
                    <text x={x} y={y + 26} textAnchor="middle" fill="var(--nx-text-2)" fontSize="9">
                      {fam}
                    </text>
                  </g>
                );
              })}
            </svg>
            <p className="mt-2 text-[11px]" style={{ color: "var(--nx-text-2)" }}>
              2D SVG radial placeholder (3D WebGL deferred to N4-7) · Bundle `{MOCK_BUNDLE.manifest.bundle_version}`
            </p>
          </div>
        </div>
      </WidgetCard>
    </div>
  );
}

export function CommandCenterView({ onSelectDiscovery }: { onSelectDiscovery: (id: string) => void }) {
  const candidates = MOCK_BUNDLE.uncertainty.rows;
  const counts = MOCK_BUNDLE.discoveries.reduce<Record<DiscoveryStatus, number>>(
    (acc, d) => ({ ...acc, [d.status]: acc[d.status] + 1 }),
    { Validated: 0, Exploratory: 0, Rejected: 0, Inconclusive: 0 }
  );

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {candidates.map((c) => (
          <WidgetCard
            key={c.name}
            title={c.name}
            question="What is this candidate's measured OOF ROC-AUC and uncertainty?"
            source="uncertainty.json"
          >
            <div className="text-2xl font-bold nx-mono" style={{ color: "var(--nx-cyan)" }}>
              {c.oof_auc.toFixed(6)}
            </div>
            <div className="mt-1 text-xs nx-mono" style={{ color: "var(--nx-text-2)" }}>
              95% CI [{c.ci_low.toFixed(6)}, {c.ci_high.toFixed(6)}] · SE {c.se.toFixed(6)}
            </div>
          </WidgetCard>
        ))}
      </div>

      <WidgetCard
        title="Candidate Uncertainty Comparison (95% CI Whiskers)"
        question="Do Slot 1 and Slot 2 confidence intervals overlap relative to the single-model ceiling?"
        source="uncertainty.json"
      >
        <CandidateIntervalPlot candidates={candidates} />
      </WidgetCard>

      <WidgetCard
        title="Bundle Integrity & Gate Attestation"
        question="Did the served aggregate tables pass schema and privacy verification?"
        source="manifest.json"
      >
        <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Bundle Mode</div>
            <div className="font-semibold nx-mono">{MOCK_BUNDLE.manifest.is_mock ? "MOCK SYNTHETIC" : "VERIFIED"}</div>
          </div>
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Gate Status</div>
            <div className="font-semibold nx-mono" style={{ color: "var(--nx-emerald)" }}>
              {MOCK_BUNDLE.manifest.gate.passed ? `PASS v${MOCK_BUNDLE.manifest.gate.version}` : "FAIL"}
            </div>
          </div>
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Tables Verified</div>
            <div className="font-semibold nx-mono">{MOCK_BUNDLE.manifest.tables.length}</div>
          </div>
          <div className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Minimum Cell Support</div>
            <div className="font-semibold nx-mono">n &gt;= 50</div>
          </div>
        </div>
      </WidgetCard>

      <WidgetCard
        title="Discovery Registry Snapshot"
        question="How many findings sit in each epistemic tier?"
        source="discoveries.json"
      >
        <div className="mb-3 flex flex-wrap gap-2">
          {(Object.keys(counts) as DiscoveryStatus[]).map((st) => (
            <span key={st} className="inline-flex items-center gap-1.5 text-xs">
              <StatusChip status={st} />
              <strong className="nx-mono">{counts[st]}</strong>
            </span>
          ))}
        </div>

        <ul className="space-y-2">
          {MOCK_BUNDLE.discoveries.map((d) => (
            <li key={d.discovery_id}>
              <button
                type="button"
                onClick={() => onSelectDiscovery(d.discovery_id)}
                className="nx-focus flex min-h-[44px] w-full flex-wrap items-center justify-between gap-2 rounded-lg p-3 text-left text-xs"
                style={{ backgroundColor: "var(--nx-glass)", border: "1px solid var(--nx-line)" }}
              >
                <div>
                  <span className="font-bold nx-mono" style={{ color: "var(--nx-cyan)" }}>
                    {d.discovery_id} ({d.track})
                  </span>{" "}
                  <span className="font-medium">{d.title}</span>
                </div>
                <StatusChip status={d.status} />
              </button>
            </li>
          ))}
        </ul>
      </WidgetCard>
    </div>
  );
}

export function DiscoveriesView({
  selectedId,
  bookmarks,
  onSelectId,
  onToggleBookmark,
}: {
  selectedId: string | null;
  bookmarks: string[];
  onSelectId: (id: string) => void;
  onToggleBookmark: (id: string) => void;
}) {
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const filtered = MOCK_BUNDLE.discoveries.filter(
    (d) => statusFilter === "ALL" || d.status === statusFilter
  );
  const active: MockDiscoveryRecord | undefined =
    MOCK_BUNDLE.discoveries.find((d) => d.discovery_id === selectedId) ?? filtered[0];

  return (
    <div className="space-y-4">
      <WidgetCard
        title="Discovery Feed & Epistemic Evidence Trail"
        question="What was found, and how well does replication support each claim?"
        source="discoveries.json"
      >
        <div className="mb-3 flex flex-wrap gap-2">
          {["ALL", "Validated", "Exploratory", "Rejected", "Inconclusive"].map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setStatusFilter(f)}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs"
              style={{
                border: "1px solid var(--nx-line)",
                backgroundColor: statusFilter === f ? "var(--nx-glass)" : "transparent",
                color: statusFilter === f ? "var(--nx-cyan)" : "var(--nx-text-2)",
              }}
            >
              {f}
            </button>
          ))}
        </div>

        <div className="mb-3 flex flex-wrap gap-2">
          {filtered.map((item) => (
            <button
              key={item.discovery_id}
              type="button"
              onClick={() => onSelectId(item.discovery_id)}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5 text-xs nx-mono"
              style={{
                border: "1px solid var(--nx-line)",
                backgroundColor: active?.discovery_id === item.discovery_id ? "var(--nx-glass)" : "transparent",
                color: active?.discovery_id === item.discovery_id ? "var(--nx-cyan)" : "var(--nx-text-1)",
              }}
            >
              Inspect {item.discovery_id}
            </button>
          ))}
        </div>

        <DataTableToggle
          caption="Discovery records"
          columns={[
            { key: "discovery_id", label: "ID" },
            { key: "track", label: "Track" },
            { key: "status", label: "Status" },
            { key: "title", label: "Finding" },
            { key: "n", label: "Support n" },
          ]}
          rows={filtered.map((r) => ({ ...r }))}
        />
      </WidgetCard>

      {active && (
        <WidgetCard
          title={`${active.discovery_id} — ${active.title}`}
          question={active.question}
          source={`discoveries.json#${active.discovery_id}`}
          evidenceNote={active.caveat}
        >
          <div className="space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <StatusChip status={active.status} />
              <button
                type="button"
                onClick={() => onToggleBookmark(active.discovery_id)}
                className="nx-focus min-h-[44px] rounded-lg px-3 py-1.5"
                style={{ border: "1px solid var(--nx-line)", color: "var(--nx-cyan)" }}
              >
                {bookmarks.includes(active.discovery_id) ? "Bookmarked" : "Bookmark Discovery"}
              </button>
            </div>
            <p><strong>Method:</strong> {active.method}</p>
            <p className="nx-mono">
              <strong>Effect:</strong> {active.effect.value} [{active.effect.ci_low}, {active.effect.ci_high}] {active.effect.unit} ·{" "}
              <strong>BH-FDR q:</strong> {active.test.q} · <strong>Folds:</strong> {active.stability.folds_passing}/{active.stability.folds_total}
            </p>
            <p><strong>Rationale:</strong> {active.status_rationale}</p>
            <p className="rounded-lg p-2.5" style={{ backgroundColor: "var(--nx-glass)", color: "var(--nx-amber)" }}>
              <strong>Caveat:</strong> {active.caveat}
            </p>
          </div>
        </WidgetCard>
      )}
    </div>
  );
}

export function SimulatorView() {
  const controlFeatures = useMemo(
    () => Array.from(new Set(MOCK_BUNDLE.simulator.rows.map((r) => r.feature))).slice(0, 6),
    []
  );
  const [bins, setBins] = useState<Record<string, number>>(() =>
    Object.fromEntries(controlFeatures.map((f, idx) => [f, (idx + 3) % 10]))
  );

  const contributions = controlFeatures.map((feat) => {
    const binIdx = bins[feat] ?? 5;
    const match = MOCK_BUNDLE.simulator.rows.find((r) => r.feature === feat && r.bin_index === binIdx);
    return { feature: feat, logit: match?.logit ?? 0 };
  });

  const totalLogit =
    MOCK_BUNDLE.simulator.intercept + contributions.reduce((acc, c) => acc + c.logit, 0);
  const prob = 1 / (1 + Math.exp(-totalLogit));

  return (
    <div className="space-y-4">
      <SimulationBanner />

      <WidgetCard
        title="Transparent Additive Surrogate Playground (Mock Bins)"
        question="What does an additive bin-score table output for hypothetical user inputs?"
        source="simulator.json"
        evidenceNote="Raw-feature Spline-GAM only; excludes the 45-model ensemble and excludes competition rows."
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {controlFeatures.map((feat) => (
            <label key={feat} className="block text-xs">
              <span className="font-medium nx-mono">
                {feat} (bin {bins[feat]}/9)
              </span>
              <input
                type="range"
                min={0}
                max={9}
                value={bins[feat]}
                onChange={(e) => setBins((prev) => ({ ...prev, [feat]: Number(e.target.value) }))}
                className="mt-2 block min-h-[44px] w-full"
              />
            </label>
          ))}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Simulated Score</div>
            <div className="text-xl font-bold nx-mono" style={{ color: "var(--nx-amber)" }}>
              {prob.toFixed(6)}
            </div>
          </div>
          <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Surrogate OOF AUC</div>
            <div className="text-xl font-bold nx-mono">{MOCK_BUNDLE.simulator.surrogate_oof_auc.toFixed(6)}</div>
          </div>
          <div className="rounded-lg p-3" style={{ backgroundColor: "var(--nx-glass)" }}>
            <div style={{ color: "var(--nx-text-2)" }}>Required Label</div>
            <div className="text-xl font-bold nx-mono" style={{ color: "var(--nx-amber)" }}>SIMULATION</div>
          </div>
        </div>

        <div className="mt-4 rounded-lg p-3" style={{ border: "1px solid var(--nx-line)" }}>
          <h3 className="mb-2 text-xs font-semibold">Feature Log-Odds Contributions</h3>
          <LogitContributionBars items={contributions} />
        </div>
      </WidgetCard>
    </div>
  );
}

export function LabSummaryView({ route }: { route: string; bookmarks: string[] }) {
  if (route === "/lab/models") {
    return (
      <WidgetCard
        title="Models Lab (2D Table View)"
        question="How do the 45 Level-1 models distribute across the six model families?"
        source="models.json"
      >
        <DataTableToggle
          caption="Model library summary"
          columns={[
            { key: "model_id", label: "ID" },
            { key: "name", label: "Name" },
            { key: "family", label: "Family" },
            { key: "view", label: "View" },
            { key: "oof_auc", label: "OOF AUC" },
            { key: "n", label: "Support n" },
          ]}
          rows={MOCK_BUNDLE.models.rows.slice(0, 15)}
        />
      </WidgetCard>
    );
  }

  if (route === "/lab/features") {
    return (
      <WidgetCard
        title="Features & Discrete Codebooks"
        question="Which features carry strongest univariate signal and finite pool repetition?"
        source="features.json + codebooks.json"
      >
        <DataTableToggle
          caption="Feature codebook repetition"
          columns={[
            { key: "feature", label: "Feature" },
            { key: "unique_count", label: "Unique" },
            { key: "collision_rate", label: "Collision" },
            { key: "orig_overlap", label: "Orig Overlap" },
            { key: "n", label: "Support n" },
          ]}
          rows={MOCK_BUNDLE.codebooks.rows}
        />
      </WidgetCard>
    );
  }

  if (route === "/lab/operating") {
    return (
      <WidgetCard
        title="Alert Tiers & Threshold Summary"
        question="What precision and recall does each Top-K alert tier achieve?"
        source="operating.json"
      >
        <DataTableToggle
          caption="Operating alert tiers"
          columns={[
            { key: "tier", label: "Tier" },
            { key: "threshold", label: "Threshold" },
            { key: "precision", label: "Precision" },
            { key: "recall", label: "Recall" },
            { key: "f1", label: "F1" },
            { key: "n", label: "Support n" },
          ]}
          rows={MOCK_BUNDLE.operating.rows}
        />
      </WidgetCard>
    );
  }

  if (route === "/lab/validity") {
    return (
      <WidgetCard
        title="Leakage Audits & Rejected Hypotheses"
        question="What failed testing cleanly or verified zero validation leakage?"
        source="validity.json + rejected.json"
      >
        <DataTableToggle
          caption="Rejected experiments"
          columns={[
            { key: "experiment", label: "Experiment" },
            { key: "delta", label: "AUC Delta" },
            { key: "root_cause", label: "Reason" },
            { key: "n", label: "Support n" },
          ]}
          rows={MOCK_BUNDLE.rejected.rows}
        />
      </WidgetCard>
    );
  }

  if (route === "/lab/archetypes") {
    return (
      <WidgetCard
        title="Behavioural Clusters (Aggregate Only)"
        question="How stable are fraud behavioural clusters across bootstrap resamples?"
        source="archetypes.json"
      >
        <DataTableToggle
          caption="Fraud cluster aggregates"
          columns={[
            { key: "cluster", label: "Cluster" },
            { key: "n", label: "Support n" },
            { key: "fraud_rate", label: "Fraud Rate" },
            { key: "stability_ari", label: "ARI" },
          ]}
          rows={MOCK_BUNDLE.archetypes.rows}
        />
      </WidgetCard>
    );
  }

  if (route === "/lab/errors") {
    return (
      <WidgetCard
        title="Hard-Miss Segments"
        question="Where do false negatives concentrate across subgroups?"
        source="hard_segments.json"
      >
        <DataTableToggle
          caption="Hard-miss segments"
          columns={[
            { key: "segment", label: "Segment" },
            { key: "fn_rate", label: "FN Rate" },
            { key: "ci_low", label: "CI Low" },
            { key: "ci_high", label: "CI High" },
            { key: "n", label: "Support n" },
          ]}
          rows={MOCK_BUNDLE.hardSegments.rows}
        />
      </WidgetCard>
    );
  }

  if (route === "/lab/calibration") {
    const overallRows = MOCK_BUNDLE.calibration.rows.filter(
      (r) => r.model === "Slot1" && r.subgroup === "overall"
    );
    return (
      <WidgetCard
        title="Calibration Reliability Curves"
        question="How closely do predicted probabilities align with observed rates across bins?"
        source="calibration.json"
      >
        <div className="mb-3">
          <ReliabilityCurveSvg points={overallRows} />
        </div>
        <DataTableToggle
          caption="Calibration bins"
          columns={[
            { key: "model", label: "Model" },
            { key: "subgroup", label: "Subgroup" },
            { key: "bin_mid", label: "Bin" },
            { key: "mean_pred", label: "Predicted" },
            { key: "observed_rate", label: "Observed" },
            { key: "n", label: "Support n" },
          ]}
          rows={overallRows}
        />
      </WidgetCard>
    );
  }

  return (
    <WidgetCard
      title="About NEXUS Boundaries & Attributions"
      question="What is real, what is synthetic mock data, and what constraints hold?"
      source="nexus/mock/bundle/manifest.json"
    >
      <div className="space-y-2 text-xs leading-relaxed" style={{ color: "var(--nx-text-2)" }}>
        <p>
          Competition benchmark: Kaggle Playground Series S6E11 (CC BY 4.0) paired with external reference features (CC0).
          N1 prototype renders strictly from gated synthetic mock aggregates (`K_MIN = 50`).
        </p>
        <p>Every empirical claim in this benchmark reflects observational patterns inside synthetic data — association, not causation.</p>
      </div>
    </WidgetCard>
  );
}
