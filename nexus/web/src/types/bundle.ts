import type { DiscoveryStatus } from "../design/tokens";

export type DataStatus =
  | "REAL"
  | "DERIVED"
  | "SIMULATED"
  | "DEMO"
  | "UNAVAILABLE"
  | "STALE";

export type BundleSectionKey =
  | "manifest"
  | "overview"
  | "uncertainty"
  | "models"
  | "modelGraph"
  | "corrMatrix"
  | "ensemble"
  | "features"
  | "interactions"
  | "codebooks"
  | "discoveries"
  | "simulator"
  | "validity"
  | "rejected"
  | "operating"
  | "scoreHist"
  | "archetypes"
  | "terrain"
  | "hardSegments"
  | "calibration"
  | "shapSummary"
  | "shift";

export interface DiscoveryRecord {
  discovery_id: string;
  id?: string;
  track: string;
  title: string;
  question: string;
  hypothesis_ref: string;
  method: string;
  n: number;
  effect: { value: number; ci_low: number; ci_high: number; unit: string };
  test: { statistic: number; p: number; q: number; family: string };
  replication: { split: string; direction_match: boolean; effect_ratio: number | null };
  stability: { folds_passing: number; folds_total: number };
  status: DiscoveryStatus;
  status_rationale: string;
  caveat: string;
}

export type MockDiscoveryRecord = DiscoveryRecord;

export interface BundleTableMeta {
  name: string;
  path: string;
  kind: string;
  rows: number;
  sha256: string;
  k_min: number;
}

export interface BundleManifest {
  bundle_version: string;
  is_mock: boolean;
  generated_at: string;
  git_commit: string;
  input_hashes: {
    train_csv: string;
    test_csv: string;
    external_csv: string;
  };
  tables: BundleTableMeta[];
  discoveries: { id: string; status: string }[];
  gate: {
    passed: boolean;
    version: string;
    checks: string[];
  };
}

export interface OverviewData {
  dataset: {
    train_rows: number;
    test_rows: number;
    fraud_cases: number;
    fraud_prior: number;
    features: number;
  };
  headline: {
    slot1_oof_auc: number;
    slot1_oof_prauc: number;
    best_single_auc: number;
  };
  progression: { stage: string; oof_auc: number }[];
  discovery_counts: Record<DiscoveryStatus, number>;
}

export interface UncertaintyRow {
  name: string;
  oof_auc: number;
  ci_low: number;
  ci_high: number;
  se: number;
  n: number;
}

export interface ModelRow {
  model_id: string;
  name: string;
  family: string;
  view: string;
  oof_auc: number;
  n: number;
}

export interface ModelGraphNode {
  model_id: string;
  family: string;
  oof_auc: number;
  name?: string;
  view?: string;
  n?: number;
}

export interface ModelGraphEdge {
  source: string;
  target: string;
  correlation: number;
  n?: number;
}

export interface FeatureRow {
  name: string;
  type?: string;
  type_?: string;
  univariate_auc: number;
  n: number;
}

export interface FeatureInteractionEdge {
  feature_a: string;
  feature_b: string;
  log_odds_diff: number;
  interaction_or?: number;
  q?: number;
  status: string;
  n?: number;
}

export interface CodebookRow {
  feature: string;
  unique_count: number;
  collision_rate: number;
  orig_overlap: number;
  n: number;
}

export interface SimulatorBinRow {
  feature: string;
  bin_index: number;
  bin_low: number;
  bin_high: number;
  logit: number;
  n: number;
}

export interface ShapSummaryRow {
  rank: number;
  feature: string;
  mean_abs_shap: number;
  std_abs_shap?: number;
  n: number;
}

export interface ShiftRow {
  comparison: string;
  adversarial_auc: number;
  label: string;
  n: number;
}

export interface ArchetypeRow {
  cluster: number;
  fraud_rate: number;
  stability_ari: number;
  n: number;
}

export interface TerrainCellRow {
  x: number;
  y: number;
  density?: number;
  fraud_rate: number;
  n: number;
}

export interface HardSegmentRow {
  segment: string;
  fn_rate: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface CalibrationPointRow {
  model: string;
  subgroup: string;
  bin_mid: number;
  mean_pred: number;
  observed_rate: number;
  n: number;
}

export interface OperatingTierRow {
  tier: string;
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  n: number;
}

export interface ScoreHistRow {
  class: string;
  bin_low: number;
  bin_high: number;
  count: number;
}

export interface ValidityAuditRow {
  check: string;
  value: number | string;
  status: string;
  note: string;
  n: number;
}

export interface RejectedExperimentRow {
  experiment: string;
  delta: number;
  root_cause: string;
  n: number;
}

export interface NexusBundleData {
  overview: OverviewData;
  manifest: BundleManifest;
  uncertainty: { rows: UncertaintyRow[] };
  models: { rows: ModelRow[] };
  modelGraph: { nodes: ModelGraphNode[]; edges: ModelGraphEdge[] };
  corrMatrix: { model_names: string[]; matrix: number[][] };
  ensemble: {
    strategies: { name: string; oof_auc: number; n_models?: number; logloss?: number; pr_auc?: number; n?: number }[];
    pruning_curve: { n_models: number; oof_auc: number; models_kept?: number; n?: number }[];
  };
  features: { rows: FeatureRow[] };
  codebooks: { rows: CodebookRow[] };
  interactions: { rows: FeatureInteractionEdge[] };
  discoveries: DiscoveryRecord[];
  simulator: {
    model?: string;
    model_description?: string;
    surrogate_oof_auc: number;
    intercept: number;
    rows: SimulatorBinRow[];
  };
  validity: { rows: ValidityAuditRow[] };
  rejected: { rows: RejectedExperimentRow[] };
  operating: { rows: OperatingTierRow[] };
  scoreHist: { rows: ScoreHistRow[] };
  archetypes: { rows: ArchetypeRow[] };
  terrain: { rows: TerrainCellRow[] };
  calibration: { rows: CalibrationPointRow[] };
  hardSegments: { rows: HardSegmentRow[] };
  shapSummary: { rows: ShapSummaryRow[] };
  shift: { rows: ShiftRow[] };
}

export interface PartialNexusBundle {
  overview: OverviewData | null;
  manifest: BundleManifest | null;
  uncertainty: { rows: UncertaintyRow[] } | null;
  models: { rows: ModelRow[] } | null;
  modelGraph: { nodes: ModelGraphNode[]; edges: ModelGraphEdge[] } | null;
  corrMatrix: { model_names: string[]; matrix: number[][] } | null;
  ensemble: NexusBundleData["ensemble"] | null;
  features: { rows: FeatureRow[] } | null;
  codebooks: { rows: CodebookRow[] } | null;
  interactions: { rows: FeatureInteractionEdge[] } | null;
  discoveries: DiscoveryRecord[] | null;
  simulator: NexusBundleData["simulator"] | null;
  validity: { rows: ValidityAuditRow[] } | null;
  rejected: { rows: RejectedExperimentRow[] } | null;
  operating: { rows: OperatingTierRow[] } | null;
  scoreHist: { rows: ScoreHistRow[] } | null;
  archetypes: { rows: ArchetypeRow[] } | null;
  terrain: { rows: TerrainCellRow[] } | null;
  calibration: { rows: CalibrationPointRow[] } | null;
  hardSegments: { rows: HardSegmentRow[] } | null;
  shapSummary: { rows: ShapSummaryRow[] } | null;
  shift: { rows: ShiftRow[] } | null;
}

export type SectionErrorMap = Partial<Record<BundleSectionKey, string>>;
export type SectionStatusMap = Partial<Record<BundleSectionKey, DataStatus>>;
