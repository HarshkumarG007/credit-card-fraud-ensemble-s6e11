import manifestJson from "../../../mock/bundle/manifest.json";
import uncertaintyJson from "../../../mock/bundle/uncertainty.json";
import modelsJson from "../../../mock/bundle/models.json";
import modelGraphJson from "../../../mock/bundle/model_graph.json";
import corrMatrixJson from "../../../mock/bundle/corr_matrix.json";
import ensembleJson from "../../../mock/bundle/ensemble.json";
import featuresJson from "../../../mock/bundle/features.json";
import codebooksJson from "../../../mock/bundle/codebooks.json";
import interactionsJson from "../../../mock/bundle/interactions.json";
import discoveriesJson from "../../../mock/bundle/discoveries.json";
import simulatorJson from "../../../mock/bundle/simulator.json";
import validityJson from "../../../mock/bundle/validity.json";
import rejectedJson from "../../../mock/bundle/rejected.json";
import operatingJson from "../../../mock/bundle/operating.json";
import scoreHistJson from "../../../mock/bundle/score_hist.json";
import archetypesJson from "../../../mock/bundle/archetypes.json";
import terrainJson from "../../../mock/bundle/terrain.json";
import calibrationJson from "../../../mock/bundle/calibration.json";
import hardSegmentsJson from "../../../mock/bundle/hard_segments.json";
import shapSummaryJson from "../../../mock/bundle/shap_summary.json";
import shiftJson from "../../../mock/bundle/shift.json";
import type { DiscoveryStatus } from "../design/tokens";

export interface MockDiscoveryRecord {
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

export interface NexusBundleData {
  overview: {
    dataset: { train_rows: number; test_rows: number; fraud_cases: number; fraud_prior: number; features: number };
    headline: { slot1_oof_auc: number; slot1_oof_prauc: number; best_single_auc: number };
    progression: { stage: string; oof_auc: number }[];
    discovery_counts: Record<DiscoveryStatus, number>;
  };
  manifest: typeof manifestJson;
  uncertainty: typeof uncertaintyJson;
  models: typeof modelsJson;
  modelGraph: typeof modelGraphJson;
  corrMatrix: typeof corrMatrixJson;
  ensemble: typeof ensembleJson;
  features: typeof featuresJson;
  codebooks: typeof codebooksJson;
  interactions: typeof interactionsJson;
  discoveries: MockDiscoveryRecord[];
  simulator: typeof simulatorJson;
  validity: typeof validityJson;
  rejected: typeof rejectedJson;
  operating: typeof operatingJson;
  scoreHist: typeof scoreHistJson;
  archetypes: typeof archetypesJson;
  terrain: typeof terrainJson;
  calibration: typeof calibrationJson;
  hardSegments: typeof hardSegmentsJson;
  shapSummary: typeof shapSummaryJson;
  shift: typeof shiftJson;
}

const mockUnc = uncertaintyJson.rows;
const mockEns = ensembleJson.strategies;

export const MOCK_BUNDLE: NexusBundleData = {
  overview: {
    dataset: {
      train_rows: 699960,
      test_rows: 299984,
      fraud_cases: 11689,
      fraud_prior: 0.0167,
      features: featuresJson.rows.length,
    },
    headline: {
      slot1_oof_auc: mockUnc[0]?.oof_auc ?? 0.949422,
      slot1_oof_prauc: 0.526712,
      best_single_auc: mockEns[mockEns.length - 1]?.oof_auc ?? 0.948878,
    },
    progression: mockEns.map((s) => ({ stage: s.name, oof_auc: s.oof_auc })),
    discovery_counts: (discoveriesJson.records as MockDiscoveryRecord[]).reduce<Record<DiscoveryStatus, number>>(
      (acc, d) => ({ ...acc, [d.status]: acc[d.status] + 1 }),
      { Validated: 0, Exploratory: 0, Rejected: 0, Inconclusive: 0 }
    ),
  },
  manifest: manifestJson,
  uncertainty: uncertaintyJson,
  models: modelsJson,
  modelGraph: modelGraphJson,
  corrMatrix: corrMatrixJson,
  ensemble: ensembleJson,
  features: featuresJson,
  codebooks: codebooksJson,
  interactions: interactionsJson,
  discoveries: discoveriesJson.records as MockDiscoveryRecord[],
  simulator: simulatorJson,
  validity: validityJson,
  rejected: rejectedJson,
  operating: operatingJson,
  scoreHist: scoreHistJson,
  archetypes: archetypesJson,
  terrain: terrainJson,
  calibration: calibrationJson,
  hardSegments: hardSegmentsJson,
  shapSummary: shapSummaryJson,
  shift: shiftJson,
};
