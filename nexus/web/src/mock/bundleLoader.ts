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
import type { DiscoveryRecord, NexusBundleData } from "../types/bundle";

export type { DiscoveryRecord, MockDiscoveryRecord, NexusBundleData } from "../types/bundle";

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
    discovery_counts: (discoveriesJson.records as DiscoveryRecord[]).reduce<Record<DiscoveryStatus, number>>(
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
  discoveries: discoveriesJson.records as DiscoveryRecord[],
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
