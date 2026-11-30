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

export const MOCK_BUNDLE = {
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
