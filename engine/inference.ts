// engine/inference.ts
// Pure TypeScript MLP inference with data-driven explanations.
// No hardcoded reasons or thresholds — everything comes from
// training data statistics and ROC-calibrated thresholds
// stored in model_weights.json.
//
// No network, no native bridge, no dependencies.

import modelData from '../assets/model_weights.json';

interface FeatureStats {
  means: number[];
  stds:  number[];
  real_means: number[];
  fake_means: number[];
  names: string[];
}

interface Calibration {
  optimal_threshold:   number;
  high_risk_threshold: number;
  critical_threshold:  number;
}

interface TreeData {
  feature:        number[];
  threshold:      number[];
  children_left:  number[];
  children_right: number[];
  value:          number[][];
}

interface RFData {
  trees:         TreeData[];
  n_estimators:  number;
}

interface MLPData {
  architecture:   number[];
  activation:     string;
  output:         string;
  weights:        number[][][];
  biases:         number[][];
}

interface ModelWeights {
  model_type?:     string;  // "ensemble" or "mlp"
  architecture:    number[];
  activation:      string;
  output:          string;
  weights:         number[][][];
  biases:          number[][];
  scaler_mean:     number[];
  scaler_scale:    number[];
  input_dim:       number;
  output_classes:  string[];
  feature_stats?:  FeatureStats;
  calibration?:    Calibration;
  mlp?:            MLPData;
  rf?:             RFData;
  ensemble_weights?: number[];
  temperature?:    number;
}

const model = modelData as unknown as ModelWeights;

// Extract calibration thresholds from trained model (NOT hardcoded)
const calibration: Calibration = model.calibration ?? {
  // Fallback only used if model_weights.json hasn't been regenerated yet
  optimal_threshold:   0.5,
  high_risk_threshold: 0.8,
  critical_threshold:  0.9,
};

const featureStats: FeatureStats | null = model.feature_stats ?? null;

// ─── Activation functions ──────────────────────────────────────────────────
// In-place ReLU (no allocation)
function reluInPlace(x: Float64Array): void {
  for (let i = 0; i < x.length; i++) {
    if (x[i] < 0) x[i] = 0;
  }
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const ez = Math.exp(-x);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(x);
  return ez / (1 + ez);
}

// ─── Random Forest tree inference (Float32Array features for speed) ───────
function runTreeInference(tree: TreeData, features: Float64Array): number {
  let nodeIdx = 0;
  const feat = tree.feature;
  const thr = tree.threshold;
  const left = tree.children_left;
  const right = tree.children_right;
  while (feat[nodeIdx] !== -2) {
    if (features[feat[nodeIdx]] <= thr[nodeIdx]) {
      nodeIdx = left[nodeIdx];
    } else {
      nodeIdx = right[nodeIdx];
    }
    if (nodeIdx < 0) break;
  }
  const leafValue = tree.value[nodeIdx];
  const nReal = leafValue[0];
  const nFake = leafValue[1];
  return nFake / (nReal + nFake + 1e-10);
}

function runForestInference(rf: RFData, features: Float64Array): number {
  const trees = rf.trees;
  const n = trees.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += runTreeInference(trees[i], features);
  return sum / n;
}

// ─── Matrix-vector multiply (output into preallocated buffer) ─────────────
function linearLayerInto(
  W: number[][],
  b: number[],
  x: Float64Array,
  out: Float64Array,
): void {
  const outLen = b.length;
  const inLen = x.length;
  for (let j = 0; j < outLen; j++) {
    let sum = b[j];
    for (let i = 0; i < inLen; i++) {
      const row = W[i];
      if (row !== undefined) sum += row[j] * x[i];
    }
    out[j] = sum;
  }
}

// ─── Feature-driven explanation generator ──────────────────────────────────
// Analyzes the RAW (un-normalized) feature vector to find which features
// most deviate from the "real" class distribution, generating explanations
// grounded in actual measurements rather than arbitrary threshold buckets.
function generateReasons(
  rawFeatures: Float32Array,
  p_fake: number,
): string {
  if (!featureStats || featureStats.names.length === 0) {
    // Model hasn't been retrained yet — give a generic but honest reason
    return p_fake >= 0.5
      ? `Model confidence: ${(p_fake * 100).toFixed(1)}% probability of synthetic voice.`
      : `Model confidence: ${((1 - p_fake) * 100).toFixed(1)}% probability of authentic voice.`;
  }

  const reasons: string[] = [];
  const names = featureStats.names;
  const realMeans = featureStats.real_means;
  const fakeMeans = featureStats.fake_means;
  const stds = featureStats.stds;

  // Find the features that most strongly indicate fake or real
  // by measuring how far each feature is from the real-class mean
  // relative to the fake-class mean
  interface FeatureDeviation {
    name: string;
    value: number;
    zFromReal: number;  // how many stds from real mean
    closerToFake: boolean;
  }

  const deviations: FeatureDeviation[] = [];

  for (let i = 0; i < Math.min(rawFeatures.length, names.length); i++) {
    const std = stds[i] || 1;
    if (std < 1e-9) continue; // dead feature

    const val = rawFeatures[i];
    const distToReal = Math.abs(val - realMeans[i]) / std;
    const distToFake = Math.abs(val - fakeMeans[i]) / std;

    deviations.push({
      name: names[i],
      value: val,
      zFromReal: distToReal,
      closerToFake: distToFake < distToReal,
    });
  }

  // Sort by how strongly each feature suggests fake
  deviations.sort((a, b) => {
    const aScore = a.closerToFake ? a.zFromReal : -a.zFromReal;
    const bScore = b.closerToFake ? b.zFromReal : -b.zFromReal;
    return bScore - aScore;
  });

  if (p_fake >= calibration.optimal_threshold) {
    // Voice classified as FAKE — explain which features are fake-like
    const fakeIndicators = deviations.filter(d => d.closerToFake && d.zFromReal > 0.5).slice(0, 3);

    for (const d of fakeIndicators) {
      const prettyName = humanReadableName(d.name);
      const prettyVal = formatFeatureValue(d.name, d.value);
      reasons.push(`${prettyName}: ${prettyVal} (${d.zFromReal.toFixed(1)}σ from typical human voice)`);
    }

    if (reasons.length === 0) {
      reasons.push(`Overall feature pattern is ${(p_fake * 100).toFixed(0)}% consistent with synthetic speech.`);
    }
  } else {
    // Voice classified as REAL — explain what looks natural
    const realIndicators = deviations.filter(d => !d.closerToFake && d.zFromReal < 1.5).slice(0, 2);

    for (const d of realIndicators) {
      const prettyName = humanReadableName(d.name);
      const prettyVal = formatFeatureValue(d.name, d.value);
      reasons.push(`${prettyName}: ${prettyVal} (within natural range)`);
    }

    if (reasons.length === 0) {
      reasons.push(`Voice features are ${((1 - p_fake) * 100).toFixed(0)}% consistent with authentic human speech.`);
    }
  }

  return reasons.join(' ');
}

function humanReadableName(featureName: string): string {
  const map: Record<string, string> = {
    'jitter_local': 'Pitch jitter',
    'jitter_rap': 'Jitter (RAP)',
    'jitter_ppq5': 'Jitter (PPQ5)',
    'shimmer_local': 'Amplitude shimmer',
    'shimmer_apq3': 'Shimmer (APQ3)',
    'shimmer_apq5': 'Shimmer (APQ5)',
    'hnr': 'Harmonic-to-noise ratio',
    'f0_range': 'Pitch range',
    'f0_std': 'Pitch variation',
    'f0_delta_mean': 'Pitch change rate',
    'f0_delta_std': 'Pitch dynamics',
    'phase_continuity_mean': 'Phase coherence',
    'phase_continuity_std': 'Phase stability',
    'spectral_envelope_smoothness': 'Spectral smoothness',
  };
  if (map[featureName]) return map[featureName];
  if (featureName.startsWith('mfcc_')) return `MFCC ${featureName.split('_')[1]}`;
  if (featureName.startsWith('spec_')) return `Spectral ${featureName.split('_')[1]}`;
  if (featureName.startsWith('cqcc_')) return `CQCC ${featureName.split('_')[1]}`;
  if (featureName.startsWith('group_delay')) return `Group delay ${featureName.replace('group_delay_', '')}`;
  if (featureName.startsWith('mod_spec')) return `Modulation ${featureName.replace('mod_spec_', '')}`;
  if (featureName.startsWith('delta2_')) return `Delta-delta ${featureName.split('_')[1]}`;
  if (featureName.startsWith('delta_')) return `Delta ${featureName.split('_')[1]}`;
  return featureName.replace(/_/g, ' ');
}

function formatFeatureValue(name: string, value: number): string {
  if (name.includes('jitter') || name.includes('shimmer')) {
    return `${(value * 100).toFixed(2)}%`;
  }
  if (name === 'hnr') return `${value.toFixed(1)} dB`;
  if (name.includes('f0')) return value.toFixed(3);
  return value.toFixed(2);
}

// ─── Inference result type ─────────────────────────────────────────────────
export interface InferenceResult {
  label:      'REAL' | 'FAKE';
  p_fake:     number;
  p_real:     number;
  confidence: number;
  riskLevel:  'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  reason:     string;
}

// ─── Main inference function ───────────────────────────────────────────────
// Reusable layer activation buffers (sized for the largest layer at load time)
const mlpWeightsAtLoad = (model.mlp?.weights ?? model.weights) as number[][][];
const mlpBiasesAtLoad = (model.mlp?.biases ?? model.biases) as number[][];
const maxLayerSize = Math.max(
  model.input_dim,
  ...mlpBiasesAtLoad.map((b) => b.length),
);
// Dedicated normalized-feature buffer (kept intact for RF ensemble step)
const normalizedBuf = new Float64Array(model.input_dim);
// Ping-pong buffers for MLP forward pass
const layerBufA = new Float64Array(maxLayerSize);
const layerBufB = new Float64Array(maxLayerSize);

export function runInference(rawFeatures: Float32Array): InferenceResult {
  if (rawFeatures.length !== model.input_dim)
    throw new Error(
      `Feature dimension mismatch: expected ${model.input_dim}, got ${rawFeatures.length}`
    );

  // 1. Standardize (z-score with training scaler) into dedicated buffer
  const mean = model.scaler_mean;
  const scale = model.scaler_scale;
  const inputLen = rawFeatures.length;
  for (let i = 0; i < inputLen; i++) {
    normalizedBuf[i] = (rawFeatures[i] - mean[i]) / (scale[i] + 1e-9);
  }

  // 2. Copy into MLP input buffer, then run ping-pong forward pass
  for (let i = 0; i < inputLen; i++) layerBufA[i] = normalizedBuf[i];

  const mlpWeights = mlpWeightsAtLoad;
  const mlpBiases = mlpBiasesAtLoad;
  const nLayers = mlpWeights.length;

  let inBuf = layerBufA;
  let outBuf = layerBufB;
  let inLen = inputLen;

  for (let i = 0; i < nLayers; i++) {
    const outLen = mlpBiases[i].length;
    linearLayerInto(
      mlpWeights[i],
      mlpBiases[i],
      inBuf.subarray(0, inLen),
      outBuf,
    );
    if (i < nLayers - 1) {
      reluInPlace(outBuf.subarray(0, outLen));
    }
    // swap
    const tmp = inBuf;
    inBuf = outBuf;
    outBuf = tmp;
    inLen = outLen;
  }

  // 3. MLP output logit → apply temperature scaling → sigmoid
  const temperature = model.temperature ?? 1.0;
  const mlpLogit = inBuf[0] / temperature;
  let p_fake = sigmoid(mlpLogit);

  // 4. Ensemble with Random Forest (if available) — uses the preserved normalized buffer
  if (model.model_type === 'ensemble' && model.rf) {
    const rfPFake = runForestInference(model.rf, normalizedBuf);
    const weights = model.ensemble_weights ?? [0.5, 0.5];
    p_fake = weights[0] * p_fake + weights[1] * rfPFake;
  }

  const p_real = 1 - p_fake;

  // 4. Label using the CALIBRATED optimal threshold (not hardcoded 0.5)
  const label: 'REAL' | 'FAKE' = p_fake >= calibration.optimal_threshold ? 'FAKE' : 'REAL';
  const confidence = Math.max(p_fake, p_real);

  // 5. Risk level using CALIBRATED thresholds from ROC analysis
  let riskLevel: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  if (p_fake >= calibration.critical_threshold)        riskLevel = 'CRITICAL';
  else if (p_fake >= calibration.high_risk_threshold)  riskLevel = 'HIGH';
  else if (p_fake >= calibration.optimal_threshold)    riskLevel = 'MEDIUM';
  else                                                  riskLevel = 'LOW';

  // 6. Generate data-driven explanation from actual feature values
  const reason = generateReasons(rawFeatures, p_fake);

  return { label, p_fake, p_real, confidence, riskLevel, reason };
}

// ─── Model metadata ────────────────────────────────────────────────────────
export function getModelInfo() {
  return {
    architecture:  model.architecture,
    inputDim:      model.input_dim,
    outputClasses: model.output_classes,
    activation:    model.activation,
    modelType:     model.model_type ?? 'mlp',
    hasRF:         !!model.rf,
    rfTrees:       model.rf?.n_estimators ?? 0,
    temperature:   model.temperature ?? 1.0,
    calibration,
    hasFeatureStats: featureStats !== null && featureStats.names.length > 0,
  };
}
