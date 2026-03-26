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

interface ModelWeights {
  architecture:   number[];
  activation:     string;
  output:         string;
  weights:        number[][][];
  biases:         number[][];
  scaler_mean:    number[];
  scaler_scale:   number[];
  input_dim:      number;
  output_classes: string[];
  feature_stats?: FeatureStats;
  calibration?:   Calibration;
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
function relu(x: number[]): number[] {
  return x.map(v => Math.max(0, v));
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const ez = Math.exp(-x);
    return 1 / (1 + ez);
  } else {
    const ez = Math.exp(x);
    return ez / (1 + ez);
  }
}

// ─── Matrix-vector multiply ────────────────────────────────────────────────
function linearLayer(W: number[][], b: number[], x: number[]): number[] {
  return b.map((bj, j) => {
    let sum = bj;
    for (let i = 0; i < x.length; i++) sum += (W[i]?.[j] ?? 0) * x[i];
    return sum;
  });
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
export function runInference(rawFeatures: Float32Array): InferenceResult {
  if (rawFeatures.length !== model.input_dim)
    throw new Error(
      `Feature dimension mismatch: expected ${model.input_dim}, got ${rawFeatures.length}`
    );

  // Save raw features BEFORE normalization for explanation generation
  const rawCopy = new Float32Array(rawFeatures);

  // 1. Standardize (z-score with training scaler)
  const feat = Array.from(rawFeatures).map(
    (v, i) => (v - model.scaler_mean[i]) / (model.scaler_scale[i] + 1e-9)
  );

  // 2. MLP forward pass
  let x = feat;
  const nLayers = model.weights.length;
  for (let i = 0; i < nLayers; i++) {
    x = linearLayer(model.weights[i], model.biases[i], x);
    if (i < nLayers - 1) x = relu(x);
  }

  // 3. Output: single logit → sigmoid probability
  const p_fake = sigmoid(x[0]);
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
  const reason = generateReasons(rawCopy, p_fake);

  return { label, p_fake, p_real, confidence, riskLevel, reason };
}

// ─── Model metadata ────────────────────────────────────────────────────────
export function getModelInfo() {
  return {
    architecture:  model.architecture,
    inputDim:      model.input_dim,
    outputClasses: model.output_classes,
    activation:    model.activation,
    calibration,
    hasFeatureStats: featureStats !== null && featureStats.names.length > 0,
  };
}
