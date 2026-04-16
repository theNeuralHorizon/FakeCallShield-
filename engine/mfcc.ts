// engine/mfcc.ts
// Pure TypeScript feature extraction for voice authenticity detection.
// Mirrors the Python features.py exactly — same features, same order.
//
// Feature groups:
//   1. MFCC (13) + Delta (13) + Delta-Delta (13) → mean+std = 78
//   2. Spectral (6) → mean+std = 12
//   3. Jitter (3), Shimmer (3), HNR (1), F0 stats (4), Phase (2), Smoothness (1) = 14
//   Total: 78 + 12 + 14 = 104 features
//
// No native bridge, no network — runs entirely on-device.

const SAMPLE_RATE  = 16000;
const N_MFCC       = 13;
const N_MELS       = 40;
const N_FFT        = 512;
const HOP_LENGTH   = 160;
const WIN_LENGTH   = 400;
const F_MIN        = 20.0;
const F_MAX        = 8000.0;
const PRE_EMPH     = 0.97;

// ── Precomputed constants (computed once at module load) ───────────────────
// Hamming window — same for all frames across all functions
const HAMMING_WINDOW: Float64Array = (() => {
  const w = new Float64Array(WIN_LENGTH);
  for (let i = 0; i < WIN_LENGTH; i++) {
    w[i] = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (WIN_LENGTH - 1));
  }
  return w;
})();

// FFT bin frequencies
const FFT_FREQS: Float64Array = (() => {
  const f = new Float64Array(N_FFT / 2 + 1);
  for (let k = 0; k <= N_FFT / 2; k++) f[k] = k * SAMPLE_RATE / N_FFT;
  return f;
})();

// ── Sparse representation for filterbanks ──────────────────────────────────
// Each filter is stored as parallel arrays of (bin index, weight) pairs
// to skip zero contributions during the dot product.
interface SparseFilter {
  indices: Int32Array;
  weights: Float64Array;
}

function buildSparseFilterbank(dense: number[][]): SparseFilter[] {
  return dense.map(row => {
    const indices: number[] = [];
    const weights: number[] = [];
    for (let k = 0; k < row.length; k++) {
      if (row[k] > 1e-10) {
        indices.push(k);
        weights.push(row[k]);
      }
    }
    return {
      indices: Int32Array.from(indices),
      weights: Float64Array.from(weights),
    };
  });
}

// Apply a sparse filterbank to a power spectrum.
function applySparseFilterbank(
  fbank: SparseFilter[],
  power: Float64Array,
): Float64Array {
  const out = new Float64Array(fbank.length);
  for (let m = 0; m < fbank.length; m++) {
    const { indices, weights } = fbank[m];
    let sum = 0;
    for (let i = 0; i < indices.length; i++) {
      sum += weights[i] * power[indices[i]];
    }
    out[m] = sum;
  }
  return out;
}

// ── Precomputed Mel filterbank (sparse) ────────────────────────────────────
const MEL_FILTERBANK_SPARSE: SparseFilter[] = (() => {
  // Inline mel filterbank construction (avoids forward reference)
  const melMin = 2595.0 * Math.log10(1.0 + F_MIN / 700.0);
  const melMax = 2595.0 * Math.log10(1.0 + F_MAX / 700.0);
  const melPts = Array.from({length: N_MELS + 2},
    (_, i) => melMin + i * (melMax - melMin) / (N_MELS + 1));
  const hzPts = melPts.map(mel => 700.0 * (Math.pow(10, mel / 2595.0) - 1.0));
  const binPts = hzPts.map(hz => Math.floor((N_FFT + 1) * hz / SAMPLE_RATE));
  const bins = N_FFT / 2 + 1;
  const dense = Array.from({length: N_MELS}, () => new Array(bins).fill(0));
  for (let m = 1; m <= N_MELS; m++) {
    const lo = binPts[m - 1], center = binPts[m], hi = binPts[m + 1];
    for (let k = lo; k < center; k++)
      if (center !== lo) dense[m - 1][k] = (k - lo) / (center - lo);
    for (let k = center; k < hi; k++)
      if (hi !== center) dense[m - 1][k] = (hi - k) / (hi - center);
  }
  return buildSparseFilterbank(dense);
})();

// ── Precomputed CQCC filterbank (sparse) ───────────────────────────────────
const CQCC_N_BINS_PER_OCTAVE = 12;
const CQCC_F_MIN = 15.0;
const CQCC_FILTERBANK_SPARSE: SparseFilter[] = (() => {
  const nOctaves = Math.floor(Math.log2(SAMPLE_RATE / 2 / CQCC_F_MIN));
  const nBinsRaw = nOctaves * CQCC_N_BINS_PER_OCTAVE;

  const cqFreqs: number[] = [];
  for (let b = 0; b < nBinsRaw; b++) {
    const f = CQCC_F_MIN * Math.pow(2, b / CQCC_N_BINS_PER_OCTAVE);
    if (f >= SAMPLE_RATE / 2) break;
    cqFreqs.push(f);
  }

  const q = 1.0 / (Math.pow(2, 1.0 / CQCC_N_BINS_PER_OCTAVE) - 1.0);
  const dense = cqFreqs.map(center => {
    const bw = center / q;
    const low = center - bw / 2;
    const high = center + bw / 2;
    const row = new Array(N_FFT / 2 + 1).fill(0);
    for (let k = 0; k < FFT_FREQS.length; k++) {
      const f = FFT_FREQS[k];
      if (f >= low && f <= center) {
        row[k] = (f - low) / (center - low + 1e-10);
      } else if (f > center && f <= high) {
        row[k] = (high - f) / (high - center + 1e-10);
      }
    }
    return row;
  });
  return buildSparseFilterbank(dense);
})();

const CQCC_N_BINS = CQCC_FILTERBANK_SPARSE.length;

// ── Precomputed DCT matrix builder (cached per size) ───────────────────────
const DCT_CACHE = new Map<number, Float64Array[]>();

function getDctMatrix(N: number): Float64Array[] {
  const cached = DCT_CACHE.get(N);
  if (cached) return cached;
  const matrix: Float64Array[] = new Array(N);
  const norm0 = Math.sqrt(2 / N) / Math.sqrt(2);
  const norm = Math.sqrt(2 / N);
  for (let k = 0; k < N; k++) {
    const row = new Float64Array(N);
    const scale = k === 0 ? norm0 : norm;
    for (let n = 0; n < N; n++) {
      row[n] = scale * Math.cos(Math.PI * k * (2 * n + 1) / (2 * N));
    }
    matrix[k] = row;
  }
  DCT_CACHE.set(N, matrix);
  return matrix;
}

// Precompute for the sizes we use repeatedly
getDctMatrix(N_MELS);
getDctMatrix(CQCC_N_BINS);

function dct2Fast(x: number[] | Float64Array, nOut?: number): number[] {
  const N = x.length;
  const matrix = getDctMatrix(N);
  const limit = nOut ?? N;
  const out = new Array(limit);
  for (let k = 0; k < limit; k++) {
    const row = matrix[k];
    let sum = 0;
    for (let n = 0; n < N; n++) sum += x[n] * row[n];
    out[k] = sum;
  }
  return out;
}

// ── Hz ↔ Mel ───────────────────────────────────────────────────────────────
function hzToMel(hz: number): number {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}
function melToHz(mel: number): number {
  return 700.0 * (Math.pow(10, mel / 2595.0) - 1.0);
}

// ── Mel filterbank ─────────────────────────────────────────────────────────
function melFilterbank(nMels: number, nFft: number, sr: number,
                       fMin: number, fMax: number): number[][] {
  const melMin = hzToMel(fMin);
  const melMax = hzToMel(fMax);
  const melPts = Array.from({length: nMels + 2},
    (_, i) => melMin + i * (melMax - melMin) / (nMels + 1));
  const hzPts = melPts.map(melToHz);
  const binPts = hzPts.map(hz => Math.floor((nFft + 1) * hz / sr));
  const bins = nFft / 2 + 1;
  const fbank = Array.from({length: nMels}, () => new Array(bins).fill(0));
  for (let m = 1; m <= nMels; m++) {
    const lo = binPts[m - 1], center = binPts[m], hi = binPts[m + 1];
    for (let k = lo; k < center; k++)
      if (center !== lo) fbank[m-1][k] = (k - lo) / (center - lo);
    for (let k = center; k < hi; k++)
      if (hi !== center) fbank[m-1][k] = (hi - k) / (hi - center);
  }
  return fbank;
}

// ── Pre-emphasis (with 1-shot cache so we only apply the filter once per scan) ─
function preEmphasis(signal: Float32Array, coeff = PRE_EMPH): Float32Array {
  const out = new Float32Array(signal.length);
  out[0] = signal[0];
  for (let i = 1; i < signal.length; i++)
    out[i] = signal[i] - coeff * signal[i - 1];
  return out;
}

// Identity-based pre-emphasis cache: if the same Float32Array instance is passed
// multiple times in a single feature-extraction pass, we reuse the cached result.
// Reset by calling `resetPreEmphasisCache()` at the top of extractFeatureVector.
let _preEmphInput: Float32Array | null = null;
let _preEmphOutput: Float32Array | null = null;

function preEmphasisCached(signal: Float32Array): Float32Array {
  if (_preEmphInput === signal && _preEmphOutput !== null) return _preEmphOutput;
  _preEmphInput = signal;
  _preEmphOutput = preEmphasis(signal);
  return _preEmphOutput;
}

function resetPreEmphasisCache(): void {
  _preEmphInput = null;
  _preEmphOutput = null;
}

// ── FFT (Cooley-Tukey) ────────────────────────────────────────────────────
function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const [wRe, wIm] = [Math.cos(ang), Math.sin(ang)];
    for (let i = 0; i < n; i += len) {
      let [uRe, uIm] = [1.0, 0.0];
      for (let j = 0; j < len / 2; j++) {
        const [vRe, vIm] = [
          re[i+j+len/2]*uRe - im[i+j+len/2]*uIm,
          re[i+j+len/2]*uIm + im[i+j+len/2]*uRe
        ];
        re[i+j+len/2] = re[i+j]-vRe; im[i+j+len/2] = im[i+j]-vIm;
        re[i+j] += vRe; im[i+j] += vIm;
        [uRe, uIm] = [uRe*wRe - uIm*wIm, uRe*wIm + uIm*wRe];
      }
    }
  }
}

// ── DCT-II ─────────────────────────────────────────────────────────────────
function dct2(x: number[]): number[] {
  const N = x.length;
  return Array.from({length: N}, (_, k) => {
    let sum = 0;
    for (let n = 0; n < N; n++)
      sum += x[n] * Math.cos(Math.PI * k * (2*n + 1) / (2*N));
    return sum * Math.sqrt(2 / N) * (k === 0 ? 1 / Math.sqrt(2) : 1);
  });
}

// ── Delta features (no padded-array allocation, uses clamped indices) ──────
function computeDelta(feat: number[][], width = 2): number[][] {
  const T = feat.length;
  const D = feat[0].length;
  const delta: number[][] = new Array(T);
  // denom = 2 * sum(n^2 for n in 1..width)
  let denom = 0;
  for (let n = 1; n <= width; n++) denom += n * n;
  denom = 2 * denom + 1e-9;

  for (let t = 0; t < T; t++) {
    const row = new Array(D);
    for (let d = 0; d < D; d++) {
      let s = 0;
      for (let n = 1; n <= width; n++) {
        const iPlus  = t + n < T ? t + n : T - 1;
        const iMinus = t - n >= 0 ? t - n : 0;
        s += n * (feat[iPlus][d] - feat[iMinus][d]);
      }
      row[d] = s / denom;
    }
    delta[t] = row;
  }
  return delta;
}

// ── MFCC extractor (optimized: precomputed window, sparse filterbank, cached DCT) ──
export function extractMFCC(signal: Float32Array): number[][] {
  const sig = preEmphasisCached(signal);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const mfccs: number[][] = new Array(nFrames);

  // Reusable buffers (avoid per-frame allocation)
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float64Array(N_FFT / 2 + 1);
  const logMel = new Float64Array(N_MELS);

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < WIN_LENGTH && start + i < sig.length; i++) {
      re[i] = sig[start + i] * HAMMING_WINDOW[i];
    }
    fft(re, im);
    for (let k = 0; k <= N_FFT / 2; k++) {
      power[k] = (re[k] * re[k] + im[k] * im[k]) / N_FFT;
    }
    const melE = applySparseFilterbank(MEL_FILTERBANK_SPARSE, power);
    for (let m = 0; m < N_MELS; m++) {
      logMel[m] = Math.log(Math.max(melE[m], 1e-10));
    }
    mfccs[fr] = dct2Fast(logMel, N_MFCC);
  }
  return mfccs;
}

// ── Spectral features (optimized) ─────────────────────────────────────────
export function extractSpectral(signal: Float32Array): number[][] {
  const sig = preEmphasisCached(signal);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const specs: number[][] = new Array(nFrames);
  const nBins = N_FFT / 2 + 1;

  // Reusable buffers
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float64Array(nBins);
  const prevPower = new Float64Array(nBins);
  const wFrame = new Float64Array(WIN_LENGTH);
  let hasPrev = false;

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < WIN_LENGTH; i++) {
      const s = start + i < sig.length ? sig[start + i] : 0;
      wFrame[i] = s * HAMMING_WINDOW[i];
      re[i] = wFrame[i];
    }
    fft(re, im);

    let total = 1e-10;
    for (let k = 0; k < nBins; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      power[k] = p;
      total += p;
    }

    let centroid = 0;
    for (let k = 0; k < nBins; k++) centroid += power[k] * FFT_FREQS[k];
    centroid /= total;

    let spreadSum = 0;
    for (let k = 0; k < nBins; k++) {
      const d = FFT_FREQS[k] - centroid;
      spreadSum += power[k] * d * d;
    }
    const spread = Math.sqrt(spreadSum / total);

    // Spectral flux: RMS of frame-to-frame power differences
    let flux = 0;
    if (hasPrev) {
      for (let k = 0; k < nBins; k++) {
        const d = power[k] - prevPower[k];
        flux += d * d;
      }
      flux = Math.sqrt(flux);
    }
    power.subarray(0, nBins).forEach((v, k) => { prevPower[k] = v; });
    hasPrev = true;

    // Rolloff
    let cumsum = 0, rolloff = FFT_FREQS[nBins - 1];
    const thresh = 0.85 * total;
    for (let k = 0; k < nBins; k++) {
      cumsum += power[k];
      if (cumsum >= thresh) { rolloff = FFT_FREQS[k]; break; }
    }

    // ZCR and RMS on the same windowed frame (no extra allocation)
    let zcr = 0;
    for (let i = 1; i < WIN_LENGTH; i++) {
      if (Math.sign(wFrame[i]) !== Math.sign(wFrame[i - 1])) zcr++;
    }
    zcr /= (WIN_LENGTH - 1);
    let rmsSum = 0;
    for (let i = 0; i < WIN_LENGTH; i++) rmsSum += wFrame[i] * wFrame[i];
    const rms = Math.sqrt(rmsSum / WIN_LENGTH);

    specs[fr] = [centroid, spread, flux, rolloff, zcr, rms];
  }
  return specs;
}

// ── NEW: F0 estimation via autocorrelation ─────────────────────────────────
function estimateF0(signal: Float32Array): { f0s: number[]; voiced: boolean[] } {
  const frameLen = 800;
  const hop = 400;
  const minLag = Math.floor(SAMPLE_RATE / 500);  // max F0 = 500Hz
  const maxLag = Math.floor(SAMPLE_RATE / 60);   // min F0 = 60Hz
  const nFrames = Math.floor((signal.length - frameLen) / hop) + 1;
  const f0s: number[] = [];
  const voiced: boolean[] = [];

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * hop;
    const frame = new Float64Array(frameLen);
    let mean = 0;
    for (let i = 0; i < frameLen; i++) {
      frame[i] = signal[start + i] ?? 0;
      mean += frame[i];
    }
    mean /= frameLen;
    for (let i = 0; i < frameLen; i++) frame[i] -= mean;

    // Autocorrelation (only positive lags)
    const energy = frame.reduce((s, v) => s + v * v, 0);
    if (energy < 1e-10) {
      f0s.push(0);
      voiced.push(false);
      continue;
    }

    let bestLag = minLag;
    let bestCorr = -1;
    for (let lag = minLag; lag < Math.min(maxLag, frameLen); lag++) {
      let corr = 0;
      for (let i = 0; i < frameLen - lag; i++) {
        corr += frame[i] * frame[i + lag];
      }
      corr /= energy;
      if (corr > bestCorr) {
        bestCorr = corr;
        bestLag = lag;
      }
    }

    if (bestCorr > 0.3) {
      f0s.push(SAMPLE_RATE / bestLag);
      voiced.push(true);
    } else {
      f0s.push(0);
      voiced.push(false);
    }
  }

  return { f0s, voiced };
}

// ── NEW: Jitter computation ────────────────────────────────────────────────
function computeJitter(f0s: number[], voiced: boolean[]): [number, number, number] {
  const voicedF0 = f0s.filter((_, i) => voiced[i]);
  if (voicedF0.length < 5) return [0, 0, 0];

  const periods = voicedF0.map(f => 1.0 / (f + 1e-10));
  const meanPeriod = periods.reduce((a, b) => a + b, 0) / periods.length;

  // Local jitter
  let diffSum = 0;
  for (let i = 1; i < periods.length; i++) {
    diffSum += Math.abs(periods[i] - periods[i - 1]);
  }
  const localJitter = diffSum / (periods.length - 1) / (meanPeriod + 1e-10);

  // RAP (3-point)
  let rapSum = 0, rapCount = 0;
  for (let i = 1; i < periods.length - 1; i++) {
    const avg3 = (periods[i-1] + periods[i] + periods[i+1]) / 3;
    rapSum += Math.abs(periods[i] - avg3);
    rapCount++;
  }
  const rap = rapCount > 0 ? rapSum / rapCount / (meanPeriod + 1e-10) : localJitter;

  // PPQ5 (5-point)
  let ppqSum = 0, ppqCount = 0;
  for (let i = 2; i < periods.length - 2; i++) {
    const avg5 = (periods[i-2] + periods[i-1] + periods[i] + periods[i+1] + periods[i+2]) / 5;
    ppqSum += Math.abs(periods[i] - avg5);
    ppqCount++;
  }
  const ppq5 = ppqCount > 0 ? ppqSum / ppqCount / (meanPeriod + 1e-10) : localJitter;

  return [localJitter, rap, ppq5];
}

// ── NEW: Shimmer computation ───────────────────────────────────────────────
function computeShimmer(signal: Float32Array, f0s: number[], voiced: boolean[]): [number, number, number] {
  const voicedF0 = f0s.filter((_, i) => voiced[i]);
  if (voicedF0.length < 5) return [0, 0, 0];

  const amplitudes: number[] = [];
  let pos = 0;
  for (const f0 of voicedF0) {
    const period = Math.max(8, Math.floor(SAMPLE_RATE / (f0 + 1e-10)));
    const end = Math.min(pos + period, signal.length);
    if (end > pos) {
      let maxAmp = 0;
      for (let i = pos; i < end; i++) maxAmp = Math.max(maxAmp, Math.abs(signal[i]));
      amplitudes.push(maxAmp);
    }
    pos += period;
    if (pos >= signal.length) break;
  }

  if (amplitudes.length < 3) return [0, 0, 0];
  const meanAmp = amplitudes.reduce((a, b) => a + b, 0) / amplitudes.length;

  // Local shimmer
  let diffSum = 0;
  for (let i = 1; i < amplitudes.length; i++) {
    diffSum += Math.abs(amplitudes[i] - amplitudes[i - 1]);
  }
  const localShimmer = diffSum / (amplitudes.length - 1) / (meanAmp + 1e-10);

  // APQ3
  let apq3Sum = 0, apq3Count = 0;
  for (let i = 1; i < amplitudes.length - 1; i++) {
    const avg3 = (amplitudes[i-1] + amplitudes[i] + amplitudes[i+1]) / 3;
    apq3Sum += Math.abs(amplitudes[i] - avg3);
    apq3Count++;
  }
  const apq3 = apq3Count > 0 ? apq3Sum / apq3Count / (meanAmp + 1e-10) : localShimmer;

  // APQ5
  let apq5Sum = 0, apq5Count = 0;
  for (let i = 2; i < amplitudes.length - 2; i++) {
    const avg5 = (amplitudes[i-2] + amplitudes[i-1] + amplitudes[i] + amplitudes[i+1] + amplitudes[i+2]) / 5;
    apq5Sum += Math.abs(amplitudes[i] - avg5);
    apq5Count++;
  }
  const apq5 = apq5Count > 0 ? apq5Sum / apq5Count / (meanAmp + 1e-10) : localShimmer;

  return [localShimmer, apq3, apq5];
}

// ── NEW: Harmonic-to-Noise Ratio ───────────────────────────────────────────
function computeHNR(signal: Float32Array, f0s: number[], voiced: boolean[]): number {
  const voicedF0 = f0s.filter((_, i) => voiced[i]);
  if (voicedF0.length === 0) return 0;

  const medianF0 = voicedF0.slice().sort((a, b) => a - b)[Math.floor(voicedF0.length / 2)];
  const period = Math.floor(SAMPLE_RATE / (medianF0 + 1e-10));

  const mid = Math.floor(signal.length / 2);
  const start = Math.max(0, mid - period * 3);
  const end = Math.min(signal.length, mid + period * 3);
  const frameLen = end - start;
  if (frameLen < period * 2) return 0;

  const frame = new Float64Array(frameLen);
  let mean = 0;
  for (let i = 0; i < frameLen; i++) {
    frame[i] = signal[start + i];
    mean += frame[i];
  }
  mean /= frameLen;
  for (let i = 0; i < frameLen; i++) frame[i] -= mean;

  // Autocorrelation at lag 0 and lag = period
  let r0 = 0, rPeriod = 0;
  for (let i = 0; i < frameLen; i++) r0 += frame[i] * frame[i];
  for (let i = 0; i < frameLen - period; i++) rPeriod += frame[i] * frame[i + period];

  if (r0 < 1e-10) return 0;
  if (r0 - rPeriod <= 0) return 40;

  const hnr = 10 * Math.log10(rPeriod / (r0 - rPeriod + 1e-10) + 1e-10);
  return Math.max(-10, Math.min(40, hnr));
}

// ── NEW: F0 contour statistics ─────────────────────────────────────────────
function computeF0Stats(f0s: number[], voiced: boolean[]): [number, number, number, number] {
  const voicedF0 = f0s.filter((_, i) => voiced[i]);
  if (voicedF0.length < 3) return [0, 0, 0, 0];

  const mean = voicedF0.reduce((a, b) => a + b, 0) / voicedF0.length;
  const max = Math.max(...voicedF0);
  const min = Math.min(...voicedF0);

  const f0Range = (max - min) / (mean + 1e-10);
  const f0Std = Math.sqrt(voicedF0.reduce((s, v) => s + (v - mean) ** 2, 0) / voicedF0.length) / (mean + 1e-10);

  const deltas: number[] = [];
  for (let i = 1; i < voicedF0.length; i++) deltas.push(voicedF0[i] - voicedF0[i - 1]);
  const absDeltaMean = deltas.reduce((s, d) => s + Math.abs(d), 0) / (deltas.length + 1e-10) / (mean + 1e-10);
  const deltaStd = Math.sqrt(deltas.reduce((s, d) => s + d * d, 0) / (deltas.length + 1e-10)) / (mean + 1e-10);

  return [f0Range, f0Std, absDeltaMean, deltaStd];
}

// ── Phase continuity (optimized: reusable buffers, flat storage, 1 pass) ──
function computePhaseContinuity(signal: Float32Array): [number, number] {
  const sig = preEmphasisCached(signal);
  const nFramesTotal = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  if (nFramesTotal < 2) return [0, 0];

  const nFrames = Math.min(nFramesTotal, 50);  // cap for performance
  const nBins = N_FFT / 2 + 1;

  // Flat storage: phases[fr * nBins + k]
  const phases = new Float64Array(nFrames * nBins);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < WIN_LENGTH && start + i < sig.length; i++) {
      re[i] = sig[start + i] * HAMMING_WINDOW[i];
    }
    fft(re, im);
    const off = fr * nBins;
    for (let k = 0; k < nBins; k++) phases[off + k] = Math.atan2(im[k], re[k]);
  }

  // Welford-style single-pass mean/variance for each bin's inter-frame diffs
  let totalMean = 0;
  let totalM2 = 0;
  let totalCount = 0;

  for (let k = 0; k < nBins; k++) {
    let sum = 0;
    let sumSq = 0;
    const nDiffs = nFrames - 1;
    for (let fr = 1; fr < nFrames; fr++) {
      let d = phases[fr * nBins + k] - phases[(fr - 1) * nBins + k];
      // wrap to [-pi, pi] (cheaper than atan2(sin, cos))
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      sum += d;
      sumSq += d * d;
    }
    const mean = sum / nDiffs;
    const variance = sumSq / nDiffs - mean * mean;

    // Accumulate: we're computing mean/std of the binVars themselves
    totalCount++;
    const delta = variance - totalMean;
    totalMean += delta / totalCount;
    const delta2 = variance - totalMean;
    totalM2 += delta * delta2;
  }

  const phaseStd = totalCount > 1 ? Math.sqrt(totalM2 / totalCount) : 0;
  return [totalMean, phaseStd];
}

// ── Spectral envelope smoothness (optimized: reusable buffers, shared window) ──
function computeSpectralSmoothness(signal: Float32Array): number {
  const sig = preEmphasisCached(signal);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const avgSpectrum = new Float64Array(N_FFT / 2 + 1);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < WIN_LENGTH && start + i < sig.length; i++) {
      re[i] = sig[start + i] * HAMMING_WINDOW[i];
    }
    fft(re, im);
    for (let k = 0; k <= N_FFT / 2; k++) {
      avgSpectrum[k] += Math.sqrt(re[k] * re[k] + im[k] * im[k]);
    }
  }

  for (let k = 0; k <= N_FFT / 2; k++) avgSpectrum[k] /= nFrames;

  // Smoothness = inverse of true variance of spectral derivative
  // Must match Python: np.var(np.diff(avg_spectrum)) (features.py line 377)
  const nDiff = N_FFT / 2;
  let sumD = 0;
  let sumD2 = 0;
  for (let k = 1; k <= nDiff; k++) {
    const d = avgSpectrum[k] - avgSpectrum[k - 1];
    sumD += d;
    sumD2 += d * d;
  }
  const meanD = sumD / nDiff;
  const variance = (sumD2 / nDiff) - (meanD * meanD);  // true variance
  const smoothness = 1.0 / (variance + 1e-10);

  return Math.log10(smoothness + 1e-10);
}

// ── NEW: CQCC (Constant-Q Cepstral Coefficients) ──────────────────────────
export function extractCQCC(signal: Float32Array, nCqcc: number = 20): number[][] {
  const sig = preEmphasisCached(signal);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const cqcc: number[][] = new Array(nFrames);
  const nBins = N_FFT / 2 + 1;

  // Reusable buffers
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const mag = new Float64Array(nBins);
  const logCq = new Float64Array(CQCC_N_BINS);

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < WIN_LENGTH && start + i < sig.length; i++) {
      re[i] = sig[start + i] * HAMMING_WINDOW[i];
    }
    fft(re, im);

    for (let k = 0; k < nBins; k++) {
      mag[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
    }

    // Apply precomputed sparse CQ filterbank (the big optimization)
    const cqSpec = applySparseFilterbank(CQCC_FILTERBANK_SPARSE, mag);

    // Log compression
    for (let b = 0; b < CQCC_N_BINS; b++) {
      logCq[b] = Math.log(cqSpec[b] + 1e-10);
    }

    // DCT (cached matrix)
    cqcc[fr] = dct2Fast(logCq, nCqcc);
  }

  return cqcc;
}

// ── NEW: Group Delay Features (optimized) ────────────────────────────────
export function computeGroupDelay(signal: Float32Array): [number, number, number, number] {
  const sig = preEmphasisCached(signal);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const nBins = N_FFT / 2 + 1;
  const allGd = new Float64Array(nFrames * nBins);
  let gdIdx = 0;

  // Reusable buffers
  const reX = new Float64Array(N_FFT);
  const imX = new Float64Array(N_FFT);
  const reY = new Float64Array(N_FFT);
  const imY = new Float64Array(N_FFT);

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    reX.fill(0);
    imX.fill(0);
    reY.fill(0);
    imY.fill(0);

    for (let i = 0; i < WIN_LENGTH && start + i < sig.length; i++) {
      const w = HAMMING_WINDOW[i];
      const xi = sig[start + i];
      reX[i] = xi * w;
      reY[i] = xi * i * w;
    }

    fft(reX, imX);
    fft(reY, imY);

    // Group delay: Re(Y * conj(X)) / |X|^2
    for (let k = 0; k < nBins; k++) {
      const p = reX[k] * reX[k] + imX[k] * imX[k] + 1e-10;
      allGd[gdIdx++] = (reY[k] * reX[k] + imY[k] * imX[k]) / p;
    }
  }

  if (allGd.length === 0) return [0, 0, 0, 0];

  // Remove outliers (clip to 3 sigma)
  let mu = 0;
  for (const v of allGd) mu += v;
  mu /= allGd.length;

  let sigma = 0;
  for (const v of allGd) sigma += (v - mu) ** 2;
  sigma = Math.sqrt(sigma / allGd.length) + 1e-10;

  const clipped = allGd.filter(v => Math.abs(v - mu) < 3 * sigma);
  const data = clipped.length >= 10 ? clipped : allGd;

  let mean = 0, std = 0, min = Infinity, max = -Infinity;
  for (const v of data) { mean += v; if (v < min) min = v; if (v > max) max = v; }
  mean /= data.length;
  for (const v of data) std += (v - mean) ** 2;
  std = Math.sqrt(std / data.length);

  // Kurtosis
  let kurt = 0;
  if (std > 1e-10) {
    for (const v of data) kurt += ((v - mean) / std) ** 4;
    kurt = kurt / data.length - 3;
  }

  return [mean, std, max - min, kurt];
}

// ── Modulation Spectrum Features (optimized: 1 FFT shared across 3 bands) ─
// Caches the signal's FFT once and reuses for each sub-band bandpass.
// Was: 2 FFTs × 3 bands = 6 FFTs per call.
// Now: 1 FFT of signal + 3 × (IFFT + envelope FFT) = 7, but the heavy FFT is
// done once (the signal FFT). Further, we use a single band-limited analytic
// signal approach that avoids rebuilding input arrays from scratch.
export function computeModulationSpectrum(signal: Float32Array): number[] {
  const features: number[] = new Array(6).fill(0);
  const bands: [number, number][] = [[80, 1000], [1000, 4000], [4000, 7999]];
  const nyq = SAMPLE_RATE / 2;
  const n = signal.length;

  // Pad signal to power of 2 for FFT (do this once, share across bands)
  let fftLen = 1;
  while (fftLen < n) fftLen *= 2;

  const sigReBase = new Float64Array(fftLen);
  const sigImBase = new Float64Array(fftLen);
  for (let i = 0; i < n; i++) sigReBase[i] = signal[i];

  // Compute signal FFT ONCE (reused for all bands)
  fft(sigReBase, sigImBase);

  // Work buffers reused per band
  const reBand = new Float64Array(fftLen);
  const imBand = new Float64Array(fftLen);
  const envelope = new Float64Array(n);
  const modRe = new Float64Array(fftLen);
  const modIm = new Float64Array(fftLen);

  for (let b = 0; b < bands.length; b++) {
    const [lowHz, highHz] = bands[b];
    const low = lowHz / nyq;
    const high = Math.min(highHz / nyq, 0.99);

    if (low >= high || low <= 0) continue;

    try {
      // Copy signal spectrum then zero out bins outside the band
      reBand.set(sigReBase);
      imBand.set(sigImBase);

      const lowBin = Math.floor(low * fftLen / 2);
      const highBin = Math.ceil(high * fftLen / 2);
      for (let k = 0; k < fftLen; k++) {
        const bin = k <= fftLen / 2 ? k : fftLen - k;
        if (bin < lowBin || bin > highBin) {
          reBand[k] = 0;
          imBand[k] = 0;
        }
      }

      // IFFT (fft of conjugate / N)
      for (let k = 0; k < fftLen; k++) imBand[k] = -imBand[k];
      fft(reBand, imBand);
      const invLen = 1.0 / fftLen;
      for (let k = 0; k < fftLen; k++) {
        reBand[k] *= invLen;
        imBand[k] = -imBand[k] * invLen;
      }

      // Envelope = magnitude of band-limited signal
      let envMean = 0;
      for (let i = 0; i < n; i++) {
        const e = Math.sqrt(reBand[i] * reBand[i] + imBand[i] * imBand[i]);
        envelope[i] = e;
        envMean += e;
      }
      envMean /= n;

      // FFT of envelope (zero-pad to fftLen, remove DC)
      modRe.fill(0);
      modIm.fill(0);
      for (let i = 0; i < n; i++) modRe[i] = envelope[i] - envMean;
      fft(modRe, modIm);

      // Find peak in 1-20 Hz and energy in 2-8 Hz
      let peakFreq = 0;
      let peakMag = 0;
      let syllabicEnergy = 0;
      let syllabicCount = 0;
      const half = fftLen / 2;
      const freqScale = SAMPLE_RATE / fftLen;

      for (let k = 0; k <= half; k++) {
        const freq = k * freqScale;
        if (freq > 20) break;
        const mag = Math.sqrt(modRe[k] * modRe[k] + modIm[k] * modIm[k]);
        if (freq >= 1 && mag > peakMag) {
          peakMag = mag;
          peakFreq = freq;
        }
        if (freq >= 2 && freq <= 8) {
          syllabicEnergy += mag * mag;
          syllabicCount++;
        }
      }

      if (syllabicCount > 0) syllabicEnergy /= syllabicCount;
      const logEnergy = Math.log10(syllabicEnergy + 1e-10);

      features[b * 2] = peakFreq;
      features[b * 2 + 1] = logEnergy;
    } catch {
      features[b * 2] = 0;
      features[b * 2 + 1] = 0;
    }
  }

  return features;
}

// Single-pass fused mean+std aggregation (Welford-style for numerical stability)
function aggMeanStd(mat: number[][]): number[] {
  const D = mat[0].length;
  const T = mat.length;
  const mean = new Array<number>(D).fill(0);
  const M2   = new Array<number>(D).fill(0);

  for (let t = 0; t < T; t++) {
    const row = mat[t];
    const nPlus1 = t + 1;
    for (let d = 0; d < D; d++) {
      const v = row[d];
      const delta = v - mean[d];
      mean[d] += delta / nPlus1;
      const delta2 = v - mean[d];
      M2[d] += delta * delta2;
    }
  }

  const out = new Array<number>(D * 2);
  for (let d = 0; d < D; d++) {
    out[d] = mean[d];
    out[D + d] = Math.sqrt(M2[d] / T);
  }
  return out;
}

// ── Full 154-dim feature vector ───────────────────────────────────────────
export function extractFeatureVector(signal: Float32Array): Float32Array {
  // Reset pre-emphasis cache so the first call recomputes, then subsequent
  // calls within this pass reuse the cached result.
  resetPreEmphasisCache();

  // Frame-level features (aggregated)
  const mfcc   = extractMFCC(signal);
  const delta  = computeDelta(mfcc);
  const delta2 = computeDelta(delta);
  const spec   = extractSpectral(signal);

  const mfccAgg   = aggMeanStd(mfcc);   // 26
  const deltaAgg  = aggMeanStd(delta);  // 26
  const delta2Agg = aggMeanStd(delta2); // 26
  const specAgg   = aggMeanStd(spec);   // 12

  // Signal-level features
  const { f0s, voiced } = estimateF0(signal);
  const [jitterLocal, jitterRap, jitterPpq5] = computeJitter(f0s, voiced);
  const [shimmerLocal, shimmerApq3, shimmerApq5] = computeShimmer(signal, f0s, voiced);
  const hnr = computeHNR(signal, f0s, voiced);
  const [f0Range, f0Std, f0DeltaMean, f0DeltaStd] = computeF0Stats(f0s, voiced);
  const [phaseMean, phaseStd] = computePhaseContinuity(signal);
  const specSmoothness = computeSpectralSmoothness(signal);

  // New features (50 total)
  const cqcc = extractCQCC(signal);
  const cqccAgg = aggMeanStd(cqcc);                // 40
  const groupDelay = computeGroupDelay(signal);     // 4
  const modSpec = computeModulationSpectrum(signal); // 6

  // Pre-allocate exact-size Float32Array and fill in-place (avoids spread)
  const TOTAL = 26 + 26 + 26 + 12 + 14 + 40 + 4 + 6; // 154
  const result = new Float32Array(TOTAL);
  let idx = 0;
  const copy = (arr: ArrayLike<number>): void => {
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      result[idx++] = isFinite(v) ? (v as number) : 0;
    }
  };

  copy(mfccAgg);
  copy(deltaAgg);
  copy(delta2Agg);
  copy(specAgg);

  // 14 signal-level features
  const signalFeatures: number[] = [
    jitterLocal, jitterRap, jitterPpq5,
    shimmerLocal, shimmerApq3, shimmerApq5,
    hnr,
    f0Range, f0Std, f0DeltaMean, f0DeltaStd,
    phaseMean, phaseStd,
    specSmoothness,
  ];
  copy(signalFeatures);

  copy(cqccAgg);
  copy(groupDelay);
  copy(modSpec);

  resetPreEmphasisCache();
  return result;
}
