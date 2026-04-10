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

// ── Pre-emphasis ───────────────────────────────────────────────────────────
function preEmphasis(signal: Float32Array, coeff = PRE_EMPH): Float32Array {
  const out = new Float32Array(signal.length);
  out[0] = signal[0];
  for (let i = 1; i < signal.length; i++)
    out[i] = signal[i] - coeff * signal[i - 1];
  return out;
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

// ── Delta features ─────────────────────────────────────────────────────────
function computeDelta(feat: number[][], width = 2): number[][] {
  const T = feat.length, D = feat[0].length;
  const delta = Array.from({length: T}, () => new Array(D).fill(0));
  const denom = 2 * Array.from({length: width}, (_, n) => (n+1)*(n+1))
    .reduce((a,b) => a+b, 0);
  const padded = [
    ...Array.from({length: width}, () => feat[0]),
    ...feat,
    ...Array.from({length: width}, () => feat[T-1])
  ];
  for (let t = 0; t < T; t++)
    for (let d = 0; d < D; d++) {
      let s = 0;
      for (let n = 1; n <= width; n++)
        s += n * (padded[t+width+n][d] - padded[t+width-n][d]);
      delta[t][d] = s / (denom + 1e-9);
    }
  return delta;
}

// ── MFCC extractor ─────────────────────────────────────────────────────────
export function extractMFCC(signal: Float32Array): number[][] {
  const sig = preEmphasis(signal);
  const window = Array.from({length: WIN_LENGTH},
    (_, i) => 0.54 - 0.46 * Math.cos(2*Math.PI*i/(WIN_LENGTH-1)));
  const fbank = melFilterbank(N_MELS, N_FFT, SAMPLE_RATE, F_MIN, F_MAX);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const mfccs: number[][] = [];

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    const re = new Float64Array(N_FFT);
    const im = new Float64Array(N_FFT);
    for (let i = 0; i < WIN_LENGTH && start+i < sig.length; i++)
      re[i] = sig[start + i] * window[i];
    fft(re, im);
    const power = Array.from({length: N_FFT/2+1},
      (_, k) => (re[k]*re[k] + im[k]*im[k]) / N_FFT);
    const melE = fbank.map(row =>
      Math.max(row.reduce((s, w, k) => s + w * power[k], 0), 1e-10)
    );
    const logMel = melE.map(Math.log);
    const mfcc = dct2(logMel).slice(0, N_MFCC);
    mfccs.push(mfcc);
  }
  return mfccs;
}

// ── Spectral features ──────────────────────────────────────────────────────
export function extractSpectral(signal: Float32Array): number[][] {
  const sig = preEmphasis(signal);
  const freqs = Array.from({length: N_FFT/2+1}, (_, k) => k * SAMPLE_RATE / N_FFT);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const specs: number[][] = [];
  // Hamming window for ZCR/RMS (matches Python features.py line 155-156)
  const hammingWin = Array.from({length: WIN_LENGTH},
    (_, i) => 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (WIN_LENGTH - 1)));
  // Previous frame power for spectral flux (matches Python features.py line 164)
  let prevPower: number[] | null = null;

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    const re = new Float64Array(N_FFT);
    const im = new Float64Array(N_FFT);
    for (let i = 0; i < WIN_LENGTH && start+i < sig.length; i++)
      re[i] = sig[start + i] * hammingWin[i];
    fft(re, im);
    const power = Array.from({length: N_FFT/2+1},
      (_, k) => re[k]*re[k] + im[k]*im[k]);
    const total = power.reduce((a,b) => a+b, 0) + 1e-10;
    const centroid = power.reduce((s,p,k) => s + p*freqs[k], 0) / total;
    const spread = Math.sqrt(
      power.reduce((s,p,k) => s + p*(freqs[k]-centroid)**2, 0) / total
    );
    // Spectral flux: RMS of frame-to-frame power differences
    const flux = prevPower
      ? Math.sqrt(power.reduce((s, p, k) => s + (p - prevPower![k]) ** 2, 0))
      : 0;
    prevPower = [...power];
    // Rolloff
    let cumsum = 0, rolloff = freqs[freqs.length-1];
    const thresh = 0.85 * total;
    for (let k = 0; k < power.length; k++) {
      cumsum += power[k];
      if (cumsum >= thresh) { rolloff = freqs[k]; break; }
    }
    // ZCR and RMS on Hamming-windowed frames (matches Python features.py lines 168-170)
    const wFrame = Array.from({length: WIN_LENGTH},
      (_, i) => (start+i < sig.length ? sig[start+i] : 0) * hammingWin[i]);
    let zcr = 0;
    for (let i = 1; i < wFrame.length; i++)
      if (Math.sign(wFrame[i]) !== Math.sign(wFrame[i-1])) zcr++;
    zcr /= (WIN_LENGTH - 1);
    const rms = Math.sqrt(wFrame.reduce((s,x) => s+x*x, 0) / wFrame.length);
    specs.push([centroid, spread, flux, rolloff, zcr, rms]);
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

// ── NEW: Phase continuity ──────────────────────────────────────────────────
function computePhaseContinuity(signal: Float32Array): [number, number] {
  const sig = preEmphasis(signal);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  if (nFrames < 2) return [0, 0];

  const window = Array.from({length: WIN_LENGTH},
    (_, i) => 0.54 - 0.46 * Math.cos(2*Math.PI*i/(WIN_LENGTH-1)));

  // Compute phase for consecutive frames
  const phases: number[][] = [];
  for (let fr = 0; fr < Math.min(nFrames, 50); fr++) { // limit for performance
    const start = fr * HOP_LENGTH;
    const re = new Float64Array(N_FFT);
    const im = new Float64Array(N_FFT);
    for (let i = 0; i < WIN_LENGTH && start+i < sig.length; i++)
      re[i] = sig[start + i] * window[i];
    fft(re, im);
    const phase = Array.from({length: N_FFT/2+1},
      (_, k) => Math.atan2(im[k], re[k]));
    phases.push(phase);
  }

  // Inter-frame phase difference variance
  const binVars: number[] = [];
  for (let k = 0; k < N_FFT/2+1; k++) {
    const diffs: number[] = [];
    for (let fr = 1; fr < phases.length; fr++) {
      let d = phases[fr][k] - phases[fr-1][k];
      d = Math.atan2(Math.sin(d), Math.cos(d)); // wrap to [-pi, pi]
      diffs.push(d);
    }
    if (diffs.length > 0) {
      const mean = diffs.reduce((a, b) => a + b, 0) / diffs.length;
      const variance = diffs.reduce((s, d) => s + (d - mean) ** 2, 0) / diffs.length;
      binVars.push(variance);
    }
  }

  if (binVars.length === 0) return [0, 0];
  const phaseMean = binVars.reduce((a, b) => a + b, 0) / binVars.length;
  const phaseStd = Math.sqrt(binVars.reduce((s, v) => s + (v - phaseMean) ** 2, 0) / binVars.length);

  return [phaseMean, phaseStd];
}

// ── NEW: Spectral envelope smoothness ──────────────────────────────────────
function computeSpectralSmoothness(signal: Float32Array): number {
  const sig = preEmphasis(signal);
  const nFrames = Math.floor((sig.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const avgSpectrum = new Float64Array(N_FFT / 2 + 1);

  const window = Array.from({length: WIN_LENGTH},
    (_, i) => 0.54 - 0.46 * Math.cos(2*Math.PI*i/(WIN_LENGTH-1)));

  for (let fr = 0; fr < nFrames; fr++) {
    const start = fr * HOP_LENGTH;
    const re = new Float64Array(N_FFT);
    const im = new Float64Array(N_FFT);
    for (let i = 0; i < WIN_LENGTH && start+i < sig.length; i++)
      re[i] = sig[start + i] * window[i];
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

// ── Full 104-dim feature vector ────────────────────────────────────────────
export function extractFeatureVector(signal: Float32Array): Float32Array {
  // Frame-level features (aggregated)
  const mfcc   = extractMFCC(signal);
  const delta  = computeDelta(mfcc);
  const delta2 = computeDelta(delta);
  const spec   = extractSpectral(signal);

  function agg(mat: number[][]): number[] {
    const D = mat[0].length;
    const mean = new Array(D).fill(0);
    const std  = new Array(D).fill(0);
    mat.forEach(row => row.forEach((v,d) => mean[d] += v));
    mean.forEach((_,d) => mean[d] /= mat.length);
    mat.forEach(row => row.forEach((v,d) => std[d] += (v-mean[d])**2));
    std.forEach((_,d) => std[d] = Math.sqrt(std[d]/mat.length));
    return [...mean, ...std];
  }

  const frameFeatures = [
    ...agg(mfcc), ...agg(delta), ...agg(delta2), ...agg(spec)
  ];

  // Signal-level features
  const { f0s, voiced } = estimateF0(signal);
  const [jitterLocal, jitterRap, jitterPpq5] = computeJitter(f0s, voiced);
  const [shimmerLocal, shimmerApq3, shimmerApq5] = computeShimmer(signal, f0s, voiced);
  const hnr = computeHNR(signal, f0s, voiced);
  const [f0Range, f0Std, f0DeltaMean, f0DeltaStd] = computeF0Stats(f0s, voiced);
  const [phaseMean, phaseStd] = computePhaseContinuity(signal);
  const specSmoothness = computeSpectralSmoothness(signal);

  const signalFeatures = [
    jitterLocal, jitterRap, jitterPpq5,
    shimmerLocal, shimmerApq3, shimmerApq5,
    hnr,
    f0Range, f0Std, f0DeltaMean, f0DeltaStd,
    phaseMean, phaseStd,
    specSmoothness,
  ];

  const allFeatures = [...frameFeatures, ...signalFeatures];

  // Clean NaN/Inf
  const result = new Float32Array(allFeatures.length);
  for (let i = 0; i < allFeatures.length; i++) {
    const v = allFeatures[i];
    result[i] = isFinite(v) ? v : 0;
  }

  return result;
}
