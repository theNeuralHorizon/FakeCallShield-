// engine/pipeline.ts
// Orchestrates: mic recording → WAV parse → feature extraction → inference
// All processing on-device. Zero network calls.

import { Audio } from 'expo-av';
import { extractFeatureVector } from './mfcc';
import { runInference, InferenceResult } from './inference';

const SAMPLE_RATE  = 16000;
const DURATION_SEC = 3;
const TARGET_LEN   = SAMPLE_RATE * DURATION_SEC; // 48 000 samples

export type PipelinePhase =
  | 'idle'
  | 'requesting_permission'
  | 'recording'
  | 'processing'
  | 'done'
  | 'error';

export interface PipelineProgress {
  phase:    PipelinePhase;
  progress: number;  // 0–1
  message:  string;
}

export interface PipelineResult extends InferenceResult {
  durationMs: number;
  sampleRate: number;
  nFeatures:  number;
}

// ─── WAV header parser ─────────────────────────────────────────────────────
function parseWav(buffer: ArrayBuffer): Float32Array {
  const view        = new DataView(buffer);
  // Find "data" chunk (skip RIFF header search)
  let dataOffset = 44;  // standard WAV header
  // Try to find "data" marker more robustly
  for (let i = 0; i < Math.min(8192, buffer.byteLength - 4); i++) {
    if (view.getUint8(i)     === 0x64 &&   // 'd'
        view.getUint8(i + 1) === 0x61 &&   // 'a'
        view.getUint8(i + 2) === 0x74 &&   // 't'
        view.getUint8(i + 3) === 0x61) {   // 'a'
      dataOffset = i + 8;
      break;
    }
  }
  const nSamples = Math.floor((buffer.byteLength - dataOffset) / 2);
  const signal   = new Float32Array(nSamples);
  for (let i = 0; i < nSamples; i++) {
    const s    = view.getInt16(dataOffset + i * 2, /*littleEndian=*/true);
    signal[i]  = s / 32768.0;
  }
  return signal;
}

// ─── Trim or zero-pad to target length ────────────────────────────────────
function trimOrPad(signal: Float32Array, targetLen: number): Float32Array {
  if (signal.length >= targetLen) return signal.subarray(0, targetLen);
  const padded = new Float32Array(targetLen); // initialised to 0
  padded.set(signal);
  return padded;
}

// ─── Main pipeline function ────────────────────────────────────────────────
export async function recordAndAnalyze(
  onProgress?: (p: PipelineProgress) => void
): Promise<PipelineResult> {
  const t0 = Date.now();
  const emit = (phase: PipelinePhase, progress: number, message: string) =>
    onProgress?.({ phase, progress, message });

  // 1. Permission
  emit('requesting_permission', 0.0, 'Requesting microphone access…');
  const { status } = await Audio.requestPermissionsAsync();
  if (status !== 'granted')
    throw new Error('Microphone permission denied. Please allow mic access in Settings.');

  // 2. Configure audio session
  await Audio.setAudioModeAsync({
    allowsRecordingIOS:    true,
    playsInSilentModeIOS:  true,
    staysActiveInBackground: false,
  });

  // 3. Record
  emit('recording', 0.05, `Recording ${DURATION_SEC}s of audio…`);
  const recording = new Audio.Recording();
  await recording.prepareToRecordAsync({
    android: {
      extension:     '.wav',
      outputFormat:  Audio.AndroidOutputFormat.DEFAULT,
      audioEncoder:  Audio.AndroidAudioEncoder.DEFAULT,
      sampleRate:    SAMPLE_RATE,
      numberOfChannels: 1,
      bitRate:       256000,
    },
    ios: {
      extension:           '.wav',
      outputFormat:        Audio.IOSOutputFormat.LINEARPCM,
      audioQuality:        Audio.IOSAudioQuality.HIGH,
      sampleRate:          SAMPLE_RATE,
      numberOfChannels:    1,
      bitRate:             256000,
      bitDepthHint:        16,
      linearPCMBitDepth:   16,
      linearPCMIsBigEndian: false,
      linearPCMIsFloat:    false,
    },
    web: { mimeType: 'audio/webm', bitsPerSecond: 128000 },
  });

  await recording.startAsync();

  // Progress ticks during recording
  const tickInterval = setInterval(() => {
    const elapsed  = (Date.now() - t0) / 1000;
    const progress = Math.min(0.05 + (elapsed / DURATION_SEC) * 0.70, 0.75);
    emit('recording', progress, `Analyzing voice… ${Math.ceil(DURATION_SEC - elapsed)}s`);
  }, 100);

  await new Promise(r => setTimeout(r, DURATION_SEC * 1000));
  clearInterval(tickInterval);

  await recording.stopAndUnloadAsync();
  emit('processing', 0.78, 'Extracting voice features…');

  // 4. Read PCM
  const uri      = recording.getURI()!;
  const response = await fetch(uri);
  const buffer   = await response.arrayBuffer();
  const rawSig   = parseWav(buffer);
  const signal   = trimOrPad(rawSig, TARGET_LEN);

  emit('processing', 0.85, 'Running neural network…');

  // 5. Feature extraction (synchronous, ~20ms)
  const features = extractFeatureVector(signal);

  emit('processing', 0.92, 'Classifying…');

  // 6. Inference (synchronous, ~2ms)
  const result = runInference(features);

  emit('done', 1.0, result.label === 'FAKE' ? '⚠ Spoofed call detected' : '✓ Authentic voice');

  const durationMs = Date.now() - t0;
  return { ...result, durationMs, sampleRate: SAMPLE_RATE, nFeatures: features.length };
}

// ─── Analyse a pre-existing Float32Array (for testing) ────────────────────
export function analyzeBuffer(signal: Float32Array): PipelineResult {
  const t0      = Date.now();
  const padded  = trimOrPad(signal, TARGET_LEN);
  const features = extractFeatureVector(padded);
  const result  = runInference(features);
  return { ...result, durationMs: Date.now() - t0, sampleRate: SAMPLE_RATE, nFeatures: features.length };
}
