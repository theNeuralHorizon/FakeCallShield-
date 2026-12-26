// engine/pipeline.ts
// Orchestrates: mic recording → WAV parse → feature extraction → inference
// All processing on-device. Zero network calls.

import { Platform } from 'react-native';
import { Audio } from 'expo-av';
import { extractFeatureVector } from './mfcc';
import { runInference, InferenceResult } from './inference';
import { isSilent, parseWav } from './pcm';
import { captureChunk, isStreamingSupported } from './streamingPipeline';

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

// ─── Trim or zero-pad to target length ────────────────────────────────────
function trimOrPad(signal: Float32Array, targetLen: number): Float32Array {
  if (signal.length >= targetLen) return signal.subarray(0, targetLen);
  const padded = new Float32Array(targetLen); // initialised to 0
  padded.set(signal);
  return padded;
}

// ─── Record 3 seconds as raw samples ──────────────────────────────────────
async function recordSamples(): Promise<Float32Array> {
  // expo-av cannot write WAV on Android, only compressed formats, so the scan
  // uses the same native recorder as live analysis.
  if (Platform.OS === 'android') {
    if (!isStreamingSupported())
      throw new Error('This build has no audio recorder. Build it from the android/ folder in the repo.');
    return captureChunk();
  }

  const recording = new Audio.Recording();
  await recording.prepareToRecordAsync({
    // Required by the type, never used: Android returned above.
    android: {
      extension:    '.m4a',
      outputFormat: Audio.AndroidOutputFormat.MPEG_4,
      audioEncoder: Audio.AndroidAudioEncoder.AAC,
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
  await new Promise(r => setTimeout(r, DURATION_SEC * 1000));
  await recording.stopAndUnloadAsync();

  const response = await fetch(recording.getURI()!);
  const buffer   = await response.arrayBuffer();
  if (Platform.OS === 'web') {
    // Browsers record compressed audio. This decodes it and converts the rate.
    const decoder = new OfflineAudioContext(1, TARGET_LEN, SAMPLE_RATE);
    return (await decoder.decodeAudioData(buffer)).getChannelData(0);
  }
  return parseWav(buffer, SAMPLE_RATE);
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

  // 3. Record, with progress ticks
  emit('recording', 0.05, `Recording ${DURATION_SEC}s of audio…`);
  const recordingSince = Date.now();
  const tickInterval = setInterval(() => {
    const elapsed  = (Date.now() - recordingSince) / 1000;
    const progress = Math.min(0.05 + (elapsed / DURATION_SEC) * 0.70, 0.75);
    emit('recording', progress, `Analyzing voice… ${Math.max(0, Math.ceil(DURATION_SEC - elapsed))}s`);
  }, 100);
  let rawSig: Float32Array;
  try {
    rawSig = await recordSamples();
  } finally {
    clearInterval(tickInterval);
  }

  // 4. Silence is not a voice, so it gets no verdict
  if (isSilent(rawSig))
    throw new Error('No sound was recorded. Check that the microphone is not muted.');
  emit('processing', 0.78, 'Extracting voice features…');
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
