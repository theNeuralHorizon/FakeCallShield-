// engine/streamingPipeline.ts
// Real-time streaming voice analysis for in-call detection.
//
// Receives 3-second PCM audio chunks from the native AudioCaptureModule,
// extracts features, runs inference, and maintains a rolling prediction
// buffer for smoothed confidence over time.
//
// All processing on-device. Zero network calls.

import { NativeModules, NativeEventEmitter, Platform } from 'react-native';
import { extractFeatureVector } from './mfcc';
import { runInference, InferenceResult } from './inference';

const { AudioCaptureModule } = NativeModules;

const SAMPLE_RATE = 16000;
const ROLLING_WINDOW = 5;  // Keep last 5 predictions for smoothing

export interface StreamingResult {
  current: InferenceResult;          // Latest single-chunk result
  rollingPFake: number;              // Rolling average of p_fake
  rollingLabel: 'REAL' | 'FAKE';     // Based on rolling average
  rollingConfidence: number;
  windowCount: number;               // How many chunks analyzed so far
  fakeWindowCount: number;           // How many of last N were FAKE
  audioSource: string;               // MIC, VOICE_CALL, etc.
  timestamp: number;
}

export interface StreamingSubscription {
  remove: () => void;
}

type StreamingCallback = (result: StreamingResult) => void;

// Rolling prediction buffer
let predictions: InferenceResult[] = [];
let windowCount = 0;
let callback: StreamingCallback | null = null;
let emitterSubscription: { remove: () => void } | null = null;

// ── Decode base64 PCM to Float32Array ───────────────────────────────────
function decodeBase64PCM(base64: string, sampleCount: number): Float32Array {
  // Decode base64 to byte array
  const binaryString = atob(base64);
  const bytes = new Uint8Array(binaryString.length);
  for (let i = 0; i < binaryString.length; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }

  // Convert Int16 LE to Float32
  const view = new DataView(bytes.buffer);
  const signal = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount && i * 2 + 1 < bytes.length; i++) {
    signal[i] = view.getInt16(i * 2, true) / 32768.0;
  }
  return signal;
}

// ── Process a single audio chunk ────────────────────────────────────────
function processChunk(audioData: string, sampleCount: number, source: string, timestamp: number) {
  try {
    const signal = decodeBase64PCM(audioData, sampleCount);

    // Check if signal has enough energy to analyze
    let energy = 0;
    for (let i = 0; i < signal.length; i++) energy += signal[i] * signal[i];
    energy /= signal.length;

    if (energy < 1e-8) {
      // Silent chunk — skip analysis
      return;
    }

    // Feature extraction + inference
    const features = extractFeatureVector(signal);
    const result = runInference(features);

    // Update rolling buffer
    predictions.push(result);
    if (predictions.length > ROLLING_WINDOW) {
      predictions.shift();
    }
    windowCount++;

    // Compute rolling statistics
    const rollingPFake = predictions.reduce((s, p) => s + p.p_fake, 0) / predictions.length;
    const fakeWindowCount = predictions.filter(p => p.label === 'FAKE').length;
    const rollingLabel: 'REAL' | 'FAKE' = rollingPFake >= 0.5 ? 'FAKE' : 'REAL';
    const rollingConfidence = Math.max(rollingPFake, 1 - rollingPFake);

    const streamResult: StreamingResult = {
      current: result,
      rollingPFake,
      rollingLabel,
      rollingConfidence,
      windowCount,
      fakeWindowCount,
      audioSource: source,
      timestamp,
    };

    callback?.(streamResult);
  } catch (e) {
    console.warn('StreamingPipeline: error processing chunk:', e);
  }
}

// ── Public API ──────────────────────────────────────────────────────────

export function isStreamingSupported(): boolean {
  return Platform.OS === 'android' && AudioCaptureModule != null;
}

export async function startStreaming(onResult: StreamingCallback): Promise<string> {
  if (!isStreamingSupported()) {
    throw new Error('Streaming audio capture not supported on this platform');
  }

  // Reset state
  predictions = [];
  windowCount = 0;
  callback = onResult;

  // Subscribe to native audio chunks
  const emitter = new NativeEventEmitter(AudioCaptureModule);
  emitterSubscription = emitter.addListener('onAudioChunk', (data: any) => {
    processChunk(
      data.audioData,
      data.sampleCount,
      data.source ?? 'unknown',
      data.timestamp ?? Date.now(),
    );
  });

  // Start native capture
  const source = await AudioCaptureModule.startCapture();
  return source;
}

export async function stopStreaming(): Promise<void> {
  callback = null;
  emitterSubscription?.remove();
  emitterSubscription = null;

  if (isStreamingSupported()) {
    try {
      await AudioCaptureModule.stopCapture();
    } catch {}
  }

  predictions = [];
  windowCount = 0;
}

export function getStreamingState() {
  return {
    isActive: callback !== null,
    windowCount,
    predictionCount: predictions.length,
    lastPrediction: predictions.length > 0 ? predictions[predictions.length - 1] : null,
  };
}
