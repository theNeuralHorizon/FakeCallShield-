// engine/streamingPipeline.ts
// Real-time streaming voice analysis for in-call detection.
//
// Receives 3-second PCM audio chunks from the native AudioCaptureModule,
// extracts features, runs inference, and maintains a rolling prediction
// buffer for smoothed confidence over time.
//
// All processing on-device. Zero network calls.

import { NativeModules, NativeEventEmitter, Platform } from 'react-native';
import { Audio } from 'expo-av';
import { extractFeatureVector } from './mfcc';
import { getModelInfo, runInference, InferenceResult } from './inference';
import { captureOne, decodeBase64PCM, isSilent } from './pcm';

const { AudioCaptureModule } = NativeModules;

const ROLLING_WINDOW = 5;  // Keep last 5 predictions for smoothing
const FAKE_THRESHOLD = getModelInfo().calibration.optimal_threshold;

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

// ── Process a single audio chunk ────────────────────────────────────────
function processChunk(audioData: string, source: string, timestamp: number) {
  try {
    const signal = decodeBase64PCM(audioData);

    // Silent chunk — skip analysis
    if (isSilent(signal)) return;

    // Feature extraction + inference
    const features = extractFeatureVector(signal);
    const result = runInference(features);

    // Update rolling buffer (circular: replace oldest entry instead of shift())
    if (predictions.length < ROLLING_WINDOW) {
      predictions.push(result);
    } else {
      predictions[windowCount % ROLLING_WINDOW] = result;
    }
    windowCount++;

    // Compute rolling statistics in a single pass (no reduce+filter)
    let sumPFake = 0;
    let fakeWindowCount = 0;
    for (let i = 0; i < predictions.length; i++) {
      sumPFake += predictions[i].p_fake;
      if (predictions[i].label === 'FAKE') fakeWindowCount++;
    }
    const rollingPFake = sumPFake / predictions.length;
    const rollingLabel: 'REAL' | 'FAKE' = rollingPFake >= FAKE_THRESHOLD ? 'FAKE' : 'REAL';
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

/** Records one 3-second chunk of raw samples for a single scan. */
export function captureChunk(): Promise<Float32Array> {
  const emitter = new NativeEventEmitter(AudioCaptureModule);
  return captureOne(
    {
      start: () => AudioCaptureModule.startCapture(),
      stop: () => AudioCaptureModule.stopCapture(),
      onChunk: (listener) => emitter.addListener('onAudioChunk', (data) => listener(data.audioData)),
      inUse: () => callback !== null,
    },
    10_000,
  );
}

export async function startStreaming(onResult: StreamingCallback): Promise<string> {
  if (!isStreamingSupported()) {
    throw new Error('Streaming audio capture not supported on this platform');
  }

  const { status } = await Audio.requestPermissionsAsync();
  if (status !== 'granted')
    throw new Error('Microphone permission denied. Please allow mic access in Settings.');

  // Reset state
  predictions = [];
  windowCount = 0;
  emitterSubscription?.remove();
  callback = onResult;

  // Subscribe to native audio chunks
  const emitter = new NativeEventEmitter(AudioCaptureModule);
  emitterSubscription = emitter.addListener('onAudioChunk', (data: any) => {
    processChunk(
      data.audioData,
      data.source ?? 'unknown',
      data.timestamp ?? Date.now(),
    );
  });

  // Start native capture
  try {
    return await AudioCaptureModule.startCapture();
  } catch (e) {
    // Without this the recorder still counts as in use, and the next scan
    // would leave the microphone on.
    await stopStreaming();
    throw e;
  }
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
