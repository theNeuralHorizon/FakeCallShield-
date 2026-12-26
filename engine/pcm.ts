// engine/pcm.ts
// Turns recorded bytes into samples. Kept free of React Native so it can be
// tested with Node.

/** 16-bit little-endian PCM to samples between -1 and 1. */
function toSamples(view: DataView, offset: number, count: number): Float32Array {
  const signal = new Float32Array(count);
  for (let i = 0; i < count; i++) signal[i] = view.getInt16(offset + i * 2, true) / 32768;
  return signal;
}

/**
 * Reads a 16-bit mono WAV file. Anything else is refused: compressed audio read
 * as raw samples is noise, and the detector calls that noise a real voice.
 */
export function parseWav(buffer: ArrayBuffer, sampleRate: number): Float32Array {
  const view = new DataView(buffer);
  const tag = (at: number) =>
    String.fromCharCode(...new Uint8Array(buffer, at, 4));
  if (buffer.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE')
    throw new Error('The recording is not a WAV file, so it cannot be analyzed.');

  let formatOk = false;
  for (let at = 12; at + 8 <= buffer.byteLength; ) {
    const size = view.getUint32(at + 4, true);
    const body = at + 8;
    if (tag(at) === 'fmt ' && body + 16 <= buffer.byteLength) {
      formatOk =
        view.getUint16(body + 2, true) === 1 &&
        view.getUint32(body + 4, true) === sampleRate &&
        view.getUint16(body + 14, true) === 16;
    } else if (tag(at) === 'data') {
      if (!formatOk) break;
      const bytes = Math.min(size, buffer.byteLength - body);
      return toSamples(view, body, Math.floor(bytes / 2));
    }
    at = body + size + (size % 2);
  }
  throw new Error(`The recording is not 16-bit mono audio at ${sampleRate} Hz.`);
}

/** The recorder chunks sent by AudioCaptureModule.kt. */
export function decodeBase64PCM(base64: string): Float32Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return toSamples(new DataView(bytes.buffer), 0, Math.floor(bytes.length / 2));
}

/** True when nothing was recorded, such as a muted or blocked microphone. */
export function isSilent(signal: Float32Array): boolean {
  let energy = 0;
  for (let i = 0; i < signal.length; i++) energy += signal[i] * signal[i];
  return signal.length === 0 || energy / signal.length < 1e-8;
}

export interface Recorder {
  start: () => Promise<unknown>;
  stop: () => Promise<unknown>;
  onChunk: (listener: (base64: string) => void) => { remove: () => void };
  /** Live analysis is using the recorder, so it must be left running. */
  inUse: () => boolean;
}

/** Waits for one chunk of raw samples from the phone's own recorder. */
export async function captureOne(recorder: Recorder, timeoutMs: number): Promise<Float32Array> {
  let subscription: { remove: () => void } | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const chunk = new Promise<string>((resolve, reject) => {
      subscription = recorder.onChunk(resolve);
      timer = setTimeout(() => reject(new Error('No audio arrived from the microphone.')), timeoutMs);
    });
    // Promise.all, so a recorder that fails to start is reported at once.
    const [base64] = await Promise.all([chunk, recorder.start()]);
    return decodeBase64PCM(base64);
  } finally {
    clearTimeout(timer);
    subscription?.remove();
    if (!recorder.inUse()) await recorder.stop();
  }
}
