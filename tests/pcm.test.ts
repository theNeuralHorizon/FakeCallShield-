import assert from 'node:assert/strict';
import { test } from 'node:test';
import { captureOne, isSilent, parseWav, type Recorder } from '../engine/pcm';

const RATE = 16000;
const samples = Int16Array.from({ length: 480 }, (_, i) => Math.round(8000 * Math.sin(i / 5)));
const asFloats = Array.from(samples, (s) => s / 32768);
const base64 = Buffer.from(samples.buffer).toString('base64');

/** A WAV file, with an extra chunk before the audio as iOS writes. */
function wav({ format = 1, channels = 1, rate = RATE, bits = 16 } = {}): ArrayBuffer {
  const chunk = (id: string, body: Buffer) => {
    const size = Buffer.alloc(4);
    size.writeUInt32LE(body.length);
    return Buffer.concat([Buffer.from(id), size, body]);
  };
  const fmt = Buffer.alloc(16);
  fmt.writeUInt16LE(format, 0);
  fmt.writeUInt16LE(channels, 2);
  fmt.writeUInt32LE(rate, 4);
  fmt.writeUInt16LE(bits, 14);
  const file = chunk('RIFF', Buffer.concat([
    Buffer.from('WAVE'),
    chunk('fmt ', fmt),
    chunk('FLLR', Buffer.from('data padding')),
    chunk('data', Buffer.from(samples.buffer)),
  ]));
  return new Uint8Array(file).buffer;
}

test('reads the samples of a WAV file', () => {
  assert.deepEqual(Array.from(parseWav(wav(), RATE)), asFloats);
});

test('refuses compressed audio instead of judging it as sound', () => {
  const mp4 = Buffer.concat([Buffer.from([0, 0, 0, 24]), Buffer.from('ftyp3gp4'), Buffer.alloc(4000, 7)]);
  assert.throws(() => parseWav(new Uint8Array(mp4).buffer, RATE), /not a WAV file/);
  assert.throws(() => parseWav(new ArrayBuffer(0), RATE), /not a WAV file/);
});

test('refuses a WAV file in another format', () => {
  for (const other of [{ rate: 44100 }, { channels: 2 }, { bits: 8 }])
    assert.throws(() => parseWav(wav(other), RATE), /not 16-bit mono/);
});

test('only an empty or muted recording counts as silent', () => {
  assert.ok(isSilent(new Float32Array(48000)));
  assert.ok(isSilent(new Float32Array(0)));
  assert.ok(!isSilent(parseWav(wav(), RATE)));
});

function fakeRecorder(overrides: Partial<Recorder> = {}) {
  const log: string[] = [];
  let listener: ((chunk: string) => void) | undefined;
  const recorder: Recorder = {
    start: async () => { log.push('start'); setTimeout(() => listener?.(base64), 5); },
    stop: async () => { log.push('stop'); },
    onChunk: (l) => { listener = l; return { remove: () => { listener = undefined; log.push('remove'); } }; },
    inUse: () => false,
    ...overrides,
  };
  return { recorder, log };
}

test('a scan takes one chunk and releases the microphone', async () => {
  const { recorder, log } = fakeRecorder();
  assert.deepEqual(Array.from(await captureOne(recorder, 1000)), asFloats);
  assert.deepEqual(log, ['start', 'remove', 'stop']);
});

test('a scan leaves the recorder running for live analysis', async () => {
  const { recorder, log } = fakeRecorder({ inUse: () => true });
  await captureOne(recorder, 1000);
  assert.ok(!log.includes('stop'));
});

test('the microphone is released when it never delivers or cannot start', async () => {
  const mute = fakeRecorder({ start: async () => {} });
  await assert.rejects(captureOne(mute.recorder, 20), /No audio arrived/);
  assert.deepEqual(mute.log, ['remove', 'stop']);

  const blocked = fakeRecorder({ start: async () => { throw new Error('No audio source available'); } });
  await assert.rejects(captureOne(blocked.recorder, 1000), /No audio source/);
  assert.deepEqual(blocked.log, ['remove', 'stop']);
});
