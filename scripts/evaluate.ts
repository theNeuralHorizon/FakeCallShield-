// scripts/evaluate.ts
// Runs the engine the app ships (engine/mfcc.ts + engine/inference.ts +
// assets/model_weights.json) on recordings you supply and counts its mistakes.
//
//   npx tsx scripts/evaluate.ts --real path/to/human --fake path/to/synthetic
//
// Input: 16 kHz mono WAV, 16-bit PCM or 32-bit float, at least 3 seconds.
// Each file is judged once, on its middle 3 seconds. Add --normalize to raise
// every window to full volume first, as the training data was. The app itself
// does not do this, so comparing both runs shows how much loudness matters.

import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { extractFeatureVector } from '../engine/mfcc';
import { getModelInfo, runInference } from '../engine/inference';

const SAMPLE_RATE = 16000;
const WINDOW = 3 * SAMPLE_RATE;

export function readWav(buf: Buffer): Float32Array {
  if (buf.toString('latin1', 0, 4) !== 'RIFF') throw new Error('not a WAV file');
  let format = 0, channels = 0, rate = 0, bits = 0;
  for (let at = 12; at + 8 <= buf.length; ) {
    const id = buf.toString('latin1', at, at + 4);
    const size = buf.readUInt32LE(at + 4);
    const body = at + 8;
    if (id === 'fmt ') {
      format = buf.readUInt16LE(body);
      channels = buf.readUInt16LE(body + 2);
      rate = buf.readUInt32LE(body + 4);
      bits = buf.readUInt16LE(body + 14);
    } else if (id === 'data') {
      if (channels !== 1 || rate !== SAMPLE_RATE) {
        throw new Error(`need 16 kHz mono, got ${rate} Hz with ${channels} channel(s)`);
      }
      const isFloat = format === 3 && bits === 32;
      if (!isFloat && !(format === 1 && bits === 16)) {
        throw new Error(`need 16-bit PCM or 32-bit float, got format ${format} with ${bits} bits`);
      }
      const n = Math.floor(Math.min(size, buf.length - body) / (bits / 8));
      return Float32Array.from({ length: n }, (_, i) =>
        isFloat ? buf.readFloatLE(body + i * 4) : buf.readInt16LE(body + i * 2) / 32768);
    }
    at = body + size + (size % 2);
  }
  throw new Error('no audio data found');
}

/** 95% Wilson interval, which stays sensible at 0% and 100%. */
export function wilson(hits: number, n: number): [number, number] {
  const z = 1.96, p = hits / n, d = 1 + (z * z) / n;
  const mid = (p + (z * z) / (2 * n)) / d;
  const half = (z / d) * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}

function toFullVolume(window: Float32Array): Float32Array {
  const peak = window.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  return peak > 0 ? window.map((x) => x / peak) : window;
}

function scoreFolder(dir: string, normalize: boolean): number[] {
  const scores: number[] = [];
  let skipped = 0;
  for (const name of readdirSync(dir).filter((f) => f.toLowerCase().endsWith('.wav')).sort()) {
    try {
      const signal = readWav(readFileSync(join(dir, name)));
      if (signal.length < WINDOW) throw new Error('shorter than 3 seconds');
      const start = Math.floor((signal.length - WINDOW) / 2);
      const window = signal.slice(start, start + WINDOW);
      scores.push(runInference(extractFeatureVector(normalize ? toFullVolume(window) : window)).p_fake);
    } catch (err) {
      skipped++;
      console.error(`skipped ${name}: ${(err as Error).message}`);
    }
  }
  if (skipped) console.error(`${skipped} file(s) skipped in ${dir}`);
  if (!scores.length) throw new Error(`no usable WAV files in ${dir}`);
  return scores;
}

function report(label: string, scores: number[], threshold: number): void {
  const flagged = scores.filter((p) => p >= threshold).length;
  const [lo, hi] = wilson(flagged, scores.length);
  const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
  const median = [...scores].sort((a, b) => a - b)[Math.floor(scores.length / 2)];
  console.log(
    `${label}: ${flagged} of ${scores.length} flagged as fake = ${pct(flagged / scores.length)} ` +
    `(95% interval ${pct(lo)} to ${pct(hi)}), median score ${median.toFixed(3)}`);
}

function main(args: string[]): void {
  const folders = (flag: string) => args.flatMap((a, i) => (args[i - 1] === flag ? [a] : []));
  const real = folders('--real'), fake = folders('--fake');
  const normalize = args.includes('--normalize');
  if (!real.length && !fake.length) {
    console.error('usage: npx tsx scripts/evaluate.ts --real <folder> --fake <folder> [--normalize]');
    process.exit(2);
  }
  const { optimal_threshold: threshold } = getModelInfo().calibration;
  console.log(`threshold ${threshold.toFixed(4)} (from assets/model_weights.json), volume ${normalize ? 'normalized' : 'as recorded'}`);
  for (const dir of real) report(`human     ${dir}`, scoreFolder(dir, normalize), threshold);
  for (const dir of fake) report(`synthetic ${dir}`, scoreFolder(dir, normalize), threshold);
}

if (process.argv[1]?.endsWith('evaluate.ts')) main(process.argv.slice(2));
