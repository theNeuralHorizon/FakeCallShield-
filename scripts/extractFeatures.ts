// scripts/extractFeatures.ts
// Computes training features with the engine the app ships, so training and the
// app can never disagree about what a feature means.
//
//   npx tsx scripts/extractFeatures.ts <folder from ml/build_clips.py> [part] [parts]
//
// Reads clips.f32 and writes features.<part>. Run several parts at once to use
// more processor cores.

import { closeSync, fstatSync, openSync, readSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { extractFeatureVector } from '../engine/mfcc';

const SAMPLES = 48000;
const BYTES = SAMPLES * 4;

const [dir, part = '0', parts = '1'] = process.argv.slice(2);
if (!dir) {
  console.error('usage: npx tsx scripts/extractFeatures.ts <folder> [part] [parts]');
  process.exit(2);
}

const file = openSync(join(dir, 'clips.f32'), 'r');
const clips = fstatSync(file).size / BYTES;
if (!Number.isInteger(clips)) throw new Error('clips.f32 is incomplete, run ml/build_clips.py again');

const from = Math.floor((clips * +part) / +parts);
const to = Math.floor((clips * (+part + 1)) / +parts);
const signal = new Float32Array(SAMPLES);
const bytes = Buffer.from(signal.buffer);
const rows: Float32Array[] = [];
for (let i = from; i < to; i++) {
  readSync(file, bytes, 0, BYTES, i * BYTES);
  // slice(): the engine caches by array identity
  rows.push(extractFeatureVector(signal.slice()));
}
closeSync(file);
writeFileSync(join(dir, `features.${part}`), Buffer.concat(rows.map((r) => Buffer.from(r.buffer))));
console.log(`part ${part}: ${rows.length} clips`);
