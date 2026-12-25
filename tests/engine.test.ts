// Guards the detector the app ships. The scores below were recorded from the
// current engine and weights; they show that nothing changed by accident, not
// that the detector is right. Accuracy on speech is measured with
// scripts/evaluate.ts. After retraining on purpose, run with PRINT=1 and copy
// the new scores in.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { extractFeatureVector } from '../engine/mfcc';
import { getModelInfo, runInference } from '../engine/inference';

const RATE = 16000;
const N = 3 * RATE;

/** Same numbers on every machine, unlike Math.random. */
function noise(seed: number): () => number {
  let s = seed;
  return () => {
    s = (Math.imul(s, 1103515245) + 12345) >>> 0;
    return (s / 2 ** 32) * 2 - 1;
  };
}

/** A buzzy tone with a wandering pitch, vowel-like overtones and some breath. */
function voiceLike(pitch: number, wander: number, breath: number): Float32Array {
  const next = noise(pitch);
  let phase = 0;
  return Float32Array.from({ length: N }, (_, i) => {
    const t = i / RATE;
    phase += (2 * Math.PI * pitch * (1 + wander * Math.sin(2 * Math.PI * 3 * t))) / RATE;
    let x = 0;
    for (let k = 1; k <= 12; k++) x += Math.sin(k * phase) / k;
    return 0.2 * x * (0.6 + 0.4 * Math.sin(2 * Math.PI * 4 * t)) + breath * next();
  });
}

const cases: [string, Float32Array, number][] = [
  ['steady tone', voiceLike(120, 0, 0.001), -9.8033],
  ['wandering tone', voiceLike(200, 0.08, 0.02), -0.2747],
  ['noise', voiceLike(90, 0, 0.5), -7.2662],
];

/** Log-odds of "fake": unlike p_fake it does not flatten out near 0 and 1. */
function score(signal: Float32Array): number {
  const { p_fake } = runInference(extractFeatureVector(signal));
  return Math.log(p_fake / (1 - p_fake));
}

test('the engine gives the recorded scores', () => {
  for (const [name, signal, expected] of cases) {
    const got = score(signal);
    if (process.env.PRINT) console.log(name, got.toFixed(4));
    else assert.ok(Math.abs(got - expected) < 0.01, `${name}: expected ${expected}, got ${got}`);
  }
});

test('an earlier clip does not change the score of a later one', () => {
  const [first, second] = [cases[0][1], cases[1][1]];
  const alone = score(first);
  score(second);
  assert.equal(score(first), alone);
});

test('silence gets a real score, not NaN', () => {
  const { p_fake } = runInference(extractFeatureVector(new Float32Array(N)));
  assert.ok(p_fake >= 0 && p_fake <= 1, `got ${p_fake}`);
});

test('the threshold sits at 0.5, where the screens expect it', () => {
  assert.ok(Math.abs(getModelInfo().calibration.optimal_threshold - 0.5) < 0.001);
});
