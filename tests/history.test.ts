import assert from 'node:assert/strict';
import { mock, test } from 'node:test';
import type { PipelineResult } from '../engine/pipeline';

const KEY = '@fakecall_history';
const disk = new Map<string, string>([[KEY, JSON.stringify([{ id: 'old', timestamp: 0, label: 'REAL' }])]]);
mock.module('@react-native-async-storage/async-storage', {
  defaultExport: {
    getItem: async (key: string) => disk.get(key) ?? null,
    setItem: async (key: string, value: string) => void disk.set(key, value),
    removeItem: async (key: string) => void disk.delete(key),
  },
});

const scan = { label: 'FAKE', p_fake: 0.9, confidence: 0.9, riskLevel: 'HIGH', reason: '', durationMs: 1 } as PipelineResult;
const saved = (): string[] => JSON.parse(disk.get(KEY) ?? '[]').map((r: { id: string }) => r.id);

test('scans, deletions and saved history stay in step', async () => {
  // Loaded here so that it gets the storage above.
  const { useHistory } = require('../hooks/useHistory') as typeof import('../hooks/useHistory');

  // Straight after opening the app, before the saved list has been read.
  const first = await useHistory.getState().addRecord(scan);
  assert.deepEqual(saved(), [first.id, 'old']);

  await useHistory.getState().deleteRecord('old');
  const second = await useHistory.getState().addRecord(scan);
  assert.deepEqual(saved(), [second.id, first.id]);
  assert.deepEqual(useHistory.getState().records.map((r) => r.id), saved());
  assert.equal(useHistory.getState().todayStats().total, 2);

  await useHistory.getState().clearAll();
  const third = await useHistory.getState().addRecord(scan);
  assert.deepEqual(saved(), [third.id]);
});
