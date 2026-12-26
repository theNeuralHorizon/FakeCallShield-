// hooks/useHistory.ts
import AsyncStorage from '@react-native-async-storage/async-storage';
import { create } from 'zustand';
import type { PipelineResult } from '../engine/pipeline';

const STORAGE_KEY = '@fakecall_history';
const MAX_RECORDS = 100;

export interface ScanRecord {
  id:         string;
  timestamp:  number;   // Unix ms
  label:      'REAL' | 'FAKE';
  p_fake:     number;
  confidence: number;
  riskLevel:  string;
  reason:     string;
  durationMs: number;
}

function makeId(): string {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

interface HistoryState {
  records:      ScanRecord[];
  loading:      boolean;
  addRecord:    (result: PipelineResult) => Promise<ScanRecord>;
  deleteRecord: (id: string) => Promise<void>;
  clearAll:     () => Promise<void>;
  todayStats:   () => { total: number; fakeCount: number };
}

// One list for the whole app. With a copy per screen, new scans did not appear in
// an open History tab, and the next scan brought deleted ones back.
export const useHistory = create<HistoryState>((set, get) => {
  const loaded = AsyncStorage.getItem(STORAGE_KEY)
    .then(raw => {
      if (raw) set({ records: JSON.parse(raw) });
    })
    .catch(() => {})
    .finally(() => set({ loading: false }));

  const save = async (records: ScanRecord[]) => {
    set({ records });
    await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(records));
  };

  return {
    records: [],
    loading: true,

    addRecord: async (result) => {
      await loaded; // or a quick first scan would replace the saved list
      const rec: ScanRecord = {
        id:         makeId(),
        timestamp:  Date.now(),
        label:      result.label,
        p_fake:     result.p_fake,
        confidence: result.confidence,
        riskLevel:  result.riskLevel,
        reason:     result.reason,
        durationMs: result.durationMs,
      };
      await save([rec, ...get().records].slice(0, MAX_RECORDS));
      return rec;
    },

    deleteRecord: (id) => save(get().records.filter(r => r.id !== id)),

    clearAll: async () => {
      set({ records: [] });
      await AsyncStorage.removeItem(STORAGE_KEY);
    },

    todayStats: () => {
      const today = new Date().toDateString();
      const todayRecs = get().records.filter(
        r => new Date(r.timestamp).toDateString() === today
      );
      return {
        total:     todayRecs.length,
        fakeCount: todayRecs.filter(r => r.label === 'FAKE').length,
      };
    },
  };
});
