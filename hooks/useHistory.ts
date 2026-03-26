// hooks/useHistory.ts
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useState, useEffect, useCallback } from 'react';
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

export function useHistory() {
  const [records, setRecords] = useState<ScanRecord[]>([]);
  const [loading, setLoading] = useState(true);

  // Load on mount
  useEffect(() => {
    AsyncStorage.getItem(STORAGE_KEY)
      .then(raw => {
        if (raw) setRecords(JSON.parse(raw));
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  const addRecord = useCallback(async (result: PipelineResult) => {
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
    const next = [rec, ...records].slice(0, MAX_RECORDS);
    setRecords(next);
    await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    return rec;
  }, [records]);

  const deleteRecord = useCallback(async (id: string) => {
    const next = records.filter(r => r.id !== id);
    setRecords(next);
    await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  }, [records]);

  const clearAll = useCallback(async () => {
    setRecords([]);
    await AsyncStorage.removeItem(STORAGE_KEY);
  }, []);

  const todayStats = useCallback(() => {
    const today = new Date().toDateString();
    const todayRecs = records.filter(
      r => new Date(r.timestamp).toDateString() === today
    );
    return {
      total:     todayRecs.length,
      fakeCount: todayRecs.filter(r => r.label === 'FAKE').length,
    };
  }, [records]);

  return { records, loading, addRecord, deleteRecord, clearAll, todayStats };
}
