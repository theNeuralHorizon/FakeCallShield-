// store/callEventsStore.ts
// Zustand store for call screening events — follows settingsStore.ts pattern.

import { create } from 'zustand';
import AsyncStorage from '@react-native-async-storage/async-storage';
import type { RiskLevel, Recommendation } from '../engine/riskScoring';
import { syncMonitoringToNative } from '../engine/callScreening';

const EVENTS_KEY = '@fakecall_call_events';
const MONITORING_KEY = '@fakecall_monitoring';
const MAX_EVENTS = 200;

export interface CallScreenEvent {
  id: string;
  timestamp: number;
  phoneNumber: string;
  contactName?: string;
  isContactMatch: boolean;
  verificationStatus: 'PASSED' | 'FAILED' | 'NOT_VERIFIED';
  riskLevel: RiskLevel;
  riskScore: number;
  reasons: string[];
  recommendation: Recommendation;
}

interface CallEventsState {
  events: CallScreenEvent[];
  monitoringEnabled: boolean;
  loading: boolean;

  load: () => Promise<void>;
  addEvent: (event: CallScreenEvent) => Promise<void>;
  clearEvents: () => Promise<void>;
  deleteEvent: (id: string) => Promise<void>;
  setMonitoringEnabled: (enabled: boolean) => Promise<void>;

  // Derived
  recentEvents: (count?: number) => CallScreenEvent[];
  spoofedCount: () => number;
}

function makeId(): string {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

export const useCallEventsStore = create<CallEventsState>((set, get) => ({
  events: [],
  monitoringEnabled: false,
  loading: true,

  load: async () => {
    try {
      const [eventsRaw, monitoringRaw] = await Promise.all([
        AsyncStorage.getItem(EVENTS_KEY),
        AsyncStorage.getItem(MONITORING_KEY),
      ]);
      set({
        events: eventsRaw ? JSON.parse(eventsRaw) : [],
        monitoringEnabled: monitoringRaw === 'true',
        loading: false,
      });
      syncMonitoringToNative(monitoringRaw === 'true');
    } catch {
      set({ loading: false });
    }
  },

  addEvent: async (event: CallScreenEvent) => {
    const eventWithId = { ...event, id: event.id || makeId() };
    const next = [eventWithId, ...get().events].slice(0, MAX_EVENTS);
    set({ events: next });
    await AsyncStorage.setItem(EVENTS_KEY, JSON.stringify(next));
  },

  clearEvents: async () => {
    set({ events: [] });
    await AsyncStorage.removeItem(EVENTS_KEY);
  },

  deleteEvent: async (id: string) => {
    const next = get().events.filter(e => e.id !== id);
    set({ events: next });
    await AsyncStorage.setItem(EVENTS_KEY, JSON.stringify(next));
  },

  setMonitoringEnabled: async (enabled: boolean) => {
    set({ monitoringEnabled: enabled });
    syncMonitoringToNative(enabled);
    await AsyncStorage.setItem(MONITORING_KEY, enabled.toString());
  },

  recentEvents: (count = 5) => {
    return get().events.slice(0, count);
  },

  spoofedCount: () => {
    return get().events.filter(e => e.riskLevel === 'SPOOFED').length;
  },
}));
