// store/settingsStore.ts
import { create } from 'zustand';
import AsyncStorage from '@react-native-async-storage/async-storage';

interface SettingsState {
  threshold:       number;  // 0.3–0.7, default 0.5
  autoScan:        boolean;
  hapticFeedback:  boolean;
  soundAlert:      boolean;
  setThreshold:    (v: number) => void;
  setAutoScan:     (v: boolean) => void;
  setHapticFeedback:(v: boolean) => void;
  setSoundAlert:   (v: boolean) => void;
  load:            () => Promise<void>;
}

const SETTINGS_KEY = '@fakecall_settings';

export const useSettingsStore = create<SettingsState>((set, get) => ({
  threshold:      0.5,
  autoScan:       false,
  hapticFeedback: true,
  soundAlert:     true,

  setThreshold: (v) => {
    set({ threshold: v });
    AsyncStorage.setItem(SETTINGS_KEY, JSON.stringify({ ...get(), threshold: v }));
  },
  setAutoScan: (v) => {
    set({ autoScan: v });
    AsyncStorage.setItem(SETTINGS_KEY, JSON.stringify({ ...get(), autoScan: v }));
  },
  setHapticFeedback: (v) => {
    set({ hapticFeedback: v });
    AsyncStorage.setItem(SETTINGS_KEY, JSON.stringify({ ...get(), hapticFeedback: v }));
  },
  setSoundAlert: (v) => {
    set({ soundAlert: v });
    AsyncStorage.setItem(SETTINGS_KEY, JSON.stringify({ ...get(), soundAlert: v }));
  },
  load: async () => {
    try {
      const raw = await AsyncStorage.getItem(SETTINGS_KEY);
      if (raw) {
        const saved = JSON.parse(raw);
        set({
          threshold:      saved.threshold      ?? 0.5,
          autoScan:       saved.autoScan       ?? false,
          hapticFeedback: saved.hapticFeedback ?? true,
          soundAlert:     saved.soundAlert     ?? true,
        });
      }
    } catch {}
  },
}));
