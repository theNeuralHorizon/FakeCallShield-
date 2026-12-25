// store/settingsStore.ts
import { create } from 'zustand';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { getModelInfo } from '../engine/inference';

interface SettingsState {
  threshold:       number;  // 0.05–0.7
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

// Use the model's calibrated optimal threshold as the default
const MODEL_DEFAULT_THRESHOLD =
  getModelInfo().calibration?.optimal_threshold ?? 0.5;

// Defaults shipped with earlier versions of the model
const PREVIOUS_DEFAULTS = [0.5, 0.18566875159740448];

export const useSettingsStore = create<SettingsState>((set, get) => ({
  threshold:      MODEL_DEFAULT_THRESHOLD,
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
        // Every toggle saves the threshold too, so a saved default does not mean the
        // user chose it. Replace defaults of earlier models with the current one.
        const savedThreshold = saved.threshold;
        const useCalibrated =
          savedThreshold === undefined || PREVIOUS_DEFAULTS.includes(savedThreshold);
        set({
          threshold:      useCalibrated ? MODEL_DEFAULT_THRESHOLD : savedThreshold,
          autoScan:       saved.autoScan       ?? false,
          hapticFeedback: saved.hapticFeedback ?? true,
          soundAlert:     saved.soundAlert     ?? true,
        });
      }
    } catch {}
  },
}));
