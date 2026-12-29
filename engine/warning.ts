// engine/warning.ts
// Vibration and sound for a detected fake, as chosen in Settings.

import { Platform, Vibration } from 'react-native';
import { Audio } from 'expo-av';
import * as Haptics from 'expo-haptics';
import { useSettingsStore } from '../store/settingsStore';

let playing = false;

/** Never throws: a phone that cannot play the sound must still show the warning. */
export async function warnOfFake(vibration: number[]): Promise<void> {
  const { hapticFeedback, soundAlert } = useSettingsStore.getState();

  if (hapticFeedback && Platform.OS !== 'web') {
    Haptics.notificationAsync(Haptics.NotificationFeedbackType.Error).catch(() => {});
    if (Platform.OS === 'android') Vibration.vibrate(vibration);
  }
  if (soundAlert && !playing) await playSound();
}

async function playSound(): Promise<void> {
  playing = true;
  try {
    // After a scan, iOS stays in recording mode and would use the quiet earpiece.
    await Audio.setAudioModeAsync({ allowsRecordingIOS: false, playsInSilentModeIOS: true });
    const { sound } = await Audio.Sound.createAsync(require('../assets/alert.wav'));
    try {
      await new Promise<void>((resolve, reject) => {
        sound.setOnPlaybackStatusUpdate((status) => {
          if (status.isLoaded ? status.didJustFinish : status.error) resolve();
        });
        // Something else may take over the speaker, and then the end never comes.
        setTimeout(resolve, 3000);
        sound.playAsync().catch(reject);
      });
    } finally {
      await sound.unloadAsync();
    }
  } catch (e) {
    console.warn('Could not play the alert sound:', e);
  } finally {
    playing = false;
  }
}
