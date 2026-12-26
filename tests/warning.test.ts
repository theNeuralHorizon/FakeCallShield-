import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';

let log: string[] = [];
let permission = 'granted';
let startCapture = async () => 'MIC';
let playAsync = async () => {};
let finish = () => {};

mock.module('react-native', {
  namedExports: {
    Platform: { OS: 'android' },
    Vibration: { vibrate: () => log.push('vibrate') },
    NativeModules: {
      AudioCaptureModule: {
        startCapture: () => startCapture(),
        stopCapture: async () => void log.push('stop'),
      },
    },
    NativeEventEmitter: class {
      addListener(_event: string, listener: (data: { audioData: string }) => void) {
        log.push('listen');
        setTimeout(() => listener({ audioData: Buffer.alloc(2).toString('base64') }), 5);
        return { remove: () => log.push('unlisten') };
      }
    },
  },
});
mock.module('expo-haptics', {
  namedExports: {
    notificationAsync: async () => void log.push('haptic'),
    NotificationFeedbackType: { Error: 'error' },
  },
});
mock.module('expo-av', {
  namedExports: {
    Audio: {
      requestPermissionsAsync: async () => ({ status: permission }),
      setAudioModeAsync: async () => {},
      Sound: {
        createAsync: async () => ({
          sound: {
            setOnPlaybackStatusUpdate: (listener: (s: object) => void) => {
              finish = () => listener({ isLoaded: true, didJustFinish: true });
            },
            playAsync: async () => { log.push('play'); await playAsync(); },
            unloadAsync: async () => void log.push('unload'),
          },
        }),
      },
    },
  },
});
mock.module('@react-native-async-storage/async-storage', {
  defaultExport: { getItem: async () => null, setItem: async () => {} },
});
mock.module(pathToFileURL(resolve('assets/alert.wav')).href, { defaultExport: 1 });

// Loaded here so that they get the modules above.
const { warnOfFake } = require('../engine/warning') as typeof import('../engine/warning');
const { useSettingsStore } = require('../store/settingsStore') as typeof import('../store/settingsStore');
const { captureChunk, startStreaming, stopStreaming } =
  require('../engine/streamingPipeline') as typeof import('../engine/streamingPipeline');

const tick = () => new Promise((done) => setTimeout(done, 5));

beforeEach(() => {
  log = [];
  permission = 'granted';
  startCapture = async () => 'MIC';
  playAsync = async () => {};
  useSettingsStore.setState({ hapticFeedback: true, soundAlert: true });
});

test('a warning follows the sound and vibration settings', async () => {
  for (const [hapticFeedback, soundAlert, expected] of [
    [true, true, ['haptic', 'vibrate', 'play', 'unload']],
    [false, true, ['play', 'unload']],
    [true, false, ['haptic', 'vibrate']],
    [false, false, []],
  ] as const) {
    log = [];
    useSettingsStore.setState({ hapticFeedback, soundAlert });
    const warning = warnOfFake([0, 1]);
    await tick();
    finish();
    await warning;
    assert.deepEqual(log, expected);
  }
});

test('two warnings at once play one sound, and the next one plays again', async () => {
  const first = warnOfFake([0, 1]);
  await warnOfFake([0, 1]);
  await tick();
  finish();
  await first;
  assert.equal(log.filter((l) => l === 'play').length, 1);

  const next = warnOfFake([0, 1]);
  await tick();
  finish();
  await next;
  assert.equal(log.filter((l) => l === 'play').length, 2);
});

test('a phone that cannot play the sound still warns, now and next time', async () => {
  playAsync = async () => { throw new Error('audio focus was not granted'); };
  await warnOfFake([0, 1]);
  await warnOfFake([0, 1]);
  assert.deepEqual(log, ['haptic', 'vibrate', 'play', 'unload', 'haptic', 'vibrate', 'play', 'unload']);
});

test('live analysis says why it did not start, and lets go of the microphone', async () => {
  permission = 'denied';
  await assert.rejects(startStreaming(() => {}), /permission denied/);
  assert.deepEqual(log, []);

  permission = 'granted';
  startCapture = async () => { throw new Error('No audio source available'); };
  await assert.rejects(startStreaming(() => {}), /No audio source/);

  startCapture = async () => 'MIC';
  log = [];
  await captureChunk();
  assert.deepEqual(log, ['listen', 'unlisten', 'stop']);
});

test('starting live analysis twice listens once', async () => {
  await startStreaming(() => {});
  await startStreaming(() => {});
  await stopStreaming();
  assert.deepEqual(log, ['listen', 'unlisten', 'listen', 'unlisten', 'stop']);
});
