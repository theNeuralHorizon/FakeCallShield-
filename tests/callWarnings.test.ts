import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

let log: string[] = [];
let answer = 'granted';
let shown = true;
let stored: string | null = null;
const Platform = { OS: 'android', Version: 34 };

mock.module('react-native', {
  namedExports: {
    Platform,
    Linking: { openSettings: async () => void log.push('open settings') },
    NativeEventEmitter: class {},
    PermissionsAndroid: {
      PERMISSIONS: { POST_NOTIFICATIONS: 'notifications' },
      request: async (permission: string) => {
        log.push(`ask ${permission}`);
        await new Promise(done => setTimeout(done, 5));
        log.push('answered');
        return answer;
      },
    },
    NativeModules: {
      CallScreeningModule: {
        requestCallScreeningRole: async () => { log.push('ask role'); return 'requested'; },
        canShowWarnings: async () => shown,
        setMonitoring: (enabled: boolean) => void log.push(`monitoring ${enabled}`),
      },
    },
  },
});
mock.module('@react-native-async-storage/async-storage', {
  defaultExport: {
    getItem: async (key: string) => (key === '@fakecall_monitoring' ? stored : null),
    setItem: async (_key: string, value: string) => { stored = value; },
  },
});

// Loaded here so that they get the modules above.
const { allowWarnings, requestCallScreeningRole } =
  require('../engine/callScreening') as typeof import('../engine/callScreening');
const { useCallEventsStore } = require('../store/callEventsStore') as typeof import('../store/callEventsStore');

beforeEach(() => {
  log = [];
  answer = 'granted';
  shown = true;
  stored = null;
  Platform.Version = 34;
});

test('asks for notifications before the screening role, one dialog at a time', async () => {
  assert.equal(await requestCallScreeningRole(), 'requested');
  assert.deepEqual(log, ['ask notifications', 'answered', 'ask role']);
});

test('refusing notifications does not block call screening', async () => {
  answer = 'denied';
  assert.equal(await requestCallScreeningRole(), 'requested');
});

test('older Android versions are not asked for a permission they do not have', async () => {
  Platform.Version = 32;
  await requestCallScreeningRole();
  assert.deepEqual(log, ['ask role']);
});

test('opens the settings only when Android no longer asks', async () => {
  shown = false;
  answer = 'denied';
  assert.equal(await allowWarnings(), false);
  assert.ok(!log.includes('open settings'));

  answer = 'never_ask_again';
  await allowWarnings();
  assert.ok(log.includes('open settings'));
});

test('the native service learns the monitoring switch on every start and change', async () => {
  stored = 'true';
  await useCallEventsStore.getState().load();
  await useCallEventsStore.getState().setMonitoringEnabled(false);
  assert.deepEqual(log, ['monitoring true', 'monitoring false']);
});
