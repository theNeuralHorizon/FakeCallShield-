import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

const KEY = '@fakecall_trusted_contacts';
const disk = new Map<string, string>();
let permission = 'granted';
let asked = 0;
let readFails = false;
let slowRead: Promise<void> | undefined;
/** What the Android screening service was last told, kept across restarts. */
let service: string[] = [];

mock.module('react-native', {
  namedExports: {
    Platform: { OS: 'android' },
    NativeModules: {
      CallScreeningModule: { syncTrustedContacts: (numbers: string[]) => { service = numbers; } },
    },
    NativeEventEmitter: class {},
  },
});
mock.module('expo-contacts', {
  namedExports: {
    Fields: {},
    SortTypes: {},
    getPermissionsAsync: async () => ({ status: permission }),
    requestPermissionsAsync: async () => { asked++; return { status: permission }; },
    getContactsAsync: async () => {
      return {
        data: [
          { id: 'mum', name: 'Mum', phoneNumbers: [{ number: '+91 98765 43210' }] },
          { id: 'bank', name: 'Bank', phoneNumbers: [{ number: '+91 91234 56789' }] },
        ],
      };
    },
  },
});
mock.module('@react-native-async-storage/async-storage', {
  defaultExport: {
    getItem: async (key: string) => {
      if (readFails) throw new Error('disk');
      const value = disk.get(key) ?? null;
      await slowRead;
      return value;
    },
    setItem: async (key: string, value: string) => void disk.set(key, value),
  },
});

/** A fresh copy of the store, as after the app was closed and opened. */
function openApp() {
  for (const file of ['../store/contactsStore', '../engine/contacts', '../engine/callScreening'])
    delete require.cache[require.resolve(file)];
  const { useContactsStore } = require('../store/contactsStore') as typeof import('../store/contactsStore');
  return useContactsStore;
}

beforeEach(() => {
  disk.clear();
  disk.set(KEY, '["mum"]');
  permission = 'granted';
  asked = 0;
  readFails = false;
  slowRead = undefined;
  service = ['9876543210'];
});

test('trusted contacts reach the screening service at start, without a permission prompt', async () => {
  service = []; // left empty by an earlier version of the app
  await openApp().getState().loadContacts(false);
  assert.deepEqual(service, ['9876543210']);
  assert.equal(asked, 0);
});

test('the service keeps its list when contacts cannot be read', async () => {
  permission = 'denied';
  await openApp().getState().loadContacts(false);
  assert.deepEqual(service, ['9876543210']);

  permission = 'granted';
  readFails = true;
  await openApp().getState().loadContacts(false);
  assert.deepEqual(service, ['9876543210']);
  assert.equal(disk.get(KEY), '["mum"]');
});

test('trusting and untrusting a contact is passed on and survives a restart', async () => {
  let store = openApp();
  await store.getState().loadContacts();
  await store.getState().toggleTrusted('bank');
  assert.deepEqual([...service].sort(), ['9123456789', '9876543210']);
  await store.getState().toggleTrusted('mum');
  assert.deepEqual(service, ['9123456789']);

  store = openApp();
  await store.getState().loadContacts(false);
  assert.deepEqual(service, ['9123456789']);
});

test('a contact trusted while the list is loading again stays trusted', async () => {
  const store = openApp();
  await store.getState().loadContacts(false);
  let release = () => {};
  slowRead = new Promise((done) => { release = done; });
  const again = store.getState().loadContacts(); // opening the Contacts tab
  await new Promise(setImmediate);
  await store.getState().toggleTrusted('bank');
  release();
  await again;
  assert.equal(store.getState().trustedCount(), 2);
  assert.equal(service.length, 2);
});
