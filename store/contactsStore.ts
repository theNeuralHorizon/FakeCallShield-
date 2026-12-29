// store/contactsStore.ts
// Zustand store for contacts management — follows settingsStore.ts pattern.

import { create } from 'zustand';
import { syncTrustedContactsToNative } from '../engine/callScreening';
import {
  loadAllContacts,
  setContactTrusted,
  getTrustedPhoneNumbers,
  type AppContact,
} from '../engine/contacts';

interface ContactsState {
  contacts: AppContact[];
  loading: boolean;
  permissionGranted: boolean;
  searchQuery: string;

  loadContacts: (askPermission?: boolean) => Promise<void>;
  toggleTrusted: (contactId: string) => Promise<void>;
  setSearchQuery: (query: string) => void;

  // Derived
  filteredContacts: () => AppContact[];
  trustedCount: () => number;
  trustedPhoneNumbers: () => string[];
}

// Only call this with a list that was really loaded. The service keeps the last
// list it got, also while the app is closed, so an empty one switches it off.
function syncTrusted(contacts: AppContact[]) {
  const nameByNumber: Record<string, string> = {};
  for (const c of contacts) {
    if (!c.isTrusted) continue;
    for (const num of c.normalizedNumbers) nameByNumber[num] = c.name;
  }
  syncTrustedContactsToNative(Object.keys(nameByNumber), nameByNumber);
}

export const useContactsStore = create<ContactsState>((set, get) => ({
  contacts: [],
  loading: false,
  permissionGranted: false,
  searchQuery: '',

  loadContacts: async (askPermission = true) => {
    set({ loading: true });
    try {
      const contacts = await loadAllContacts(askPermission);
      set({ contacts, permissionGranted: true, loading: false });
      syncTrusted(contacts);
    } catch (e: any) {
      set({
        loading: false,
        permissionGranted: e.message !== 'Contacts permission denied',
      });
    }
  },

  toggleTrusted: async (contactId: string) => {
    const contact = get().contacts.find(c => c.id === contactId);
    if (!contact) return;

    const newTrusted = !contact.isTrusted;
    await setContactTrusted(contactId, newTrusted);

    const contacts = get().contacts.map(c =>
      c.id === contactId ? { ...c, isTrusted: newTrusted } : c
    );
    set({ contacts });
    syncTrusted(contacts);
  },

  setSearchQuery: (query: string) => set({ searchQuery: query }),

  filteredContacts: () => {
    const { contacts, searchQuery } = get();
    if (!searchQuery.trim()) return contacts;
    const q = searchQuery.toLowerCase();
    return contacts.filter(c =>
      c.name.toLowerCase().includes(q) ||
      c.phoneNumbers.some(p => p.includes(q))
    );
  },

  trustedCount: () => {
    return get().contacts.filter(c => c.isTrusted).length;
  },

  trustedPhoneNumbers: () => {
    return getTrustedPhoneNumbers();
  },
}));
