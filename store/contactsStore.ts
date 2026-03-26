// store/contactsStore.ts
// Zustand store for contacts management — follows settingsStore.ts pattern.

import { create } from 'zustand';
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

  loadContacts: () => Promise<void>;
  toggleTrusted: (contactId: string) => Promise<void>;
  setSearchQuery: (query: string) => void;

  // Derived
  filteredContacts: () => AppContact[];
  trustedCount: () => number;
  trustedPhoneNumbers: () => string[];
}

export const useContactsStore = create<ContactsState>((set, get) => ({
  contacts: [],
  loading: false,
  permissionGranted: false,
  searchQuery: '',

  loadContacts: async () => {
    set({ loading: true });
    try {
      const contacts = await loadAllContacts();
      set({ contacts, permissionGranted: true, loading: false });
    } catch (e: any) {
      set({
        loading: false,
        permissionGranted: e.message !== 'Contacts permission denied',
      });
    }
  },

  toggleTrusted: async (contactId: string) => {
    const { contacts } = get();
    const contact = contacts.find(c => c.id === contactId);
    if (!contact) return;

    const newTrusted = !contact.isTrusted;
    await setContactTrusted(contactId, newTrusted);

    set({
      contacts: contacts.map(c =>
        c.id === contactId ? { ...c, isTrusted: newTrusted } : c
      ),
    });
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
