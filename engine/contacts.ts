// engine/contacts.ts
// Contact loading, normalization, and lookup for trusted contact verification.
// All processing on-device. Zero network calls.

import * as Contacts from 'expo-contacts';
import AsyncStorage from '@react-native-async-storage/async-storage';

const TRUSTED_KEY = '@fakecall_trusted_contacts';

export interface AppContact {
  id: string;
  name: string;
  phoneNumbers: string[];       // raw numbers from device
  normalizedNumbers: string[];  // normalized for matching
  isTrusted: boolean;
}

// ── Phone number normalization ──────────────────────────────────────────────
// Strips formatting, handles common country codes, produces a canonical form
// for reliable matching between contact book entries and caller ID numbers.
export function normalizePhoneNumber(raw: string): string {
  // Strip everything except digits and leading +
  let digits = raw.replace(/[^0-9+]/g, '');

  // Remove leading + and country code prefixes
  if (digits.startsWith('+91')) digits = digits.slice(3);      // India
  else if (digits.startsWith('+1')) digits = digits.slice(2);   // US/Canada
  else if (digits.startsWith('+44')) digits = digits.slice(3);  // UK
  else if (digits.startsWith('+')) digits = digits.slice(1);    // Other: strip +

  // If 11 digits starting with 1 (US), strip the leading 1
  if (digits.length === 11 && digits.startsWith('1')) {
    digits = digits.slice(1);
  }

  // If still has country code (91 for India, 10+ digits), strip it
  if (digits.length === 12 && digits.startsWith('91')) {
    digits = digits.slice(2);
  }

  return digits;
}

// ── In-memory lookup map ────────────────────────────────────────────────────
// Maps normalized phone number → AppContact for O(1) lookups during call screening
let contactsByNumber = new Map<string, AppContact>();
let allContacts: AppContact[] = [];
let trustedIds: Set<string> | undefined; // read from storage once, then kept here

export interface ContactLookupResult {
  matched: boolean;
  contact?: AppContact;
}

// ── Load trusted contact IDs from storage ───────────────────────────────────
async function loadTrustedIds(): Promise<Set<string>> {
  // A failed read must not look like "nobody is trusted": that would be sent on
  // to the screening service.
  if (!trustedIds) {
    const raw = await AsyncStorage.getItem(TRUSTED_KEY);
    trustedIds ??= new Set<string>(raw ? JSON.parse(raw) : []);
  }
  return trustedIds;
}

async function saveTrustedIds(ids: Set<string>): Promise<void> {
  await AsyncStorage.setItem(TRUSTED_KEY, JSON.stringify([...ids]));
}

// ── Load all contacts from device ───────────────────────────────────────────
export async function loadAllContacts(askPermission = true): Promise<AppContact[]> {
  const { status } = askPermission
    ? await Contacts.requestPermissionsAsync()
    : await Contacts.getPermissionsAsync();
  if (status !== 'granted') {
    throw new Error('Contacts permission denied');
  }

  const { data } = await Contacts.getContactsAsync({
    fields: [Contacts.Fields.PhoneNumbers, Contacts.Fields.Name],
    sort: Contacts.SortTypes.FirstName,
  });

  const trusted = await loadTrustedIds();
  contactsByNumber.clear();

  allContacts = data
    .filter((c): c is typeof c & { id: string } =>
      Boolean(c.id && c.phoneNumbers && c.phoneNumbers.length > 0 && c.name))
    .map(c => {
      const rawNumbers = (c.phoneNumbers ?? []).map(p => p.number ?? '').filter(Boolean);
      const normalized = rawNumbers.map(normalizePhoneNumber).filter(n => n.length >= 7);
      const contact: AppContact = {
        id: c.id,
        name: c.name ?? 'Unknown',
        phoneNumbers: rawNumbers,
        normalizedNumbers: normalized,
        isTrusted: trusted.has(c.id),
      };
      // Index by all normalized numbers
      for (const num of normalized) {
        contactsByNumber.set(num, contact);
      }
      return contact;
    });

  return allContacts;
}

// ── Lookup a phone number against trusted contacts ──────────────────────────
export function lookupPhoneNumber(phoneNumber: string): ContactLookupResult {
  const normalized = normalizePhoneNumber(phoneNumber);
  const contact = contactsByNumber.get(normalized);
  if (contact) {
    return { matched: true, contact };
  }

  // Try partial match (last 10 digits)
  const last10 = normalized.slice(-10);
  for (const [key, c] of contactsByNumber) {
    if (key.slice(-10) === last10) {
      return { matched: true, contact: c };
    }
  }

  return { matched: false };
}

// ── Trusted contact management ──────────────────────────────────────────────
export async function setContactTrusted(contactId: string, trusted: boolean): Promise<void> {
  const ids = await loadTrustedIds();
  if (trusted) {
    ids.add(contactId);
  } else {
    ids.delete(contactId);
  }
  await saveTrustedIds(ids);

  // Update in-memory contacts
  for (const c of allContacts) {
    if (c.id === contactId) {
      c.isTrusted = trusted;
    }
  }
}

export function getTrustedContacts(): AppContact[] {
  return allContacts.filter(c => c.isTrusted);
}

export function getTrustedPhoneNumbers(): string[] {
  return getTrustedContacts().flatMap(c => c.normalizedNumbers);
}

export function getAllContacts(): AppContact[] {
  return allContacts;
}

export function getContactCount(): number {
  return allContacts.length;
}

export function getTrustedCount(): number {
  return trustedIds?.size ?? 0;
}
