// app/(tabs)/contacts.tsx
import React, { useEffect, useState } from 'react';
import {
  View, Text, StyleSheet, FlatList, Switch,
  TextInput, TouchableOpacity, Dimensions,
} from 'react-native';
import { theme } from '../../constants/theme';
import { useContactsStore } from '../../store/contactsStore';
import type { AppContact } from '../../engine/contacts';

const { width: SW } = Dimensions.get('window');

// ─── Contact Row ─────────────────────────────────────────────────────────
function ContactRow({
  contact, onToggle,
}: {
  contact: AppContact;
  onToggle: (id: string) => void;
}) {
  const primaryNumber = contact.phoneNumbers[0] ?? '';

  return (
    <View style={[
      styles.contactCard,
      contact.isTrusted && styles.contactCardTrusted,
    ]}>
      <View style={styles.contactAvatar}>
        <Text style={[
          styles.avatarText,
          { color: contact.isTrusted ? theme.colors.real : theme.colors.textMuted },
        ]}>
          {contact.name.charAt(0).toUpperCase()}
        </Text>
      </View>

      <View style={styles.contactInfo}>
        <Text style={styles.contactName} numberOfLines={1}>{contact.name}</Text>
        <Text style={styles.contactNumber} numberOfLines={1}>{primaryNumber}</Text>
        {contact.phoneNumbers.length > 1 && (
          <Text style={styles.contactExtra}>
            +{contact.phoneNumbers.length - 1} more
          </Text>
        )}
      </View>

      <View style={styles.trustToggle}>
        <Text style={[
          styles.trustLabel,
          { color: contact.isTrusted ? theme.colors.real : theme.colors.textMuted },
        ]}>
          {contact.isTrusted ? 'TRUSTED' : 'UNTRUSTED'}
        </Text>
        <Switch
          value={contact.isTrusted}
          onValueChange={() => onToggle(contact.id)}
          trackColor={{ false: theme.colors.border, true: theme.colors.real + '60' }}
          thumbColor={contact.isTrusted ? theme.colors.real : theme.colors.textMuted}
        />
      </View>
    </View>
  );
}

// ─── Permission Banner ───────────────────────────────────────────────────
function PermissionBanner({ onRequest }: { onRequest: () => void }) {
  return (
    <View style={styles.permissionBanner}>
      <Text style={styles.permissionIcon}>◇</Text>
      <Text style={styles.permissionTitle}>Contacts Access Required</Text>
      <Text style={styles.permissionDesc}>
        Grant access to your contacts so FakeCall Shield can detect
        calls impersonating people you know.
      </Text>
      <TouchableOpacity style={styles.permissionButton} onPress={onRequest}>
        <Text style={styles.permissionButtonText}>GRANT ACCESS</Text>
      </TouchableOpacity>
      <Text style={styles.permissionNote}>
        Contact data never leaves your device.
      </Text>
    </View>
  );
}

// ─── Empty State ─────────────────────────────────────────────────────────
function EmptyState() {
  return (
    <View style={styles.empty}>
      <Text style={styles.emptyIcon}>◇</Text>
      <Text style={styles.emptyTitle}>No contacts found</Text>
      <Text style={styles.emptySubtitle}>
        Contacts with phone numbers will appear here.
      </Text>
    </View>
  );
}

// ─── Main Screen ─────────────────────────────────────────────────────────
export default function ContactsScreen() {
  const {
    contacts, loading, permissionGranted, searchQuery,
    loadContacts, toggleTrusted, setSearchQuery,
    filteredContacts, trustedCount,
  } = useContactsStore();

  useEffect(() => {
    loadContacts();
  }, []);

  const filtered = filteredContacts();
  const trusted = trustedCount();

  if (!permissionGranted && !loading) {
    return (
      <View style={styles.container}>
        <View style={styles.header}>
          <Text style={styles.headerLabel}>TRUSTED</Text>
          <Text style={styles.headerTitle}>CONTACTS</Text>
        </View>
        <PermissionBanner onRequest={() => loadContacts()} />
      </View>
    );
  }

  return (
    <View style={styles.container}>
      {/* Header */}
      <View style={styles.header}>
        <View>
          <Text style={styles.headerLabel}>TRUSTED</Text>
          <Text style={styles.headerTitle}>CONTACTS</Text>
        </View>
        <View style={styles.headerBadge}>
          <Text style={styles.headerBadgeText}>{trusted} PROTECTED</Text>
        </View>
      </View>

      {/* Search */}
      <View style={styles.searchContainer}>
        <TextInput
          style={styles.searchInput}
          placeholder="Search contacts…"
          placeholderTextColor={theme.colors.textMuted}
          value={searchQuery}
          onChangeText={setSearchQuery}
          autoCapitalize="none"
          autoCorrect={false}
        />
        {searchQuery.length > 0 && (
          <TouchableOpacity
            style={styles.searchClear}
            onPress={() => setSearchQuery('')}
          >
            <Text style={styles.searchClearText}>✕</Text>
          </TouchableOpacity>
        )}
      </View>

      {/* Stats */}
      <View style={styles.statsRow}>
        <View style={styles.statItem}>
          <Text style={styles.statNumber}>{contacts.length}</Text>
          <Text style={styles.statDesc}>TOTAL</Text>
        </View>
        <View style={[styles.statItem, styles.statDivider]}>
          <Text style={[styles.statNumber, { color: theme.colors.real }]}>{trusted}</Text>
          <Text style={styles.statDesc}>TRUSTED</Text>
        </View>
        <View style={styles.statItem}>
          <Text style={[styles.statNumber, { color: theme.colors.textSecondary }]}>
            {contacts.length - trusted}
          </Text>
          <Text style={styles.statDesc}>UNPROTECTED</Text>
        </View>
      </View>

      {/* Contact List */}
      {loading ? (
        <View style={styles.empty}>
          <Text style={styles.emptyTitle}>Loading contacts…</Text>
        </View>
      ) : filtered.length === 0 ? (
        <EmptyState />
      ) : (
        <FlatList
          data={filtered}
          keyExtractor={item => item.id}
          renderItem={({ item }) => (
            <ContactRow contact={item} onToggle={toggleTrusted} />
          )}
          contentContainerStyle={styles.list}
          showsVerticalScrollIndicator={false}
        />
      )}
    </View>
  );
}

// ─── Styles ──────────────────────────────────────────────────────────────
const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: theme.colors.bg,
  },
  header: {
    paddingTop: 56,
    paddingBottom: 16,
    paddingHorizontal: 24,
    backgroundColor: theme.colors.bgDeep,
    borderBottomWidth: 1,
    borderBottomColor: theme.colors.border,
    flexDirection: 'row',
    alignItems: 'flex-end',
    justifyContent: 'space-between',
  },
  headerLabel: {
    fontFamily: theme.fonts.mono,
    fontSize: 10,
    letterSpacing: 4,
    color: theme.colors.accent,
  },
  headerTitle: {
    fontFamily: theme.fonts.mono,
    fontSize: 24,
    fontWeight: '700',
    color: theme.colors.textPrimary,
    letterSpacing: 3,
  },
  headerBadge: {
    borderWidth: 1,
    borderColor: theme.colors.real,
    borderRadius: theme.radius.sm,
    paddingHorizontal: 10,
    paddingVertical: 4,
    marginBottom: 4,
  },
  headerBadgeText: {
    fontFamily: theme.fonts.mono,
    fontSize: 9,
    color: theme.colors.real,
    letterSpacing: 1.5,
    fontWeight: '700',
  },
  // Search
  searchContainer: {
    paddingHorizontal: 16,
    paddingVertical: 12,
    position: 'relative',
  },
  searchInput: {
    backgroundColor: theme.colors.surface,
    borderRadius: theme.radius.md,
    borderWidth: 1,
    borderColor: theme.colors.border,
    paddingHorizontal: 16,
    paddingVertical: 12,
    fontFamily: theme.fonts.mono,
    fontSize: 13,
    color: theme.colors.textPrimary,
    letterSpacing: 0.5,
  },
  searchClear: {
    position: 'absolute',
    right: 28,
    top: 0,
    bottom: 0,
    justifyContent: 'center',
  },
  searchClearText: {
    color: theme.colors.textMuted,
    fontSize: 16,
    padding: 8,
  },
  // Stats
  statsRow: {
    flexDirection: 'row',
    backgroundColor: theme.colors.surface,
    borderBottomWidth: 1,
    borderBottomColor: theme.colors.border,
    paddingVertical: 12,
  },
  statItem: {
    flex: 1,
    alignItems: 'center',
    gap: 2,
  },
  statDivider: {
    borderLeftWidth: 1,
    borderRightWidth: 1,
    borderColor: theme.colors.border,
  },
  statNumber: {
    fontFamily: theme.fonts.mono,
    fontSize: 20,
    fontWeight: '700',
    color: theme.colors.textPrimary,
  },
  statDesc: {
    fontFamily: theme.fonts.mono,
    fontSize: 7,
    letterSpacing: 1.5,
    color: theme.colors.textSecondary,
  },
  // List
  list: {
    padding: 16,
    gap: 8,
    paddingBottom: 32,
  },
  // Contact Card
  contactCard: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: theme.colors.surface,
    borderRadius: theme.radius.md,
    padding: 14,
    borderWidth: 1,
    borderColor: theme.colors.border,
    gap: 12,
  },
  contactCardTrusted: {
    borderColor: theme.colors.real + '40',
  },
  contactAvatar: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: theme.colors.bg,
    justifyContent: 'center',
    alignItems: 'center',
    borderWidth: 1,
    borderColor: theme.colors.border,
  },
  avatarText: {
    fontFamily: theme.fonts.mono,
    fontSize: 16,
    fontWeight: '700',
  },
  contactInfo: {
    flex: 1,
    gap: 2,
  },
  contactName: {
    fontFamily: theme.fonts.mono,
    fontSize: 13,
    fontWeight: '600',
    color: theme.colors.textPrimary,
    letterSpacing: 0.3,
  },
  contactNumber: {
    fontFamily: theme.fonts.mono,
    fontSize: 11,
    color: theme.colors.textSecondary,
  },
  contactExtra: {
    fontFamily: theme.fonts.mono,
    fontSize: 9,
    color: theme.colors.textMuted,
  },
  trustToggle: {
    alignItems: 'center',
    gap: 4,
  },
  trustLabel: {
    fontFamily: theme.fonts.mono,
    fontSize: 7,
    letterSpacing: 1,
    fontWeight: '700',
  },
  // Permission
  permissionBanner: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 48,
    gap: 16,
  },
  permissionIcon: {
    fontSize: 64,
    color: theme.colors.accent,
  },
  permissionTitle: {
    fontFamily: theme.fonts.mono,
    fontSize: 16,
    fontWeight: '700',
    color: theme.colors.textPrimary,
    letterSpacing: 1,
    textAlign: 'center',
  },
  permissionDesc: {
    fontFamily: theme.fonts.body,
    fontSize: 13,
    color: theme.colors.textSecondary,
    textAlign: 'center',
    lineHeight: 20,
  },
  permissionButton: {
    backgroundColor: theme.colors.accent,
    borderRadius: theme.radius.full,
    paddingHorizontal: 32,
    paddingVertical: 14,
  },
  permissionButtonText: {
    fontFamily: theme.fonts.mono,
    fontSize: 13,
    fontWeight: '700',
    color: '#000',
    letterSpacing: 2,
  },
  permissionNote: {
    fontFamily: theme.fonts.body,
    fontSize: 11,
    color: theme.colors.textMuted,
    textAlign: 'center',
  },
  // Empty
  empty: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    gap: 16,
    paddingHorizontal: 48,
  },
  emptyIcon: {
    fontSize: 64,
    color: theme.colors.textMuted,
  },
  emptyTitle: {
    fontFamily: theme.fonts.mono,
    fontSize: 18,
    fontWeight: '700',
    color: theme.colors.textSecondary,
    letterSpacing: 2,
  },
  emptySubtitle: {
    fontFamily: theme.fonts.body,
    fontSize: 13,
    color: theme.colors.textMuted,
    textAlign: 'center',
    lineHeight: 20,
  },
});
