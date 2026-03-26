// app/_layout.tsx
import { Stack } from 'expo-router';
import { useEffect, useState, useCallback } from 'react';
import { StatusBar } from 'expo-status-bar';
import { useSettingsStore } from '../store/settingsStore';
import { useCallEventsStore, type CallScreenEvent } from '../store/callEventsStore';
import { useContactsStore } from '../store/contactsStore';
import {
  subscribeToCallEvents,
  syncTrustedContactsToNative,
  isCallScreeningSupported,
} from '../engine/callScreening';
import { calculateRiskScore, type VerificationStatus } from '../engine/riskScoring';
import SpoofAlert from '../components/SpoofAlert';
import { theme } from '../constants/theme';

export default function RootLayout() {
  const loadSettings = useSettingsStore(s => s.load);
  const loadEvents = useCallEventsStore(s => s.load);
  const addEvent = useCallEventsStore(s => s.addEvent);
  const monitoringEnabled = useCallEventsStore(s => s.monitoringEnabled);
  const contacts = useContactsStore(s => s.contacts);

  const [spoofAlertVisible, setSpoofAlertVisible] = useState(false);
  const [spoofEvent, setSpoofEvent] = useState<CallScreenEvent | null>(null);

  // Load persisted state
  useEffect(() => {
    loadSettings();
    loadEvents();
  }, []);

  // Sync trusted contacts to native whenever contacts change
  useEffect(() => {
    if (!isCallScreeningSupported()) return;
    const trusted = contacts.filter(c => c.isTrusted);
    const phoneNumbers = trusted.flatMap(c => c.normalizedNumbers);
    const nameMap: Record<string, string> = {};
    for (const c of trusted) {
      for (const num of c.normalizedNumbers) {
        nameMap[num] = c.name;
      }
    }
    syncTrustedContactsToNative(phoneNumbers, nameMap);
  }, [contacts]);

  // Subscribe to native call screening events
  useEffect(() => {
    if (!isCallScreeningSupported()) return;

    const subscription = subscribeToCallEvents((nativeEvent) => {
      // Run through risk scoring engine
      const assessment = calculateRiskScore({
        verificationStatus: nativeEvent.verificationStatus as VerificationStatus,
        isContactMatch: nativeEvent.isContactMatch,
        isTrustedContact: nativeEvent.isContactMatch, // native only sends trusted contacts
        callHour: new Date(nativeEvent.timestamp).getHours(),
      });

      const event: CallScreenEvent = {
        id: Math.random().toString(36).slice(2) + Date.now().toString(36),
        timestamp: nativeEvent.timestamp,
        phoneNumber: nativeEvent.phoneNumber,
        contactName: nativeEvent.contactName,
        isContactMatch: nativeEvent.isContactMatch,
        verificationStatus: nativeEvent.verificationStatus,
        riskLevel: assessment.level,
        riskScore: assessment.score,
        reasons: assessment.reasons,
        recommendation: assessment.recommendation,
      };

      addEvent(event);

      // Show alert for SPOOFED or HIGH risk calls
      if (assessment.level === 'SPOOFED' || assessment.level === 'HIGH') {
        setSpoofEvent(event);
        setSpoofAlertVisible(true);
      }
    });

    return () => subscription.remove();
  }, [monitoringEnabled]);

  const handleDismissAlert = useCallback(() => {
    setSpoofAlertVisible(false);
    setSpoofEvent(null);
  }, []);

  return (
    <>
      <StatusBar style="light" backgroundColor={theme.colors.bgDeep} />
      <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: theme.colors.bg } }}>
        <Stack.Screen name="(tabs)" />
      </Stack>
      <SpoofAlert
        visible={spoofAlertVisible}
        event={spoofEvent}
        onDismiss={handleDismissAlert}
      />
    </>
  );
}
