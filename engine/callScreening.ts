// engine/callScreening.ts
// TypeScript bridge to the native Android CallScreeningModule.
// Provides call screening role management, trusted contact sync,
// and event subscription for incoming call screening results.
// All processing on-device. Zero network calls.

import { Linking, NativeModules, NativeEventEmitter, PermissionsAndroid, Platform } from 'react-native';
import type { RiskLevel, Recommendation } from './riskScoring';

const { CallScreeningModule } = NativeModules;

export interface CallScreenEvent {
  phoneNumber: string;
  contactName?: string;
  isContactMatch: boolean;
  verificationStatus: 'PASSED' | 'FAILED' | 'NOT_VERIFIED';
  riskLevel: string;
  timestamp: number;
}

export interface CallScreenSubscription {
  remove: () => void;
}

const isAndroid = Platform.OS === 'android';

// ── Check if call screening is supported on this device ─────────────────
export function isCallScreeningSupported(): boolean {
  return isAndroid && CallScreeningModule != null;
}

// ── Request the ROLE_CALL_SCREENING from the system ─────────────────────
export async function requestCallScreeningRole(): Promise<
  'granted' | 'requested' | 'unsupported' | 'no_activity' | 'error'
> {
  if (!isCallScreeningSupported()) return 'unsupported';
  try {
    // Asked first and on its own, so that two system dialogs do not overlap.
    // Screening still works in the open app if the user says no.
    await requestWarningPermission();
    return await CallScreeningModule.requestCallScreeningRole();
  } catch {
    return 'error';
  }
}

// ── Warnings while the app is closed ────────────────────────────────────
// Android 13 and later show notifications only after the user allows them.
async function requestWarningPermission(): Promise<string> {
  if (Number(Platform.Version) < 33) return 'granted';
  try {
    return await PermissionsAndroid.request(PermissionsAndroid.PERMISSIONS.POST_NOTIFICATIONS);
  } catch {
    return 'denied';
  }
}

export async function canShowWarnings(): Promise<boolean> {
  if (!isCallScreeningSupported()) return false;
  try {
    return await CallScreeningModule.canShowWarnings();
  } catch {
    return false;
  }
}

// Android asks at most twice and older versions never ask, so fall back to its settings.
export async function allowWarnings(): Promise<boolean> {
  const answer = await requestWarningPermission();
  const allowed = await canShowWarnings();
  if (!allowed && answer !== 'denied') await Linking.openSettings();
  return allowed;
}

// ── Tell the native service whether monitoring is switched on ───────────
export function syncMonitoringToNative(enabled: boolean): void {
  if (!isCallScreeningSupported()) return;
  CallScreeningModule.setMonitoring(enabled);
}

// ── Check if call screening is currently active ─────────────────────────
export async function isCallScreeningActive(): Promise<boolean> {
  if (!isCallScreeningSupported()) return false;
  try {
    return await CallScreeningModule.isCallScreeningEnabled();
  } catch {
    return false;
  }
}

// ── Get detailed screening status ───────────────────────────────────────
export async function getScreeningStatus(): Promise<'active' | 'inactive' | 'unsupported' | 'error'> {
  if (!isCallScreeningSupported()) return 'unsupported';
  try {
    return await CallScreeningModule.getScreeningStatus();
  } catch {
    return 'error';
  }
}

// ── Sync trusted contacts to native SharedPreferences ───────────────────
// Must be called whenever the trusted contacts list changes so the
// native CallScreeningService has up-to-date data.
export function syncTrustedContactsToNative(
  phoneNumbers: string[],
  nameMap: Record<string, string>,
): void {
  if (!isCallScreeningSupported()) return;
  try {
    CallScreeningModule.syncTrustedContacts(phoneNumbers, nameMap);
  } catch (e) {
    console.warn('Failed to sync trusted contacts to native:', e);
  }
}

// ── Subscribe to call screening events ──────────────────────────────────
export function subscribeToCallEvents(
  callback: (event: CallScreenEvent) => void,
): CallScreenSubscription {
  if (!isCallScreeningSupported()) {
    return { remove: () => {} };
  }

  const emitter = new NativeEventEmitter(CallScreeningModule);
  const subscription = emitter.addListener('onCallScreened', (data: any) => {
    const event: CallScreenEvent = {
      phoneNumber: data.phoneNumber ?? '',
      contactName: data.contactName || undefined,
      isContactMatch: data.isContactMatch ?? false,
      verificationStatus: data.verificationStatus ?? 'NOT_VERIFIED',
      riskLevel: data.riskLevel ?? 'LOW',
      timestamp: data.timestamp ?? Date.now(),
    };
    callback(event);
  });

  return {
    remove: () => subscription.remove(),
  };
}
