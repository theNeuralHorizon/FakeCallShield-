// components/SpoofAlert.tsx
// Full-screen alert overlay triggered when a spoofed contact call is detected.

import React, { useEffect, useRef } from 'react';
import {
  View, Text, StyleSheet, Modal, TouchableOpacity,
  Animated, Vibration, Platform, Dimensions,
} from 'react-native';
import * as Haptics from 'expo-haptics';
import { theme } from '../constants/theme';
import type { CallScreenEvent } from '../store/callEventsStore';

const { width: SW } = Dimensions.get('window');

interface SpoofAlertProps {
  visible: boolean;
  event: CallScreenEvent | null;
  onDismiss: () => void;
}

export default function SpoofAlert({ visible, event, onDismiss }: SpoofAlertProps) {
  const pulse = useRef(new Animated.Value(1)).current;
  const opacity = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    if (visible) {
      // Haptic + vibration
      Haptics.notificationAsync(Haptics.NotificationFeedbackType.Error);
      if (Platform.OS === 'android') {
        Vibration.vibrate([0, 500, 200, 500, 200, 500]);
      }

      // Fade in
      Animated.timing(opacity, {
        toValue: 1,
        duration: 200,
        useNativeDriver: true,
      }).start();

      // Pulsing animation
      Animated.loop(
        Animated.sequence([
          Animated.timing(pulse, { toValue: 1.05, duration: 600, useNativeDriver: true }),
          Animated.timing(pulse, { toValue: 1.00, duration: 600, useNativeDriver: true }),
        ])
      ).start();
    } else {
      pulse.stopAnimation();
      opacity.setValue(0);
    }
  }, [visible]);

  if (!event) return null;

  const verificationLabel =
    event.verificationStatus === 'FAILED' ? 'VERIFICATION FAILED'
    : event.verificationStatus === 'NOT_VERIFIED' ? 'NOT VERIFIED'
    : 'VERIFIED';

  return (
    <Modal visible={visible} transparent animationType="none" onRequestClose={onDismiss}>
      <Animated.View style={[styles.overlay, { opacity }]}>
        <Animated.View style={[styles.container, { transform: [{ scale: pulse }] }]}>
          {/* Warning icon */}
          <View style={styles.iconCircle}>
            <Text style={styles.icon}>⚠</Text>
          </View>

          {/* Title */}
          <Text style={styles.title}>SPOOFED CALL DETECTED</Text>

          {/* Contact info */}
          {event.contactName ? (
            <View style={styles.contactBox}>
              <Text style={styles.contactLabel}>IMPERSONATING</Text>
              <Text style={styles.contactName}>{event.contactName}</Text>
              <Text style={styles.contactNumber}>{event.phoneNumber}</Text>
            </View>
          ) : (
            <View style={styles.contactBox}>
              <Text style={styles.contactLabel}>SUSPICIOUS CALLER</Text>
              <Text style={styles.contactNumber}>{event.phoneNumber}</Text>
            </View>
          )}

          {/* Details */}
          <View style={styles.detailsBox}>
            <View style={styles.detailRow}>
              <Text style={styles.detailLabel}>STIR/SHAKEN</Text>
              <Text style={[styles.detailValue, {
                color: event.verificationStatus === 'FAILED' ? theme.colors.fake : theme.colors.warning,
              }]}>{verificationLabel}</Text>
            </View>
            <View style={styles.detailRow}>
              <Text style={styles.detailLabel}>RISK LEVEL</Text>
              <Text style={[styles.detailValue, { color: theme.colors.fake }]}>
                {event.riskLevel}
              </Text>
            </View>
            <View style={styles.detailRow}>
              <Text style={styles.detailLabel}>CONTACT MATCH</Text>
              <Text style={[styles.detailValue, {
                color: event.isContactMatch ? theme.colors.fake : theme.colors.textSecondary,
              }]}>
                {event.isContactMatch ? 'YES — IMPERSONATION' : 'NO'}
              </Text>
            </View>
          </View>

          {/* Reasons */}
          {event.reasons.length > 0 && (
            <View style={styles.reasonsBox}>
              {event.reasons.map((reason, i) => (
                <Text key={i} style={styles.reasonText}>• {reason}</Text>
              ))}
            </View>
          )}

          {/* Warning text */}
          <Text style={styles.warningText}>
            This call may not be from who it claims to be.{'\n'}
            Do not share personal information.
          </Text>

          {/* Actions */}
          <TouchableOpacity style={styles.dismissButton} onPress={onDismiss} activeOpacity={0.8}>
            <Text style={styles.dismissText}>DISMISS WARNING</Text>
          </TouchableOpacity>
        </Animated.View>
      </Animated.View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  overlay: {
    flex: 1,
    backgroundColor: 'rgba(20, 0, 0, 0.95)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 24,
  },
  container: {
    width: SW - 48,
    backgroundColor: theme.colors.surface,
    borderRadius: theme.radius.xl,
    borderWidth: 2,
    borderColor: theme.colors.fake,
    padding: 28,
    alignItems: 'center',
    gap: 20,
    shadowColor: theme.colors.fake,
    shadowOpacity: 0.5,
    shadowRadius: 30,
    elevation: 20,
  },
  iconCircle: {
    width: 80,
    height: 80,
    borderRadius: 40,
    backgroundColor: theme.colors.fakeDim,
    justifyContent: 'center',
    alignItems: 'center',
    borderWidth: 2,
    borderColor: theme.colors.fake,
  },
  icon: {
    fontSize: 40,
    color: theme.colors.fake,
  },
  title: {
    fontFamily: theme.fonts.mono,
    fontSize: 16,
    fontWeight: '700',
    color: theme.colors.fake,
    letterSpacing: 2,
    textAlign: 'center',
  },
  contactBox: {
    backgroundColor: theme.colors.bg,
    borderRadius: theme.radius.md,
    padding: 16,
    width: '100%',
    alignItems: 'center',
    gap: 4,
    borderWidth: 1,
    borderColor: theme.colors.fake + '40',
  },
  contactLabel: {
    fontFamily: theme.fonts.mono,
    fontSize: 9,
    letterSpacing: 2,
    color: theme.colors.fake,
    fontWeight: '700',
  },
  contactName: {
    fontFamily: theme.fonts.mono,
    fontSize: 20,
    fontWeight: '700',
    color: theme.colors.textPrimary,
    textAlign: 'center',
  },
  contactNumber: {
    fontFamily: theme.fonts.mono,
    fontSize: 13,
    color: theme.colors.textSecondary,
  },
  detailsBox: {
    width: '100%',
    gap: 8,
  },
  detailRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  detailLabel: {
    fontFamily: theme.fonts.mono,
    fontSize: 10,
    letterSpacing: 1,
    color: theme.colors.textSecondary,
  },
  detailValue: {
    fontFamily: theme.fonts.mono,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.5,
  },
  reasonsBox: {
    width: '100%',
    backgroundColor: theme.colors.bg,
    borderRadius: theme.radius.sm,
    padding: 12,
    gap: 6,
  },
  reasonText: {
    fontFamily: theme.fonts.body,
    fontSize: 12,
    color: theme.colors.textSecondary,
    lineHeight: 18,
  },
  warningText: {
    fontFamily: theme.fonts.body,
    fontSize: 12,
    color: theme.colors.warning,
    textAlign: 'center',
    lineHeight: 18,
    fontWeight: '600',
  },
  dismissButton: {
    width: '100%',
    height: 52,
    borderRadius: theme.radius.full,
    backgroundColor: theme.colors.fake,
    justifyContent: 'center',
    alignItems: 'center',
  },
  dismissText: {
    fontFamily: theme.fonts.mono,
    fontSize: 14,
    fontWeight: '700',
    color: '#fff',
    letterSpacing: 2,
  },
});
