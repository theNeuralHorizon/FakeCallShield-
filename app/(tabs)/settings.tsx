// app/(tabs)/settings.tsx
import React, { useState, useEffect } from 'react';
import {
  View, Text, StyleSheet, ScrollView, Switch,
  TouchableOpacity, Modal, Dimensions, AppState,
} from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import Slider from '@react-native-community/slider';
import { theme } from '../../constants/theme';
import { useSettingsStore } from '../../store/settingsStore';
import { useCallEventsStore } from '../../store/callEventsStore';
import { getModelInfo } from '../../engine/inference';
import {
  isCallScreeningSupported,
  requestCallScreeningRole,
  getScreeningStatus,
  canShowWarnings,
  allowWarnings,
} from '../../engine/callScreening';

const { width: SW } = Dimensions.get('window');

// ─── Section Header ────────────────────────────────────────────────────────
function SectionHeader({ title }: { title: string }) {
  return (
    <View style={styles.sectionHeader}>
      <Text style={styles.sectionTitle}>{title}</Text>
      <View style={styles.sectionLine} />
    </View>
  );
}

// ─── Toggle Row ────────────────────────────────────────────────────────────
function ToggleRow({
  label, description, value, onValueChange,
}: {
  label: string; description: string;
  value: boolean; onValueChange: (v: boolean) => void;
}) {
  return (
    <View style={styles.row}>
      <View style={styles.rowText}>
        <Text style={styles.rowLabel}>{label}</Text>
        <Text style={styles.rowDesc}>{description}</Text>
      </View>
      <Switch
        value={value}
        onValueChange={onValueChange}
        trackColor={{ false: theme.colors.border, true: theme.colors.accent + '60' }}
        thumbColor={value ? theme.colors.accent : theme.colors.textMuted}
      />
    </View>
  );
}

// ─── Main Screen ──────────────────────────────────────────────────────────
export default function SettingsScreen() {
  const {
    threshold, autoScan, hapticFeedback, soundAlert,
    setThreshold, setAutoScan, setHapticFeedback, setSoundAlert,
  } = useSettingsStore();

  const { monitoringEnabled, setMonitoringEnabled } = useCallEventsStore();
  const [privacyVisible, setPrivacyVisible] = useState(false);
  const [screeningStatus, setScreeningStatus] = useState<string>('unknown');
  const [warningsAllowed, setWarningsAllowed] = useState(false);
  const modelInfo = getModelInfo();

  // The answer can change in Android's settings, so ask again on every return.
  useEffect(() => {
    const check = () => { canShowWarnings().then(setWarningsAllowed); };
    check();
    const subscription = AppState.addEventListener('change', s => { if (s === 'active') check(); });
    return () => subscription.remove();
  }, []);

  useEffect(() => {
    if (isCallScreeningSupported()) {
      getScreeningStatus().then(setScreeningStatus);
    } else {
      setScreeningStatus('unsupported');
    }
  }, [monitoringEnabled]);

  const sensitivityLabel =
    threshold <= 0.35 ? 'Very Sensitive'
    : threshold <= 0.45 ? 'Sensitive'
    : threshold <= 0.55 ? 'Balanced'
    : threshold <= 0.65 ? 'Conservative'
    : 'Very Conservative';

  return (
    <View style={styles.container}>
      {/* Header */}
      <View style={styles.header}>
        <Text style={styles.headerLabel}>APP</Text>
        <Text style={styles.headerTitle}>SETTINGS</Text>
      </View>

      <ScrollView
        contentContainerStyle={styles.body}
        showsVerticalScrollIndicator={false}
      >
        {/* ── Detection Threshold ─── */}
        <SectionHeader title="DETECTION SENSITIVITY" />
        <View style={styles.sliderCard}>
          <View style={styles.sliderHeader}>
            <Text style={styles.sliderValue}>{(threshold * 100).toFixed(0)}%</Text>
            <View style={[styles.sensitivityBadge, {
              borderColor: threshold <= 0.45 ? theme.colors.warning : theme.colors.accent,
            }]}>
              <Text style={[styles.sensitivityText, {
                color: threshold <= 0.45 ? theme.colors.warning : theme.colors.accent,
              }]}>{sensitivityLabel}</Text>
            </View>
          </View>

          <View style={styles.sliderRow}>
            <Text style={styles.sliderEndLabel}>MORE{'\n'}SENSITIVE</Text>
            <View style={styles.sliderContainer}>
              <Slider
                style={styles.slider}
                minimumValue={0.05}
                maximumValue={0.7}
                step={0.01}
                value={threshold}
                onValueChange={setThreshold}
                minimumTrackTintColor={theme.colors.accent}
                maximumTrackTintColor={theme.colors.border}
                thumbTintColor={theme.colors.accent}
              />
            </View>
            <Text style={styles.sliderEndLabel}>FEWER{'\n'}ALARMS</Text>
          </View>

          <Text style={styles.sliderNote}>
            Lower values catch more fakes but may trigger false positives.
          </Text>
        </View>

        {/* ── Toggles ─── */}
        <SectionHeader title="BEHAVIOR" />
        <View style={styles.togglesCard}>
          <ToggleRow
            label="Auto-Scan"
            description="Automatically start scanning when idle"
            value={autoScan}
            onValueChange={setAutoScan}
          />
          <View style={styles.divider} />
          <ToggleRow
            label="Haptic Feedback"
            description="Vibrate on fake call detection"
            value={hapticFeedback}
            onValueChange={setHapticFeedback}
          />
          <View style={styles.divider} />
          <ToggleRow
            label="Sound Alert"
            description="Play alert sound on detection"
            value={soundAlert}
            onValueChange={setSoundAlert}
          />
        </View>

        {/* ── Call Screening ─── */}
        <SectionHeader title="CALL SCREENING" />
        <View style={styles.togglesCard}>
          <ToggleRow
            label="Call Monitoring"
            description="Screen incoming calls for spoofing in real-time"
            value={monitoringEnabled}
            onValueChange={async (v) => {
              if (v) {
                const result = await requestCallScreeningRole();
                if (result === 'granted' || result === 'requested') {
                  setMonitoringEnabled(true);
                }
              } else {
                setMonitoringEnabled(false);
              }
            }}
          />
          <View style={styles.divider} />
          <View style={styles.infoRow}>
            <Text style={styles.infoLabel}>Screening Role</Text>
            <Text style={[styles.infoValue, {
              color: screeningStatus === 'active' ? theme.colors.real
                : screeningStatus === 'unsupported' ? theme.colors.textMuted
                : theme.colors.warning,
            }]}>
              {screeningStatus === 'active' ? 'Granted'
                : screeningStatus === 'inactive' ? 'Not Granted'
                : screeningStatus === 'unsupported' ? 'Not Available'
                : 'Unknown'}
            </Text>
          </View>
          {isCallScreeningSupported() && (
            <>
              <View style={styles.divider} />
              <TouchableOpacity
                style={styles.infoRow}
                disabled={warningsAllowed}
                onPress={() => allowWarnings().then(setWarningsAllowed)}
              >
                <Text style={styles.infoLabel}>Warn When App Is Closed</Text>
                <Text style={[styles.infoValue, {
                  color: warningsAllowed ? theme.colors.real : theme.colors.warning,
                }]}>
                  {warningsAllowed ? 'Allowed' : 'Tap to Allow'}
                </Text>
              </TouchableOpacity>
            </>
          )}
          <View style={styles.divider} />
          <View style={styles.infoRow}>
            <Text style={styles.infoLabel}>STIR/SHAKEN</Text>
            <Text style={styles.infoValue}>Carrier-Level Verification</Text>
          </View>
        </View>

        {/* ── Model Info ─── */}
        <SectionHeader title="ABOUT MODEL" />
        <View style={styles.modelCard}>
          <InfoRow
            label="Model Type"
            value={modelInfo.hasRF ? `Ensemble (MLP + RF×${modelInfo.rfTrees})` : 'MLP'}
          />
          <View style={styles.divider} />
          <InfoRow label="Architecture" value={`MLP ${modelInfo.architecture.join('→')}`} />
          <View style={styles.divider} />
          <InfoRow label="Input Dimension" value={`${modelInfo.inputDim} features`} />
          <View style={styles.divider} />
          <InfoRow label="Features" value="MFCC + CQCC + GroupDelay + Modulation" />
          <View style={styles.divider} />
          <InfoRow label="Feature Groups" value="MFCC13 + Δ + ΔΔ + Spectral + CQCC20 + 14 Signal" />
          <View style={styles.divider} />
          <InfoRow label="Activation" value={modelInfo.activation.toUpperCase()} />
          <View style={styles.divider} />
          <InfoRow label="Training Data" value="People in 33 languages + synthetic voices" />
          <View style={styles.divider} />
          <InfoRow label="Unseen fakes caught" value="80% (about 50% on phone-like audio)" />
          <View style={styles.divider} />
          <InfoRow label="Unseen languages flagged" value="9% of real people" />
          <View style={styles.divider} />
          <InfoRow
            label="Optimal Threshold"
            value={`${(modelInfo.calibration.optimal_threshold * 100).toFixed(1)}% (calibrated)`}
          />
          <View style={styles.divider} />
          <InfoRow
            label="Temperature"
            value={`${modelInfo.temperature.toFixed(3)} (probability calibration)`}
          />
          <View style={styles.divider} />
          <InfoRow label="Processing" value="100% On-Device" />
        </View>

        {/* ── Privacy ─── */}
        <SectionHeader title="PRIVACY" />
        <TouchableOpacity
          style={styles.privacyButton}
          onPress={() => setPrivacyVisible(true)}
          activeOpacity={0.7}
        >
          <Text style={styles.privacyButtonIcon}>🔒</Text>
          <View>
            <Text style={styles.privacyButtonTitle}>Privacy Policy</Text>
            <Text style={styles.privacyButtonSubtitle}>Tap to read full privacy statement</Text>
          </View>
        </TouchableOpacity>

        {/* ── Version ─── */}
        <View style={styles.versionBox}>
          <Text style={styles.versionText}>FakeCall Shield v2.0.0</Text>
          <Text style={styles.versionBuild}>Build 2 • On-device neural network</Text>
          <Text style={styles.versionFooter}>
            🔒 All analysis runs locally.{'\n'}No data transmitted. Ever.
          </Text>
        </View>
      </ScrollView>

      {/* Privacy Modal */}
      <Modal
        visible={privacyVisible}
        animationType="slide"
        transparent
        onRequestClose={() => setPrivacyVisible(false)}
      >
        <View style={styles.modalOverlay}>
          <View style={styles.modalContent}>
            <View style={styles.modalHeader}>
              <Text style={styles.modalTitle}>PRIVACY POLICY</Text>
              <TouchableOpacity onPress={() => setPrivacyVisible(false)}>
                <Text style={styles.modalClose}>✕</Text>
              </TouchableOpacity>
            </View>
            <ScrollView style={styles.modalBody} showsVerticalScrollIndicator={false}>
              <Text style={styles.modalText}>
                <Text style={styles.modalBold}>FakeCall Shield Privacy Statement{'\n\n'}</Text>

                <Text style={styles.modalBold}>1. Data Collection{'\n'}</Text>
                FakeCall Shield collects ZERO data. No audio, metadata, analytics,
                or usage data is ever transmitted from your device.{'\n\n'}

                <Text style={styles.modalBold}>2. Audio Processing{'\n'}</Text>
                All audio recording and analysis is performed entirely on your device
                using a small embedded neural network, trained on people speaking
                33 languages and on synthetic voices. Audio samples are processed
                in real-time and never stored permanently — only the analysis result
                (REAL/FAKE label and confidence score) is saved locally.{'\n\n'}

                <Text style={styles.modalBold}>3. Local Storage{'\n'}</Text>
                Scan history is stored using AsyncStorage on your device only.
                You can delete individual records or clear all history at any time
                from the History tab.{'\n\n'}

                <Text style={styles.modalBold}>4. Network Access{'\n'}</Text>
                This app makes ZERO network requests. It functions fully offline
                and requires no internet connection. You can verify this using
                any network monitoring tool.{'\n\n'}

                <Text style={styles.modalBold}>5. Third-Party Services{'\n'}</Text>
                No third-party analytics, crash reporting, advertising, or cloud
                services are integrated into this application.{'\n\n'}

                <Text style={styles.modalBold}>6. Call Screening{'\n'}</Text>
                When enabled, FakeCall Shield uses Android's CallScreeningService
                to verify incoming calls against your trusted contacts and STIR/SHAKEN
                attestation. All screening decisions are made locally on your device.
                No call data, metadata, or screening results are ever transmitted.{'\n\n'}

                <Text style={styles.modalBold}>7. Permissions{'\n'}</Text>
                • Microphone: Required to record audio for voice analysis.{'\n'}
                • Contacts: Used to identify trusted contacts for spoofing detection.{'\n'}
                • Phone State: Required for call screening functionality.{'\n'}
                • Notifications: Used to warn about spoofed calls when the app is closed.{'\n'}
                All data is processed on-device and never transmitted.{'\n\n'}

                <Text style={styles.modalBold}>8. Contact{'\n'}</Text>
                For questions about this privacy policy, contact the app developer.
              </Text>
            </ScrollView>
          </View>
        </View>
      </Modal>
    </View>
  );
}

// ─── Info Row Helper ──────────────────────────────────────────────────────
function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.infoRow}>
      <Text style={styles.infoLabel}>{label}</Text>
      <Text style={styles.infoValue}>{value}</Text>
    </View>
  );
}

// ─── Styles ───────────────────────────────────────────────────────────────
const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: theme.colors.bg,
  },
  header: {
    paddingTop:      56,
    paddingBottom:   16,
    paddingHorizontal: 24,
    backgroundColor: theme.colors.bgDeep,
    borderBottomWidth: 1,
    borderBottomColor: theme.colors.border,
  },
  headerLabel: {
    fontFamily:   theme.fonts.mono,
    fontSize:     10,
    letterSpacing: 4,
    color:         theme.colors.accent,
  },
  headerTitle: {
    fontFamily:   theme.fonts.mono,
    fontSize:     24,
    fontWeight:   '700',
    color:         theme.colors.textPrimary,
    letterSpacing: 3,
  },
  body: {
    padding:       24,
    paddingBottom:  48,
    gap:            16,
  },
  // Section
  sectionHeader: {
    flexDirection: 'row',
    alignItems:    'center',
    gap:           12,
    marginTop:     8,
  },
  sectionTitle: {
    fontFamily:   theme.fonts.mono,
    fontSize:     10,
    letterSpacing: 2,
    color:         theme.colors.accent,
    fontWeight:   '700',
  },
  sectionLine: {
    flex:            1,
    height:          1,
    backgroundColor: theme.colors.border,
  },
  // Slider card
  sliderCard: {
    backgroundColor: theme.colors.surface,
    borderRadius:    theme.radius.lg,
    padding:         20,
    borderWidth:     1,
    borderColor:     theme.colors.border,
    gap:             16,
  },
  sliderHeader: {
    flexDirection:  'row',
    alignItems:     'center',
    justifyContent: 'space-between',
  },
  sliderValue: {
    fontFamily: theme.fonts.mono,
    fontSize:   32,
    fontWeight: '700',
    color:       theme.colors.textPrimary,
  },
  sensitivityBadge: {
    borderWidth:     1,
    borderRadius:    theme.radius.sm,
    paddingHorizontal: 10,
    paddingVertical:  4,
  },
  sensitivityText: {
    fontFamily:   theme.fonts.mono,
    fontSize:     9,
    letterSpacing: 1,
    fontWeight:   '700',
  },
  sliderRow: {
    flexDirection: 'row',
    alignItems:    'center',
    gap:           8,
  },
  sliderContainer: {
    flex: 1,
  },
  slider: {
    width: '100%',
    height: 40,
  },
  sliderEndLabel: {
    fontFamily:   theme.fonts.mono,
    fontSize:     7,
    letterSpacing: 0.5,
    color:         theme.colors.textMuted,
    textAlign:    'center',
    width:         48,
  },
  sliderNote: {
    fontFamily: theme.fonts.body,
    fontSize:   11,
    color:       theme.colors.textMuted,
    lineHeight:  16,
  },
  // Toggles
  togglesCard: {
    backgroundColor: theme.colors.surface,
    borderRadius:    theme.radius.lg,
    padding:         20,
    borderWidth:     1,
    borderColor:     theme.colors.border,
  },
  row: {
    flexDirection:  'row',
    alignItems:     'center',
    justifyContent: 'space-between',
    paddingVertical: 8,
  },
  rowText: { flex: 1, marginRight: 16 },
  rowLabel: {
    fontFamily: theme.fonts.mono,
    fontSize:   14,
    fontWeight: '600',
    color:       theme.colors.textPrimary,
    letterSpacing: 0.5,
  },
  rowDesc: {
    fontFamily: theme.fonts.body,
    fontSize:   11,
    color:       theme.colors.textMuted,
    marginTop:  2,
  },
  divider: {
    height:          1,
    backgroundColor: theme.colors.border,
    marginVertical:  8,
  },
  // Model card
  modelCard: {
    backgroundColor: theme.colors.surface,
    borderRadius:    theme.radius.lg,
    padding:         20,
    borderWidth:     1,
    borderColor:     theme.colors.border,
  },
  infoRow: {
    flexDirection:  'row',
    justifyContent: 'space-between',
    alignItems:     'center',
    paddingVertical: 6,
  },
  infoLabel: {
    fontFamily: theme.fonts.mono,
    fontSize:   11,
    color:       theme.colors.textSecondary,
    letterSpacing: 0.5,
  },
  infoValue: {
    fontFamily: theme.fonts.mono,
    fontSize:   11,
    fontWeight: '600',
    color:       theme.colors.textPrimary,
    textAlign:  'right',
    flex:        1,
    marginLeft:  16,
  },
  // Privacy
  privacyButton: {
    backgroundColor: theme.colors.surface,
    borderRadius:    theme.radius.lg,
    padding:         20,
    borderWidth:     1,
    borderColor:     theme.colors.border,
    flexDirection:   'row',
    alignItems:      'center',
    gap:             16,
  },
  privacyButtonIcon: { fontSize: 28 },
  privacyButtonTitle: {
    fontFamily: theme.fonts.mono,
    fontSize:   14,
    fontWeight: '600',
    color:       theme.colors.textPrimary,
    letterSpacing: 0.5,
  },
  privacyButtonSubtitle: {
    fontFamily: theme.fonts.body,
    fontSize:   11,
    color:       theme.colors.textMuted,
    marginTop:  2,
  },
  // Version
  versionBox: {
    alignItems: 'center',
    gap:        6,
    paddingTop: 16,
  },
  versionText: {
    fontFamily: theme.fonts.mono,
    fontSize:   13,
    fontWeight: '700',
    color:       theme.colors.textSecondary,
    letterSpacing: 1,
  },
  versionBuild: {
    fontFamily: theme.fonts.mono,
    fontSize:   10,
    color:       theme.colors.textMuted,
  },
  versionFooter: {
    fontFamily: theme.fonts.body,
    fontSize:   11,
    color:       theme.colors.textMuted,
    textAlign:  'center',
    lineHeight:  18,
    marginTop:  8,
  },
  // Modal
  modalOverlay: {
    flex:            1,
    backgroundColor: 'rgba(0,0,0,0.85)',
    justifyContent:  'flex-end',
  },
  modalContent: {
    backgroundColor: theme.colors.surface,
    borderTopLeftRadius:  theme.radius.xl,
    borderTopRightRadius: theme.radius.xl,
    maxHeight:       '85%',
    borderWidth:     1,
    borderColor:     theme.colors.border,
  },
  modalHeader: {
    flexDirection:  'row',
    justifyContent: 'space-between',
    alignItems:     'center',
    padding:        20,
    borderBottomWidth: 1,
    borderBottomColor: theme.colors.border,
  },
  modalTitle: {
    fontFamily:   theme.fonts.mono,
    fontSize:     14,
    fontWeight:   '700',
    color:         theme.colors.accent,
    letterSpacing: 2,
  },
  modalClose: {
    fontSize: 22,
    color:     theme.colors.textSecondary,
    padding:  4,
  },
  modalBody: { padding: 20 },
  modalText: {
    fontFamily: theme.fonts.body,
    fontSize:   13,
    color:       theme.colors.textSecondary,
    lineHeight:  22,
  },
  modalBold: {
    fontWeight: '700',
    color:       theme.colors.textPrimary,
  },
});
