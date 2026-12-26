// app/(tabs)/index.tsx
import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  View, Text, TouchableOpacity, StyleSheet, ScrollView,
  Animated, Dimensions, Platform,
} from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import * as Haptics from 'expo-haptics';
import { theme } from '../../constants/theme';
import { recordAndAnalyze, PipelinePhase, PipelineResult } from '../../engine/pipeline';
import { warnOfFake } from '../../engine/warning';
import { useHistory } from '../../hooks/useHistory';
import { useSettingsStore } from '../../store/settingsStore';
import { useCallEventsStore, type CallScreenEvent } from '../../store/callEventsStore';
import { useContactsStore } from '../../store/contactsStore';
import { isCallScreeningSupported, requestCallScreeningRole, isCallScreeningActive } from '../../engine/callScreening';
import {
  isStreamingSupported, startStreaming, stopStreaming,
  type StreamingResult,
} from '../../engine/streamingPipeline';

const { width: SW } = Dimensions.get('window');
const RING_SIZE = 200;
const N_BARS    = 18;

// ─── Waveform bars ────────────────────────────────────────────────────────
function WaveformBars({ active, fakeResult }: { active: boolean; fakeResult: boolean | null }) {
  const bars = useRef(Array.from({ length: N_BARS }, () => new Animated.Value(0.08))).current;
  const animRef = useRef<Animated.CompositeAnimation | null>(null);

  useEffect(() => {
    if (active) {
      const animations = bars.map((bar, i) =>
        Animated.loop(Animated.sequence([
          Animated.delay(i * 35),
          Animated.timing(bar, {
            toValue:         0.2 + Math.random() * 0.7,
            duration:        180 + Math.random() * 220,
            useNativeDriver: false,
          }),
          Animated.timing(bar, {
            toValue:         0.08 + Math.random() * 0.15,
            duration:        180 + Math.random() * 220,
            useNativeDriver: false,
          }),
        ]))
      );
      animRef.current = Animated.parallel(animations);
      animRef.current.start();
    } else {
      animRef.current?.stop();
      bars.forEach(bar =>
        Animated.spring(bar, { toValue: 0.08, useNativeDriver: false }).start()
      );
    }
    return () => animRef.current?.stop();
  }, [active]);

  const barColor = fakeResult === true
    ? theme.colors.fake
    : fakeResult === false
    ? theme.colors.real
    : theme.colors.accent;

  return (
    <View style={styles.waveform}>
      {bars.map((anim, i) => (
        <Animated.View
          key={i}
          style={[
            styles.waveBar,
            {
              backgroundColor: barColor,
              transform: [{ scaleY: anim }],
            },
          ]}
        />
      ))}
    </View>
  );
}

// ─── Status ring ──────────────────────────────────────────────────────────
function StatusRing({
  phase, p_fake, label,
}: {
  phase: PipelinePhase;
  p_fake: number | null;
  label: 'REAL' | 'FAKE' | null;
}) {
  const pulse = useRef(new Animated.Value(1)).current;
  const spin  = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    if (phase === 'idle') {
      Animated.loop(Animated.sequence([
        Animated.timing(pulse, { toValue: 1.04, duration: 1800, useNativeDriver: true }),
        Animated.timing(pulse, { toValue: 1.00, duration: 1800, useNativeDriver: true }),
      ])).start();
    } else if (phase === 'recording' || phase === 'processing') {
      pulse.stopAnimation();
      pulse.setValue(1);
      Animated.loop(Animated.timing(spin, {
        toValue: 1, duration: 1200, useNativeDriver: true,
      })).start();
    } else {
      spin.stopAnimation(); spin.setValue(0);
      pulse.stopAnimation();
      if (label === 'FAKE') {
        Animated.loop(Animated.sequence([
          Animated.timing(pulse, { toValue: 1.08, duration: 400, useNativeDriver: true }),
          Animated.timing(pulse, { toValue: 1.00, duration: 400, useNativeDriver: true }),
        ])).start();
      }
    }
  }, [phase, label]);

  const spinInterp = spin.interpolate({ inputRange: [0, 1], outputRange: ['0deg', '360deg'] });

  const ringColor = phase === 'done'
    ? (label === 'FAKE' ? theme.colors.fake : theme.colors.real)
    : phase === 'recording' || phase === 'processing'
    ? theme.colors.accent
    : theme.colors.border;

  const glowColor = phase === 'done'
    ? (label === 'FAKE' ? theme.colors.fakeDim : theme.colors.realDim)
    : theme.colors.accentDim;

  const centerText = phase === 'idle'          ? '◎'
    : phase === 'recording'                    ? '◉'
    : phase === 'processing'                   ? '⊙'
    : phase === 'error'                        ? '✕'
    : label === 'FAKE'                         ? '⚠'
    : '✓';

  const pctText = phase === 'done' && p_fake !== null
    ? `${(p_fake * 100).toFixed(0)}%`
    : null;

  return (
    <Animated.View style={[styles.ringWrapper, { transform: [{ scale: pulse }] }]}>
      <View style={[styles.ringOuter, { borderColor: ringColor,
        shadowColor: ringColor, shadowOpacity: 0.6, shadowRadius: 20 }]}>
        <Animated.View style={[styles.ringSpinner, {
          borderTopColor: ringColor, borderRightColor: `${ringColor}40`,
          borderBottomColor: 'transparent', borderLeftColor: 'transparent',
          transform: [{ rotate: spinInterp }],
          opacity: (phase === 'recording' || phase === 'processing') ? 1 : 0,
        }]} />
        <LinearGradient
          colors={[`${glowColor}`, theme.colors.surface]}
          style={styles.ringInner}
        >
          <Text style={[styles.ringIcon, { color: ringColor }]}>{centerText}</Text>
          {pctText && (
            <Text style={[styles.ringPct, { color: ringColor }]}>{pctText}</Text>
          )}
          <Text style={[styles.ringSubtext, { color: theme.colors.textSecondary }]}>
            {phase === 'idle'        ? 'ready'
            : phase === 'recording'  ? 'listening'
            : phase === 'processing' ? 'analyzing'
            : phase === 'error'      ? 'error'
            : label === 'FAKE'       ? 'SPOOFED'
            : 'AUTHENTIC'}
          </Text>
        </LinearGradient>
      </View>
    </Animated.View>
  );
}

// ─── Risk badge ────────────────────────────────────────────────────────────
function RiskBadge({ riskLevel }: { riskLevel: string }) {
  const colorMap: Record<string, string> = {
    CRITICAL: theme.colors.fake,
    HIGH:     theme.colors.fake,
    MEDIUM:   theme.colors.warning,
    LOW:      theme.colors.real,
  };
  return (
    <View style={[styles.riskBadge, { borderColor: colorMap[riskLevel] ?? theme.colors.textMuted }]}>
      <Text style={[styles.riskText, { color: colorMap[riskLevel] ?? theme.colors.textSecondary }]}>
        {riskLevel} RISK
      </Text>
    </View>
  );
}

// ─── Monitoring status card ───────────────────────────────────────────────
function MonitoringCard({
  active, trustedCount, onToggle,
}: {
  active: boolean; trustedCount: number; onToggle: () => void;
}) {
  const dotPulse = useRef(new Animated.Value(0.4)).current;

  useEffect(() => {
    if (active) {
      Animated.loop(Animated.sequence([
        Animated.timing(dotPulse, { toValue: 1, duration: 800, useNativeDriver: true }),
        Animated.timing(dotPulse, { toValue: 0.4, duration: 800, useNativeDriver: true }),
      ])).start();
    } else {
      dotPulse.stopAnimation();
      dotPulse.setValue(0.4);
    }
  }, [active]);

  return (
    <TouchableOpacity style={styles.monitorCard} onPress={onToggle} activeOpacity={0.8}>
      <View style={styles.monitorHeader}>
        <Animated.View style={[
          styles.monitorDot,
          { backgroundColor: active ? theme.colors.real : theme.colors.textMuted, opacity: active ? dotPulse : 0.4 },
        ]} />
        <Text style={[styles.monitorStatus, { color: active ? theme.colors.real : theme.colors.textMuted }]}>
          {active ? 'MONITORING ACTIVE' : 'MONITORING OFF'}
        </Text>
      </View>
      <View style={styles.monitorStats}>
        <View style={styles.monitorStat}>
          <Text style={styles.monitorStatValue}>{trustedCount}</Text>
          <Text style={styles.monitorStatLabel}>PROTECTED</Text>
        </View>
        <View style={styles.monitorStat}>
          <Text style={[styles.monitorStatValue, { color: active ? theme.colors.real : theme.colors.textMuted }]}>
            {active ? 'ON' : 'OFF'}
          </Text>
          <Text style={styles.monitorStatLabel}>SCREENING</Text>
        </View>
      </View>
      {!active && (
        <Text style={styles.monitorHint}>Tap to enable call screening</Text>
      )}
    </TouchableOpacity>
  );
}

// ─── Recent call events feed ─────────────────────────────────────────────
function RecentEventsFeed({ events }: { events: CallScreenEvent[] }) {
  if (events.length === 0) return null;

  const riskColorMap: Record<string, string> = {
    SPOOFED: theme.colors.fake,
    HIGH: theme.colors.fake,
    MEDIUM: theme.colors.warning,
    LOW: theme.colors.real,
    SAFE: theme.colors.real,
  };

  return (
    <View style={styles.eventsFeed}>
      <Text style={styles.eventsTitle}>RECENT CALLS</Text>
      {events.map((ev, i) => {
        const color = riskColorMap[ev.riskLevel] ?? theme.colors.textMuted;
        const time = new Date(ev.timestamp);
        const timeStr = time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        return (
          <View key={ev.id || i} style={styles.eventRow}>
            <View style={[styles.eventDot, { backgroundColor: color }]} />
            <View style={styles.eventInfo}>
              <Text style={styles.eventName} numberOfLines={1}>
                {ev.contactName || ev.phoneNumber}
              </Text>
              <Text style={styles.eventTime}>{timeStr}</Text>
            </View>
            <View style={[styles.eventBadge, { borderColor: color }]}>
              <Text style={[styles.eventBadgeText, { color }]}>{ev.riskLevel}</Text>
            </View>
          </View>
        );
      })}
    </View>
  );
}

// ─── Main screen ─────────────────────────────────────────────────────────
export default function DetectScreen() {
  const [phase, setPhase]       = useState<PipelinePhase>('idle');
  const [result, setResult]     = useState<PipelineResult | null>(null);
  const [progress, setProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState('');
  const { addRecord }           = useHistory();
  const { hapticFeedback: hapticSetting, autoScan, threshold } = useSettingsStore();
  const hapticFeedback = hapticSetting && Platform.OS !== 'web';
  const monitoringEnabled = useCallEventsStore(s => s.monitoringEnabled);
  const setMonitoringEnabled = useCallEventsStore(s => s.setMonitoringEnabled);
  const recentEvents = useCallEventsStore(s => s.recentEvents);
  const trustedCount = useContactsStore(s => s.trustedCount);

  const [screeningActive, setScreeningActive] = useState(false);
  const [streamingResult, setStreamingResult] = useState<StreamingResult | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingError, setStreamingError] = useState('');
  const autoRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const running = useRef(false);

  // Check screening status on mount
  useEffect(() => {
    if (isCallScreeningSupported()) {
      isCallScreeningActive().then(setScreeningActive);
    }
  }, [monitoringEnabled]);

  const runScan = useCallback(async () => {
    if (running.current) return;
    running.current = true;
    setResult(null);
    setErrorMsg('');

    try {
      const res = await recordAndAnalyze(({ phase, progress }) => {
        setPhase(phase);
        setProgress(progress);
      });

      // Apply custom threshold from settings
      const adjustedLabel = res.p_fake >= threshold ? 'FAKE' : 'REAL';
      const finalResult   = { ...res, label: adjustedLabel as 'REAL' | 'FAKE' };

      setResult(finalResult);
      setPhase('done');
      await addRecord(finalResult);

      if (finalResult.label === 'FAKE') {
        warnOfFake([0, 300, 100, 300]);
      } else {
        if (hapticFeedback)
          Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
      }

      // Auto-reset after 5 seconds
      setTimeout(() => {
        setPhase('idle');
        setResult(null);
        running.current = false;
      }, 5000);

    } catch (e: any) {
      setPhase('error');
      setErrorMsg(e.message ?? 'Unknown error');
      running.current = false;
      setTimeout(() => setPhase('idle'), 3000);
    }
  }, [hapticFeedback, threshold, addRecord]);

  // Auto-scan
  useEffect(() => {
    if (autoScan && phase === 'idle') {
      autoRef.current = setTimeout(runScan, 1000);
    }
    return () => { if (autoRef.current) clearTimeout(autoRef.current); };
  }, [autoScan, phase]);

  const handleToggleMonitoring = useCallback(async () => {
    if (!monitoringEnabled) {
      const result = await requestCallScreeningRole();
      if (result === 'granted' || result === 'requested') {
        setMonitoringEnabled(true);
        setScreeningActive(true);
      }
    } else {
      setMonitoringEnabled(false);
      setScreeningActive(false);
    }
  }, [monitoringEnabled]);

  const handleToggleStreaming = useCallback(async () => {
    if (isStreaming) {
      await stopStreaming();
      setIsStreaming(false);
      setStreamingResult(null);
    } else {
      setStreamingError('');
      try {
        await startStreaming((result) => setStreamingResult(result));
        setIsStreaming(true);
      } catch (e: any) {
        setStreamingError(e.message ?? 'Unknown error');
      }
    }
  }, [isStreaming]);

  const canScan = phase === 'idle' || phase === 'done';

  return (
    <View style={styles.container}>
      {/* Header */}
      <View style={styles.header}>
        <Text style={styles.headerLabel}>FAKECALL</Text>
        <Text style={styles.headerTitle}>SHIELD</Text>
        <View style={styles.privacyBadge}>
          <Text style={styles.privacyText}>🔒 ON-DEVICE</Text>
        </View>
      </View>

      <ScrollView contentContainerStyle={styles.body} showsVerticalScrollIndicator={false}>

        {/* Monitoring status */}
        {isCallScreeningSupported() && (
          <MonitoringCard
            active={screeningActive && monitoringEnabled}
            trustedCount={trustedCount()}
            onToggle={handleToggleMonitoring}
          />
        )}

        {/* Recent call events */}
        <RecentEventsFeed events={recentEvents(5)} />

        {/* Status ring */}
        <StatusRing
          phase={phase}
          p_fake={result?.p_fake ?? null}
          label={result?.label ?? null}
        />

        {/* Waveform */}
        <WaveformBars
          active={phase === 'recording' || phase === 'processing'}
          fakeResult={result ? result.label === 'FAKE' : null}
        />

        {/* Progress bar */}
        {(phase === 'recording' || phase === 'processing') && (
          <View style={styles.progressBar}>
            <Animated.View
              style={[styles.progressFill, { width: `${progress * 100}%` }]}
            />
          </View>
        )}

        {/* Result card */}
        {result && phase === 'done' && (
          <View style={[
            styles.resultCard,
            { borderColor: result.label === 'FAKE' ? theme.colors.fake : theme.colors.real },
          ]}>
            <LinearGradient
              colors={[
                result.label === 'FAKE' ? theme.colors.fakeDim : theme.colors.realDim,
                'transparent',
              ]}
              style={styles.resultGradient}
            >
              <View style={styles.resultRow}>
                <Text style={[styles.resultLabel, {
                  color: result.label === 'FAKE' ? theme.colors.fake : theme.colors.real,
                }]}>
                  {result.label === 'FAKE' ? '⚠  SPOOFED CALL DETECTED' : '✓  AUTHENTIC VOICE'}
                </Text>
                <RiskBadge riskLevel={result.riskLevel} />
              </View>

              <View style={styles.statsRow}>
                <View style={styles.statBox}>
                  <Text style={styles.statValue}>{(result.p_fake * 100).toFixed(1)}%</Text>
                  <Text style={styles.statLabel}>P(FAKE)</Text>
                </View>
                <View style={styles.statBox}>
                  <Text style={styles.statValue}>{(result.confidence * 100).toFixed(1)}%</Text>
                  <Text style={styles.statLabel}>CONFIDENCE</Text>
                </View>
                <View style={styles.statBox}>
                  <Text style={styles.statValue}>{result.durationMs}ms</Text>
                  <Text style={styles.statLabel}>LATENCY</Text>
                </View>
              </View>

              <Text style={styles.reasonText}>{result.reason}</Text>
            </LinearGradient>
          </View>
        )}

        {/* Error */}
        {phase === 'error' && (
          <View style={styles.errorCard}>
            <Text style={styles.errorText}>⚠ {errorMsg}</Text>
          </View>
        )}

        {/* Live analysis card */}
        {isStreaming && streamingResult && (
          <View style={[styles.resultCard, {
            borderColor: streamingResult.rollingLabel === 'FAKE' ? theme.colors.fake : theme.colors.real,
          }]}>
            <LinearGradient
              colors={[
                streamingResult.rollingLabel === 'FAKE' ? theme.colors.fakeDim : theme.colors.realDim,
                'transparent',
              ]}
              style={styles.resultGradient}
            >
              <View style={styles.resultRow}>
                <Text style={[styles.resultLabel, {
                  color: streamingResult.rollingLabel === 'FAKE' ? theme.colors.fake : theme.colors.real,
                }]}>
                  {streamingResult.rollingLabel === 'FAKE'
                    ? `⚠  SUSPICIOUS (${streamingResult.fakeWindowCount}/${Math.min(streamingResult.windowCount, 5)} windows)`
                    : `✓  AUTHENTIC (rolling avg)`}
                </Text>
              </View>

              <View style={styles.statsRow}>
                <View style={styles.statBox}>
                  <Text style={styles.statValue}>{(streamingResult.rollingPFake * 100).toFixed(1)}%</Text>
                  <Text style={styles.statLabel}>P(FAKE) AVG</Text>
                </View>
                <View style={styles.statBox}>
                  <Text style={styles.statValue}>{(streamingResult.current.p_fake * 100).toFixed(1)}%</Text>
                  <Text style={styles.statLabel}>CURRENT</Text>
                </View>
                <View style={styles.statBox}>
                  <Text style={styles.statValue}>{streamingResult.audioSource}</Text>
                  <Text style={styles.statLabel}>SOURCE</Text>
                </View>
              </View>

              <Text style={styles.reasonText}>{streamingResult.current.reason}</Text>
            </LinearGradient>
          </View>
        )}

        {/* Live analysis did not start */}
        {streamingError !== '' && (
          <View style={styles.errorCard} accessibilityRole="alert">
            <Text style={styles.errorText}>⚠ Live analysis did not start. {streamingError}</Text>
          </View>
        )}

        {/* Live analysis button */}
        {isStreamingSupported() && (
          <TouchableOpacity
            style={[styles.scanButton, isStreaming && { borderWidth: 2, borderColor: theme.colors.warning }]}
            onPress={handleToggleStreaming}
            activeOpacity={0.8}
          >
            <LinearGradient
              colors={isStreaming ? [theme.colors.warning, '#CC8800'] : ['#1A2235', '#1A2235']}
              style={styles.scanButtonGradient}
            >
              <Text style={[styles.scanButtonText, {
                color: isStreaming ? '#000' : theme.colors.textSecondary,
              }]}>
                {isStreaming ? '◉  STOP LIVE ANALYSIS' : '◎  START LIVE ANALYSIS'}
              </Text>
            </LinearGradient>
          </TouchableOpacity>
        )}

        {/* Scan button */}
        <TouchableOpacity
          style={[
            styles.scanButton,
            !canScan && styles.scanButtonDisabled,
          ]}
          onPress={runScan}
          disabled={!canScan}
          activeOpacity={0.8}
        >
          <LinearGradient
            colors={
              canScan
                ? [theme.colors.accent, '#0099CC']
                : [theme.colors.border, theme.colors.border]
            }
            style={styles.scanButtonGradient}
          >
            <Text style={[styles.scanButtonText, !canScan && { color: theme.colors.textMuted }]}>
              {phase === 'recording'  ? '◉  LISTENING…'
              : phase === 'processing' ? '⊙  ANALYZING…'
              : '◎  SCAN CALL'}
            </Text>
          </LinearGradient>
        </TouchableOpacity>

        <Text style={styles.footer}>
          All audio processing is performed locally.{'\n'}
          No data, audio, or metadata ever leaves this device.
        </Text>
      </ScrollView>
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
    flexDirection:   'row',
    alignItems:      'flex-end',
    gap:             8,
  },
  headerLabel: {
    fontFamily:   theme.fonts.mono,
    fontSize:     10,
    letterSpacing: 4,
    color:         theme.colors.accent,
    marginBottom:  3,
  },
  headerTitle: {
    fontFamily:   theme.fonts.mono,
    fontSize:     24,
    fontWeight:   '700',
    color:         theme.colors.textPrimary,
    letterSpacing: 3,
  },
  privacyBadge: {
    marginLeft:     'auto',
    borderWidth:    1,
    borderColor:    theme.colors.real,
    borderRadius:   theme.radius.sm,
    paddingHorizontal: 8,
    paddingVertical: 3,
  },
  privacyText: {
    fontFamily:    theme.fonts.mono,
    fontSize:      9,
    color:          theme.colors.real,
    letterSpacing:  1,
  },
  body: {
    alignItems:   'center',
    paddingTop:    32,
    paddingBottom: 48,
    paddingHorizontal: 24,
    gap:           24,
  },
  // Ring
  ringWrapper: {
    width:  RING_SIZE,
    height: RING_SIZE,
    position: 'relative',
  },
  ringOuter: {
    width:        RING_SIZE,
    height:       RING_SIZE,
    borderRadius: RING_SIZE / 2,
    borderWidth:  2,
    justifyContent: 'center',
    alignItems:   'center',
    elevation:    12,
    shadowOffset:  { width: 0, height: 0 },
  },
  ringSpinner: {
    position:  'absolute',
    width:     RING_SIZE + 8,
    height:    RING_SIZE + 8,
    borderRadius: (RING_SIZE + 8) / 2,
    borderWidth: 3,
  },
  ringInner: {
    width:        RING_SIZE - 16,
    height:       RING_SIZE - 16,
    borderRadius: (RING_SIZE - 16) / 2,
    justifyContent: 'center',
    alignItems:   'center',
    gap:           4,
  },
  ringIcon:    { fontSize: 42 },
  ringPct:     { fontFamily: theme.fonts.mono, fontSize: 22, fontWeight: '700' },
  ringSubtext: { fontFamily: theme.fonts.mono, fontSize: 9, letterSpacing: 3,
                 textTransform: 'uppercase' },
  // Waveform
  waveform: {
    flexDirection: 'row',
    alignItems:    'center',
    height:        56,
    gap:           3,
    width:         SW - 48,
  },
  waveBar: {
    flex: 1,
    height: '100%',
    borderRadius: 3,
  },
  // Progress
  progressBar: {
    width:         SW - 48,
    height:        3,
    backgroundColor: theme.colors.border,
    borderRadius:  2,
    overflow:      'hidden',
  },
  progressFill: {
    height:        '100%',
    backgroundColor: theme.colors.accent,
    borderRadius:  2,
  },
  // Result card
  resultCard: {
    width:         SW - 48,
    borderWidth:   1,
    borderRadius:  theme.radius.lg,
    overflow:      'hidden',
  },
  resultGradient: { padding: 20 },
  resultRow: {
    flexDirection:  'row',
    alignItems:     'center',
    justifyContent: 'space-between',
    marginBottom:   16,
    flexWrap:       'wrap',
    gap:            8,
  },
  resultLabel: {
    fontFamily:   theme.fonts.mono,
    fontSize:     13,
    fontWeight:   '700',
    letterSpacing: 0.5,
    flex:          1,
  },
  riskBadge: {
    borderWidth:     1,
    borderRadius:    theme.radius.sm,
    paddingHorizontal: 8,
    paddingVertical:  3,
  },
  riskText: {
    fontFamily:   theme.fonts.mono,
    fontSize:     9,
    letterSpacing: 1.5,
    fontWeight:   '700',
  },
  statsRow: {
    flexDirection: 'row',
    gap:           12,
    marginBottom:  16,
  },
  statBox: {
    flex:           1,
    backgroundColor: theme.colors.surface,
    borderRadius:   theme.radius.md,
    padding:        12,
    alignItems:     'center',
    borderWidth:    1,
    borderColor:    theme.colors.border,
  },
  statValue: {
    fontFamily:   theme.fonts.mono,
    fontSize:     18,
    fontWeight:   '700',
    color:         theme.colors.textPrimary,
  },
  statLabel: {
    fontFamily:   theme.fonts.mono,
    fontSize:     8,
    letterSpacing: 1.5,
    color:         theme.colors.textSecondary,
    marginTop:     2,
  },
  reasonText: {
    fontFamily: theme.fonts.body,
    fontSize:   13,
    color:       theme.colors.textSecondary,
    lineHeight:  20,
  },
  // Error
  errorCard: {
    width:         SW - 48,
    backgroundColor: theme.colors.fakeDim,
    borderRadius:  theme.radius.md,
    padding:       16,
    borderWidth:   1,
    borderColor:   theme.colors.fake,
  },
  errorText: {
    fontFamily: theme.fonts.mono,
    fontSize:   12,
    color:       theme.colors.fake,
  },
  // Button
  scanButton: {
    width:        SW - 48,
    height:       60,
    borderRadius: theme.radius.full,
    overflow:     'hidden',
    elevation:    8,
    shadowColor:  theme.colors.accent,
    shadowOpacity: 0.4,
    shadowRadius:  12,
  },
  scanButtonDisabled: {
    opacity: 0.5,
    elevation: 0,
    shadowOpacity: 0,
  },
  scanButtonGradient: {
    flex:           1,
    justifyContent: 'center',
    alignItems:     'center',
  },
  scanButtonText: {
    fontFamily:   theme.fonts.mono,
    fontSize:     15,
    fontWeight:   '700',
    color:         '#000',
    letterSpacing: 2,
  },
  footer: {
    fontFamily: theme.fonts.body,
    fontSize:   11,
    color:       theme.colors.textMuted,
    textAlign:  'center',
    lineHeight:  18,
  },
  // Monitoring card
  monitorCard: {
    width:           SW - 48,
    backgroundColor: theme.colors.surface,
    borderRadius:    theme.radius.lg,
    padding:         16,
    borderWidth:     1,
    borderColor:     theme.colors.border,
    gap:             12,
  },
  monitorHeader: {
    flexDirection: 'row',
    alignItems:    'center',
    gap:           8,
  },
  monitorDot: {
    width:        8,
    height:       8,
    borderRadius: 4,
  },
  monitorStatus: {
    fontFamily:   theme.fonts.mono,
    fontSize:     12,
    fontWeight:   '700',
    letterSpacing: 1.5,
  },
  monitorStats: {
    flexDirection: 'row',
    gap:           12,
  },
  monitorStat: {
    flex:           1,
    backgroundColor: theme.colors.bg,
    borderRadius:   theme.radius.sm,
    padding:        10,
    alignItems:     'center',
    gap:            2,
    borderWidth:    1,
    borderColor:    theme.colors.border,
  },
  monitorStatValue: {
    fontFamily: theme.fonts.mono,
    fontSize:   18,
    fontWeight: '700',
    color:       theme.colors.textPrimary,
  },
  monitorStatLabel: {
    fontFamily:   theme.fonts.mono,
    fontSize:     7,
    letterSpacing: 1,
    color:         theme.colors.textMuted,
  },
  monitorHint: {
    fontFamily: theme.fonts.body,
    fontSize:   11,
    color:       theme.colors.textMuted,
    textAlign:  'center',
  },
  // Events feed
  eventsFeed: {
    width:           SW - 48,
    backgroundColor: theme.colors.surface,
    borderRadius:    theme.radius.lg,
    padding:         16,
    borderWidth:     1,
    borderColor:     theme.colors.border,
    gap:             10,
  },
  eventsTitle: {
    fontFamily:   theme.fonts.mono,
    fontSize:     10,
    letterSpacing: 2,
    color:         theme.colors.accent,
    fontWeight:   '700',
    marginBottom: 4,
  },
  eventRow: {
    flexDirection: 'row',
    alignItems:    'center',
    gap:           10,
  },
  eventDot: {
    width:        6,
    height:       6,
    borderRadius: 3,
  },
  eventInfo: {
    flex: 1,
  },
  eventName: {
    fontFamily: theme.fonts.mono,
    fontSize:   12,
    fontWeight: '600',
    color:       theme.colors.textPrimary,
  },
  eventTime: {
    fontFamily: theme.fonts.mono,
    fontSize:   9,
    color:       theme.colors.textMuted,
  },
  eventBadge: {
    borderWidth:     1,
    borderRadius:    theme.radius.sm,
    paddingHorizontal: 6,
    paddingVertical:  2,
  },
  eventBadgeText: {
    fontFamily:   theme.fonts.mono,
    fontSize:     8,
    fontWeight:   '700',
    letterSpacing: 0.5,
  },
});
