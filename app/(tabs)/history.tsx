// app/(tabs)/history.tsx
import React, { useState, useRef } from 'react';
import {
  View, Text, StyleSheet, FlatList, TouchableOpacity,
  Animated, PanResponder, Alert, Dimensions,
} from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import { theme } from '../../constants/theme';
import { useHistory, ScanRecord } from '../../hooks/useHistory';
import { useCallEventsStore, type CallScreenEvent } from '../../store/callEventsStore';

const { width: SW } = Dimensions.get('window');

// ─── Stats Banner ─────────────────────────────────────────────────────────
function StatsBanner({ total, fakeCount }: { total: number; fakeCount: number }) {
  return (
    <View style={styles.statsBanner}>
      <View style={styles.statItem}>
        <Text style={styles.statNumber}>{total}</Text>
        <Text style={styles.statDesc}>SCANS TODAY</Text>
      </View>
      <View style={[styles.statItem, styles.statDivider]}>
        <Text style={[styles.statNumber, { color: theme.colors.fake }]}>{fakeCount}</Text>
        <Text style={styles.statDesc}>FAKE DETECTED</Text>
      </View>
      <View style={styles.statItem}>
        <Text style={[styles.statNumber, { color: theme.colors.real }]}>{total - fakeCount}</Text>
        <Text style={styles.statDesc}>REAL VERIFIED</Text>
      </View>
    </View>
  );
}

// ─── Swipeable Result Card ─────────────────────────────────────────────────
function SwipeableCard({
  record, onDelete,
}: {
  record: ScanRecord;
  onDelete: (id: string) => void;
}) {
  const pan = useRef(new Animated.Value(0)).current;

  const panResponder = PanResponder.create({
    onMoveShouldSetPanResponder: (_, gesture) =>
      Math.abs(gesture.dx) > 15 && Math.abs(gesture.dy) < 30,
    onPanResponderMove: (_, gesture) => {
      if (gesture.dx < 0) pan.setValue(gesture.dx);
    },
    onPanResponderRelease: (_, gesture) => {
      if (gesture.dx < -120) {
        Animated.timing(pan, { toValue: -SW, duration: 200, useNativeDriver: true })
          .start(() => onDelete(record.id));
      } else {
        Animated.spring(pan, { toValue: 0, useNativeDriver: true }).start();
      }
    },
  });

  const isFake = record.label === 'FAKE';
  const borderColor = isFake ? theme.colors.fake : theme.colors.real;
  const time = new Date(record.timestamp);
  const timeStr = time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const dateStr = time.toLocaleDateString([], { month: 'short', day: 'numeric' });

  return (
    <View style={styles.cardWrapper}>
      {/* Delete background */}
      <View style={styles.deleteBackground}>
        <Text style={styles.deleteIcon}>✕</Text>
        <Text style={styles.deleteText}>DELETE</Text>
      </View>

      <Animated.View
        style={[styles.card, { borderLeftColor: borderColor, transform: [{ translateX: pan }] }]}
        {...panResponder.panHandlers}
      >
        {/* Top row */}
        <View style={styles.cardHeader}>
          <View style={[styles.labelBadge, { backgroundColor: isFake ? theme.colors.fakeDim : theme.colors.realDim }]}>
            <Text style={[styles.labelText, { color: borderColor }]}>
              {isFake ? '⚠ FAKE' : '✓ REAL'}
            </Text>
          </View>
          <Text style={styles.cardTime}>{dateStr} • {timeStr}</Text>
        </View>

        {/* Stats row */}
        <View style={styles.cardStats}>
          <View style={styles.cardStat}>
            <Text style={styles.cardStatValue}>{(record.p_fake * 100).toFixed(1)}%</Text>
            <Text style={styles.cardStatLabel}>P(FAKE)</Text>
          </View>
          <View style={styles.cardStat}>
            <Text style={styles.cardStatValue}>{(record.confidence * 100).toFixed(0)}%</Text>
            <Text style={styles.cardStatLabel}>CONF</Text>
          </View>
          <View style={styles.cardStat}>
            <Text style={styles.cardStatValue}>{record.durationMs}ms</Text>
            <Text style={styles.cardStatLabel}>TIME</Text>
          </View>
          <View style={[styles.cardStat, styles.riskStat]}>
            <Text style={[styles.cardStatValue, {
              color: record.riskLevel === 'CRITICAL' || record.riskLevel === 'HIGH'
                ? theme.colors.fake
                : record.riskLevel === 'MEDIUM'
                ? theme.colors.warning
                : theme.colors.real
            }]}>{record.riskLevel}</Text>
            <Text style={styles.cardStatLabel}>RISK</Text>
          </View>
        </View>

        {/* Reason */}
        <Text style={styles.cardReason}>{record.reason}</Text>
      </Animated.View>
    </View>
  );
}

// ─── Segment Control ──────────────────────────────────────────────────────
function SegmentControl({
  activeTab, onTabChange,
}: {
  activeTab: 'scans' | 'calls';
  onTabChange: (tab: 'scans' | 'calls') => void;
}) {
  return (
    <View style={styles.segmentContainer}>
      <TouchableOpacity
        style={[styles.segmentTab, activeTab === 'scans' && styles.segmentTabActive]}
        onPress={() => onTabChange('scans')}
      >
        <Text style={[styles.segmentText, activeTab === 'scans' && styles.segmentTextActive]}>
          VOICE SCANS
        </Text>
      </TouchableOpacity>
      <TouchableOpacity
        style={[styles.segmentTab, activeTab === 'calls' && styles.segmentTabActive]}
        onPress={() => onTabChange('calls')}
      >
        <Text style={[styles.segmentText, activeTab === 'calls' && styles.segmentTextActive]}>
          CALL EVENTS
        </Text>
      </TouchableOpacity>
    </View>
  );
}

// ─── Call Event Card ──────────────────────────────────────────────────────
function CallEventCard({ event }: { event: CallScreenEvent }) {
  const riskColorMap: Record<string, string> = {
    SPOOFED: theme.colors.fake,
    HIGH: theme.colors.fake,
    MEDIUM: theme.colors.warning,
    LOW: theme.colors.real,
    SAFE: theme.colors.real,
  };
  const color = riskColorMap[event.riskLevel] ?? theme.colors.textMuted;
  const time = new Date(event.timestamp);
  const timeStr = time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const dateStr = time.toLocaleDateString([], { month: 'short', day: 'numeric' });

  return (
    <View style={[styles.card, { borderLeftColor: color }]}>
      <View style={styles.cardHeader}>
        <View style={[styles.labelBadge, {
          backgroundColor: event.riskLevel === 'SPOOFED' || event.riskLevel === 'HIGH'
            ? theme.colors.fakeDim : event.riskLevel === 'SAFE' || event.riskLevel === 'LOW'
            ? theme.colors.realDim : theme.colors.warningDim,
        }]}>
          <Text style={[styles.labelText, { color }]}>
            {event.riskLevel === 'SPOOFED' ? '⚠ SPOOFED' : event.riskLevel}
          </Text>
        </View>
        <Text style={styles.cardTime}>{dateStr} • {timeStr}</Text>
      </View>

      <View style={styles.callEventInfo}>
        <Text style={styles.callEventName} numberOfLines={1}>
          {event.contactName || event.phoneNumber}
        </Text>
        {event.contactName && (
          <Text style={styles.callEventNumber}>{event.phoneNumber}</Text>
        )}
      </View>

      <View style={styles.cardStats}>
        <View style={styles.cardStat}>
          <Text style={[styles.cardStatValue, { color }]}>{event.riskLevel}</Text>
          <Text style={styles.cardStatLabel}>RISK</Text>
        </View>
        <View style={styles.cardStat}>
          <Text style={styles.cardStatValue}>{(event.riskScore * 100).toFixed(0)}%</Text>
          <Text style={styles.cardStatLabel}>SCORE</Text>
        </View>
        <View style={styles.cardStat}>
          <Text style={[styles.cardStatValue, {
            color: event.verificationStatus === 'PASSED' ? theme.colors.real
              : event.verificationStatus === 'FAILED' ? theme.colors.fake
              : theme.colors.warning,
          }]}>
            {event.verificationStatus === 'PASSED' ? 'PASS'
              : event.verificationStatus === 'FAILED' ? 'FAIL'
              : 'N/A'}
          </Text>
          <Text style={styles.cardStatLabel}>STIR</Text>
        </View>
        <View style={styles.cardStat}>
          <Text style={[styles.cardStatValue, {
            color: event.isContactMatch ? theme.colors.accent : theme.colors.textMuted,
          }]}>
            {event.isContactMatch ? 'YES' : 'NO'}
          </Text>
          <Text style={styles.cardStatLabel}>CONTACT</Text>
        </View>
      </View>

      {event.reasons.length > 0 && (
        <Text style={styles.cardReason} numberOfLines={2}>
          {event.reasons[0]}
        </Text>
      )}
    </View>
  );
}

// ─── Empty State ──────────────────────────────────────────────────────────
function EmptyState() {
  return (
    <View style={styles.empty}>
      <Text style={styles.emptyIcon}>◎</Text>
      <Text style={styles.emptyTitle}>No scans yet</Text>
      <Text style={styles.emptySubtitle}>
        Tap Scan on the Home tab to analyze{'\n'}a call and results will appear here.
      </Text>
    </View>
  );
}

// ─── Call Events Empty State ──────────────────────────────────────────────
function CallEventsEmptyState() {
  return (
    <View style={styles.empty}>
      <Text style={styles.emptyIcon}>◇</Text>
      <Text style={styles.emptyTitle}>No call events</Text>
      <Text style={styles.emptySubtitle}>
        Enable call monitoring on the Detect tab{'\n'}to screen incoming calls automatically.
      </Text>
    </View>
  );
}

// ─── Main Screen ──────────────────────────────────────────────────────────
export default function HistoryScreen() {
  const { records, loading, deleteRecord, clearAll, todayStats } = useHistory();
  const { events, clearEvents } = useCallEventsStore();
  const [activeTab, setActiveTab] = useState<'scans' | 'calls'>('scans');
  const stats = todayStats();

  const handleClearAll = () => {
    const title = activeTab === 'scans' ? 'Clear Scan History' : 'Clear Call Events';
    const message = activeTab === 'scans'
      ? 'This will permanently delete all scan history.'
      : 'This will permanently delete all call screening events.';
    const onPress = activeTab === 'scans' ? clearAll : clearEvents;

    Alert.alert(title, message, [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Delete All', style: 'destructive', onPress },
    ]);
  };

  const currentData = activeTab === 'scans' ? records : events;
  const spoofedCount = events.filter(e => e.riskLevel === 'SPOOFED').length;

  return (
    <View style={styles.container}>
      {/* Header */}
      <View style={styles.header}>
        <View>
          <Text style={styles.headerLabel}>SCAN</Text>
          <Text style={styles.headerTitle}>HISTORY</Text>
        </View>
        {currentData.length > 0 && (
          <TouchableOpacity style={styles.clearButton} onPress={handleClearAll}>
            <Text style={styles.clearText}>CLEAR ALL</Text>
          </TouchableOpacity>
        )}
      </View>

      {/* Segment Control */}
      <SegmentControl activeTab={activeTab} onTabChange={setActiveTab} />

      {activeTab === 'scans' ? (
        <>
          {records.length > 0 && <StatsBanner total={stats.total} fakeCount={stats.fakeCount} />}
          {loading ? (
            <View style={styles.empty}>
              <Text style={styles.emptyTitle}>Loading…</Text>
            </View>
          ) : records.length === 0 ? (
            <EmptyState />
          ) : (
            <FlatList
              data={records}
              keyExtractor={item => item.id}
              renderItem={({ item }) => (
                <SwipeableCard record={item} onDelete={deleteRecord} />
              )}
              contentContainerStyle={styles.list}
              showsVerticalScrollIndicator={false}
            />
          )}
        </>
      ) : (
        <>
          {events.length > 0 && (
            <StatsBanner total={events.length} fakeCount={spoofedCount} />
          )}
          {events.length === 0 ? (
            <CallEventsEmptyState />
          ) : (
            <FlatList
              data={events}
              keyExtractor={item => item.id}
              renderItem={({ item }) => <CallEventCard event={item} />}
              contentContainerStyle={styles.list}
              showsVerticalScrollIndicator={false}
            />
          )}
        </>
      )}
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
    justifyContent:  'space-between',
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
  clearButton: {
    borderWidth:    1,
    borderColor:    theme.colors.fake,
    borderRadius:   theme.radius.sm,
    paddingHorizontal: 12,
    paddingVertical: 6,
    marginBottom:    4,
  },
  clearText: {
    fontFamily: theme.fonts.mono,
    fontSize:   9,
    color:       theme.colors.fake,
    letterSpacing: 1.5,
    fontWeight: '700',
  },
  // Stats Banner
  statsBanner: {
    flexDirection:  'row',
    backgroundColor: theme.colors.surface,
    borderBottomWidth: 1,
    borderBottomColor: theme.colors.border,
    paddingVertical: 16,
  },
  statItem: {
    flex:       1,
    alignItems: 'center',
    gap:        4,
  },
  statDivider: {
    borderLeftWidth: 1,
    borderRightWidth: 1,
    borderColor:     theme.colors.border,
  },
  statNumber: {
    fontFamily: theme.fonts.mono,
    fontSize:   24,
    fontWeight: '700',
    color:       theme.colors.textPrimary,
  },
  statDesc: {
    fontFamily:   theme.fonts.mono,
    fontSize:     8,
    letterSpacing: 1.5,
    color:         theme.colors.textSecondary,
  },
  // List
  list: {
    padding: 16,
    gap:     12,
    paddingBottom: 32,
  },
  // Card
  cardWrapper: {
    position: 'relative',
    overflow: 'hidden',
    borderRadius: theme.radius.md,
  },
  deleteBackground: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: theme.colors.fake,
    borderRadius:    theme.radius.md,
    justifyContent:  'center',
    alignItems:      'flex-end',
    paddingRight:    24,
    flexDirection:   'row',
    gap:             8,
    paddingBottom:   0,
    alignSelf:       'center',
  },
  deleteIcon: {
    position: 'absolute',
    right:    24,
    top:      '50%',
    color:    '#fff',
    fontSize: 16,
    fontWeight: '700',
  },
  deleteText: {
    position: 'absolute',
    right:    44,
    top:      '50%',
    color:    '#fff',
    fontFamily: theme.fonts.mono,
    fontSize:   9,
    letterSpacing: 1,
    fontWeight: '700',
  },
  card: {
    backgroundColor: theme.colors.surface,
    borderRadius:    theme.radius.md,
    padding:         16,
    borderLeftWidth: 3,
    borderWidth:     1,
    borderColor:     theme.colors.border,
    gap:             12,
  },
  cardHeader: {
    flexDirection:  'row',
    alignItems:     'center',
    justifyContent: 'space-between',
  },
  labelBadge: {
    paddingHorizontal: 10,
    paddingVertical:   4,
    borderRadius:      theme.radius.sm,
  },
  labelText: {
    fontFamily:   theme.fonts.mono,
    fontSize:     11,
    fontWeight:   '700',
    letterSpacing: 1,
  },
  cardTime: {
    fontFamily: theme.fonts.mono,
    fontSize:   10,
    color:       theme.colors.textSecondary,
    letterSpacing: 0.5,
  },
  cardStats: {
    flexDirection: 'row',
    gap:           8,
  },
  cardStat: {
    flex:           1,
    backgroundColor: theme.colors.bg,
    borderRadius:   theme.radius.sm,
    padding:        8,
    alignItems:     'center',
    gap:            2,
  },
  riskStat: {},
  cardStatValue: {
    fontFamily: theme.fonts.mono,
    fontSize:   13,
    fontWeight: '700',
    color:       theme.colors.textPrimary,
  },
  cardStatLabel: {
    fontFamily:   theme.fonts.mono,
    fontSize:     7,
    letterSpacing: 1,
    color:         theme.colors.textMuted,
  },
  cardReason: {
    fontFamily: theme.fonts.body,
    fontSize:   12,
    color:       theme.colors.textSecondary,
    lineHeight:  18,
  },
  // Empty
  empty: {
    flex:           1,
    justifyContent: 'center',
    alignItems:     'center',
    gap:            16,
    paddingHorizontal: 48,
  },
  emptyIcon: {
    fontSize: 64,
    color:     theme.colors.textMuted,
  },
  emptyTitle: {
    fontFamily:   theme.fonts.mono,
    fontSize:     18,
    fontWeight:   '700',
    color:         theme.colors.textSecondary,
    letterSpacing: 2,
  },
  emptySubtitle: {
    fontFamily: theme.fonts.body,
    fontSize:   13,
    color:       theme.colors.textMuted,
    textAlign:  'center',
    lineHeight:  20,
  },
  // Segment Control
  segmentContainer: {
    flexDirection:  'row',
    backgroundColor: theme.colors.bgDeep,
    borderBottomWidth: 1,
    borderBottomColor: theme.colors.border,
    paddingHorizontal: 16,
  },
  segmentTab: {
    flex:          1,
    paddingVertical: 12,
    alignItems:    'center',
    borderBottomWidth: 2,
    borderBottomColor: 'transparent',
  },
  segmentTabActive: {
    borderBottomColor: theme.colors.accent,
  },
  segmentText: {
    fontFamily:   theme.fonts.mono,
    fontSize:     10,
    letterSpacing: 1.5,
    color:         theme.colors.textMuted,
    fontWeight:   '700',
  },
  segmentTextActive: {
    color: theme.colors.accent,
  },
  // Call event card
  callEventInfo: {
    gap: 2,
  },
  callEventName: {
    fontFamily: theme.fonts.mono,
    fontSize:   15,
    fontWeight: '700',
    color:       theme.colors.textPrimary,
  },
  callEventNumber: {
    fontFamily: theme.fonts.mono,
    fontSize:   11,
    color:       theme.colors.textSecondary,
  },
});
