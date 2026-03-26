// engine/riskScoring.ts
// Multi-signal risk scoring for incoming call verification.
// Combines STIR/SHAKEN attestation, contact matching, call timing,
// and optional voice ML score into a single trust assessment.
// All processing on-device. Zero network calls.

export type VerificationStatus = 'PASSED' | 'FAILED' | 'NOT_VERIFIED';
export type RiskLevel = 'SAFE' | 'LOW' | 'MEDIUM' | 'HIGH' | 'SPOOFED';
export type Recommendation = 'ALLOW' | 'WARN' | 'BLOCK';

export interface RiskSignals {
  verificationStatus: VerificationStatus;
  isContactMatch: boolean;        // caller ID matches a trusted contact
  isTrustedContact: boolean;      // the matched contact is marked as trusted
  callHour?: number;              // 0-23, hour of the call
  voiceMLScore?: number;          // 0-1, p_fake from the existing MLP pipeline
}

export interface RiskAssessment {
  score: number;                  // 0-1, higher = more suspicious
  level: RiskLevel;
  reasons: string[];
  recommendation: Recommendation;
}

// ── Signal weights ──────────────────────────────────────────────────────────
const WEIGHT_ATTESTATION     = 0.40;
const WEIGHT_CONTACT_SPOOF   = 0.30;
const WEIGHT_TIMING          = 0.15;
const WEIGHT_VOICE_ML        = 0.15;

// ── Attestation scoring ─────────────────────────────────────────────────────
function scoreAttestation(status: VerificationStatus): { score: number; reason?: string } {
  switch (status) {
    case 'PASSED':
      return { score: 0.0 };
    case 'FAILED':
      return { score: 0.85, reason: 'STIR/SHAKEN verification failed — caller identity not verified by carrier.' };
    case 'NOT_VERIFIED':
      return { score: 0.45, reason: 'STIR/SHAKEN attestation unavailable — carrier did not verify caller.' };
  }
}

// ── Contact spoofing scoring ────────────────────────────────────────────────
function scoreContactSpoof(
  isMatch: boolean,
  isTrusted: boolean,
  attestation: VerificationStatus,
): { score: number; reason?: string } {
  if (isMatch && isTrusted && attestation === 'FAILED') {
    return {
      score: 1.0,
      reason: 'Caller claims to be a trusted contact but carrier verification FAILED — likely spoofed.',
    };
  }
  if (isMatch && isTrusted && attestation === 'NOT_VERIFIED') {
    return {
      score: 0.65,
      reason: 'Caller matches a trusted contact but attestation is unavailable — exercise caution.',
    };
  }
  if (isMatch && isTrusted && attestation === 'PASSED') {
    return { score: 0.0 };
  }
  if (!isMatch) {
    return { score: 0.2, reason: 'Caller is not in your trusted contacts.' };
  }
  return { score: 0.3 };
}

// ── Timing anomaly scoring ──────────────────────────────────────────────────
function scoreTiming(callHour?: number): { score: number; reason?: string } {
  if (callHour === undefined) return { score: 0 };
  // Late night / early morning calls are more suspicious
  if (callHour >= 2 && callHour < 6) {
    return { score: 0.6, reason: `Unusual call time (${callHour}:00) — late night/early morning.` };
  }
  if (callHour >= 0 && callHour < 2) {
    return { score: 0.4, reason: `Late night call (${callHour}:00).` };
  }
  return { score: 0 };
}

// ── Voice ML scoring ────────────────────────────────────────────────────────
function scoreVoiceML(pFake?: number): { score: number; reason?: string } {
  if (pFake === undefined) return { score: 0 };
  if (pFake >= 0.7) {
    return { score: pFake, reason: `Voice analysis indicates ${(pFake * 100).toFixed(0)}% probability of synthetic speech.` };
  }
  if (pFake >= 0.4) {
    return { score: pFake, reason: `Voice analysis shows some artificial characteristics (${(pFake * 100).toFixed(0)}%).` };
  }
  return { score: pFake };
}

// ── Main risk scoring function ──────────────────────────────────────────────
export function calculateRiskScore(signals: RiskSignals): RiskAssessment {
  const reasons: string[] = [];

  const att = scoreAttestation(signals.verificationStatus);
  if (att.reason) reasons.push(att.reason);

  const spoof = scoreContactSpoof(
    signals.isContactMatch,
    signals.isTrustedContact,
    signals.verificationStatus,
  );
  if (spoof.reason) reasons.push(spoof.reason);

  const timing = scoreTiming(signals.callHour);
  if (timing.reason) reasons.push(timing.reason);

  const voice = scoreVoiceML(signals.voiceMLScore);
  if (voice.reason) reasons.push(voice.reason);

  // Weighted sum
  const score = Math.min(1.0,
    att.score    * WEIGHT_ATTESTATION +
    spoof.score  * WEIGHT_CONTACT_SPOOF +
    timing.score * WEIGHT_TIMING +
    voice.score  * WEIGHT_VOICE_ML
  );

  // Map score to level
  let level: RiskLevel;
  if (score >= 0.75)      level = 'SPOOFED';
  else if (score >= 0.55) level = 'HIGH';
  else if (score >= 0.35) level = 'MEDIUM';
  else if (score >= 0.15) level = 'LOW';
  else                     level = 'SAFE';

  // Override: if trusted contact + FAILED attestation, always SPOOFED
  if (signals.isContactMatch && signals.isTrustedContact && signals.verificationStatus === 'FAILED') {
    level = 'SPOOFED';
  }

  // Recommendation
  let recommendation: Recommendation;
  if (level === 'SPOOFED')               recommendation = 'BLOCK';
  else if (level === 'HIGH')             recommendation = 'WARN';
  else if (level === 'MEDIUM')           recommendation = 'WARN';
  else                                    recommendation = 'ALLOW';

  if (reasons.length === 0) {
    reasons.push('All verification signals look good.');
  }

  return { score, level, reasons, recommendation };
}
