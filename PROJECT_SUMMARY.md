# FakeCallShield — Complete Technical Summary

> The model sections below describe the earlier ASVspoof model (network plus random forest, threshold 0.186). It has been replaced. The current model and its measured results are in the [README](README.md#neural-network).

## 1. What It Does

FakeCallShield is an Android application that detects fake, spoofed, and AI-generated phone calls entirely on-device. When someone calls you pretending to be a trusted contact (using caller ID spoofing) or using an AI-generated voice (deepfake), the app flags the call in real time. No audio, metadata, or call data ever leaves your phone.

## 2. The Problem It Solves

Phone scams are evolving. Fraudsters now:
- **Spoof caller IDs** to impersonate your bank, family, or boss
- **Use AI voice cloning** (ElevenLabs, Google TTS, etc.) to sound like someone you know
- **Bypass traditional spam filters** because the number appears legitimate

Existing solutions (Truecaller, carrier spam filters) only check against known spam databases. They cannot detect a NEW spoofed number or AI-generated speech. FakeCallShield fills this gap with on-device ML voice analysis + carrier-level STIR/SHAKEN verification.

## 3. Tech Stack

| Layer | Technology | Why This Choice |
|-------|-----------|----------------|
| **App Framework** | React Native 0.76 + Expo SDK 52 | Cross-platform capability, rich ecosystem, fast iteration |
| **Language (App)** | TypeScript | Type safety, better refactoring, catches bugs at compile time |
| **Language (Native)** | Kotlin | Required for Android CallScreeningService, modern Android standard |
| **ML Inference (On-Device)** | Pure TypeScript MLP + Random Forest | No TensorFlow Lite dependency, <5MB model, <25ms inference |
| **ML Training** | PyTorch (GPU) + scikit-learn (CPU) | PyTorch for MLP with CUDA on RTX 5060, sklearn for Random Forest |
| **Training Dataset** | ASVspoof 2019 LA (HuggingFace) | Gold standard for voice spoofing detection, 121K samples, 19 attack types |
| **State Management** | Zustand + AsyncStorage | Lightweight, no boilerplate, persistent storage |
| **Audio Recording** | expo-av + Native AudioRecord | expo-av for manual scans, native AudioRecord for in-call streaming |
| **Call Screening** | Android CallScreeningService | OS-level call interception with STIR/SHAKEN access |
| **Contact Integration** | expo-contacts | Read device contacts for trusted contact matching |
| **Navigation** | Expo Router v4 | File-based routing, typed routes |
| **UI** | Custom dark theme with Animated API | No UI library dependency, full control over design |

## 4. Architecture

### 4.1 Manual Voice Scan Flow

```
User taps SCAN
  -> expo-av records 3s audio
  -> WAV parsed to Float32Array
  -> preEmphasis (cached, runs once)
  -> extractMFCC (sparse Mel filterbank, cached DCT)
  -> extractSpectral (flux, ZCR, RMS on Hamming-windowed frames)
  -> extractCQCC (sparse CQ filterbank, cached DCT)
  -> computeJitter/Shimmer/HNR (autocorrelation-based F0 estimation)
  -> computeGroupDelay (STFT phase derivative)
  -> computeModulationSpectrum (1 shared FFT across 3 sub-bands)
  -> 154-dimensional feature vector
  -> StandardScaler normalization (z-score with training stats)
  -> MLP forward pass (154->256->128->64->1, ReLU, dropout-trained)
  -> Random Forest (50 trees, max depth 10)
  -> Ensemble: 0.5 x MLP + 0.5 x RF -> P(fake)
  -> Temperature scaling (T=1.407)
  -> Calibrated threshold (0.186) -> REAL or FAKE label
  -> Feature-derived explanation (actual measured values)
  -> Result displayed with risk level, confidence, latency
```

### 4.2 Real-Time Streaming Flow (During Calls)

```
Native AudioCaptureModule starts recording
  (VOICE_CALL -> VOICE_DOWNLINK -> MIC fallback)
  -> 3-second PCM chunks streamed via NativeEventEmitter
  -> Base64 decode to Float32Array (reusable buffer)
  -> Same feature extraction + inference pipeline
  -> Rolling window of 5 predictions -> smoothed confidence
  -> UI updates every 3 seconds with live P(fake) score
  -> If P(fake) > threshold -> alert user
```

### 4.3 Incoming Call Screening Flow

```
Incoming call
  -> Android invokes FakeCallScreeningService.onScreenCall()
  -> Extract phone number from call details
  -> Check STIR/SHAKEN attestation (PASSED/FAILED/NOT_VERIFIED)
  -> Match against trusted contacts in SharedPreferences
  -> Multi-signal risk scoring:
      - STIR/SHAKEN attestation (40% weight)
      - Contact match + attestation combo (30%)
      - Call timing anomaly (15%)
      - Voice ML score if available (15%)
  -> Broadcast result to React Native via LocalBroadcastManager
  -> If SPOOFED -> full-screen SpoofAlert overlay + haptic feedback
  -> respondToCall() within 5-second Android timeout
```

## 5. ML Pipeline

### 5.1 Feature Engineering (154 dimensions)

| Feature Group | Count | What It Measures |
|--------------|-------|-----------------|
| MFCC (mean+std) | 26 | Spectral envelope shape (how voice resonates) |
| Delta MFCC | 26 | Velocity of spectral changes over time |
| Delta-Delta MFCC | 26 | Acceleration of spectral changes |
| Spectral features | 12 | Centroid, spread, flux, rolloff, ZCR, RMS |
| CQCC (mean+std) | 40 | Constant-Q cepstral coefficients (better low-frequency resolution) |
| Pitch jitter | 3 | Local jitter, RAP, PPQ5 -- micro-irregularities in pitch period |
| Amplitude shimmer | 3 | APQ3, APQ5, local shimmer -- micro-variations in amplitude |
| Harmonic-to-noise ratio | 1 | Ratio of harmonic energy to noise energy |
| F0 contour stats | 4 | Pitch range, std, rate of change dynamics |
| Phase continuity | 2 | Inter-frame phase variance (vocoders disrupt phase) |
| Spectral smoothness | 1 | Inverse of spectral derivative variance |
| Group delay | 4 | Phase derivative statistics |
| Modulation spectrum | 6 | 3 sub-band envelope analysis (human speech has ~4Hz syllabic modulation) |

### 5.2 Model Architecture

**MLP (PyTorch-trained, exported to TypeScript):**
- Input: 154 features
- Hidden: 256 -> BatchNorm -> ReLU -> Dropout(0.3) -> 128 -> BatchNorm -> ReLU -> Dropout(0.3) -> 64 -> BatchNorm -> ReLU -> Dropout(0.3)
- Output: 1 (sigmoid -> P(fake))
- 81,793 parameters
- Trained with: Adam optimizer, class-weighted BCE loss, ReduceLROnPlateau, early stopping (patience=10)

**Random Forest (scikit-learn):**
- 50 trees, max depth 10, class-weighted
- Exported as JSON tree structure for TypeScript traversal

**Ensemble:**
- P(fake) = 0.5 x MLP + 0.5 x RF
- Temperature scaling: calibrated_logit = logit / T where T=1.407

### 5.3 Training Pipeline

1. **Data**: ASVspoof 2019 LA from HuggingFace -- real human voices + spoofed voices across 19 attack types
2. **Balancing**: Downsample real to match fake count (1:1), augment fake class +50%
3. **Augmentation**: Telephone codec (300-3400Hz bandpass), noise at 4 tiers, speed perturbation, room reverb, random gain
4. **Feature extraction**: 154 features per sample, parallelized across all CPU cores
5. **Training**: MLP on GPU (RTX 5060 CUDA), RF on all CPU cores, hard example mining
6. **Calibration**: ROC-based threshold via Youden's J, temperature scaling via NLL minimization
7. **Evaluation**: Accuracy, precision, recall, F1, ROC-AUC, EER, min-DCF

### 5.4 Training Results

| Metric | Value |
|--------|-------|
| Ensemble accuracy | 96.3% |
| Fake recall | 94.5% |
| Fake precision | 87.4% |
| ROC-AUC | 93.5% |
| EER | 14.9% |
| Optimal threshold | 0.186 |
| Inference latency | <25ms on phone |
| Model size | 3.9MB (JSON) |

## 6. Performance Optimizations

| Optimization | Speedup |
|---|---|
| Sparse Mel/CQ filterbanks (skip zero weights) | ~3-5x |
| Cached DCT matrices | ~2x |
| Pre-emphasis cached (was called 5x per scan) | ~5x |
| Shared Hamming window constant | ~3x |
| Modulation spectrum: 1 shared FFT across 3 bands | ~2x |
| Welford single-pass mean+std aggregation | ~4x |
| In-place ReLU + ping-pong MLP buffers | ~2x |
| Reusable Base64 decode buffer | ~2x |
| Circular prediction buffer (no .shift()) | cleaner |

**Combined: ~20-30x faster than initial implementation**

## 7. Alternatives Considered

### Framework Alternatives

| Alternative | Why Not Used | Trade-off |
|---|---|---|
| Native Android (Kotlin only) | Full CallScreeningService control | Loses cross-platform, slower UI development |
| Flutter | Good performance | Expo ecosystem richer for audio/contacts |
| PWA / Web app | No native audio access | Not viable for this use case |

### ML Alternatives

| Alternative | Why Not Used | Trade-off |
|---|---|---|
| Wav2Vec2 / HuBERT | 95M params, 360MB, needs GPU on phone | Too large for on-device |
| TensorFlow Lite | Industry standard | Adds ~5MB dependency, JNI overhead |
| Deep learning on raw audio | End-to-end, no feature engineering | Needs GPU on phone, not interpretable |
| GMM | Classic, lightweight | Lower accuracy than MLP+RF ensemble |

### Dataset Alternatives

| Alternative | Why Not Used | Trade-off |
|---|---|---|
| LibriSeVoc | Only 6 vocoders, self-vocoding | ASVspoof has 19 attack types |
| Synthetic data only | Fast to generate | 100% accuracy = model learned artificial patterns |
| In-the-Wild dataset | More realistic | Harder to get labels |

## 8. Issues Faced

### Critical Issues

1. **parseWav 100-byte search limit** -- iOS WAV files have FLLR padding at byte ~4096. Parser searched only 100 bytes, read garbage as PCM, always classified as REAL. Fix: Expanded search to 8192 bytes.

2. **Spectral flux hardcoded to 0** -- Third element of spectral features was always zero. Scaler trained on real values would corrupt inference. Fix: Implemented proper frame-to-frame power difference RMS.

3. **ZCR/RMS on raw frames instead of Hamming-windowed** -- Python training applied window first; TypeScript didn't. Doubled expected RMS. Fix: Apply Hamming window before computing both.

4. **Spectral smoothness: sum-of-squares vs true variance** -- Python used np.var() (subtracts mean). TypeScript computed mean of squares (doesn't). Fix: Compute true variance.

5. **Threshold mismatch** -- Model's optimal threshold was 0.186 but app used hardcoded 0.5. Any P(fake) between 0.186-0.5 was incorrectly labeled REAL. Fix: Read calibrated threshold from model_weights.json.

6. **Dataset class imbalance** -- Initial training kept all real (14:1 ratio), model learned to always say REAL. Fix: Downsample real to match fake, class-weighted loss.

7. **Out of memory on full ASVspoof** -- 71K eval samples x 48K floats = 12.7GB. Fix: Cap dev/eval at 5-10K, single-threaded extraction.

8. **RTX 5060 (Blackwell sm_120) not supported by PyTorch stable** -- Fix: PyTorch nightly cu128.

9. **Stop button didn't stop live analysis** -- AudioRecord.read() blocks for 3 seconds. Fix: Call recorder.stop() from stopCapture() to unblock pending read.

10. **CQCC filterbank rebuilt every frame** -- 7.4M wasted ops per scan. Fix: Precompute sparse filterbank at module load.

## 9. Privacy Architecture

| Principle | Implementation |
|---|---|
| Zero data collection | No analytics, crash reporting, or usage tracking |
| Zero network requests | Fully offline, verified with network profiler |
| Zero cloud dependencies | No API calls, no Firebase, no third-party SDKs |
| Audio never stored | Processed in memory, only label saved |
| Contact data local | Stored in AsyncStorage/SharedPreferences only |
| Model embedded in APK | model_weights.json baked into build |
| Open source | Full code available for verification |

## 10. Potential Jury Questions & Answers

### Technical

**Q: Why not use a deep learning model on raw audio?**
A: Deep models (Wav2Vec2) achieve 1-3% EER but need 360MB and GPU on phone. Our 154-feature ensemble achieves 14.9% EER with 3.9MB and <25ms inference in pure TypeScript. Trade-off: accuracy for deployability.

**Q: How do you handle channel mismatch (clean training vs phone codec)?**
A: Telephony augmentation during training -- 30% of samples processed through AMR-NB bandpass, noise injection, reverb, speed perturbation. Active research challenge.

**Q: What about new AI voice systems the model hasn't seen?**
A: ASVspoof eval set contains 13 unseen attack types (A07-A19). Our model is tested against these. For truly novel systems, retraining needed.

**Q: Why TypeScript for ML inference?**
A: No JNI bridge overhead, no native dependency, MLP is just matrix multiply -- runs in ~2ms. Bottleneck was feature extraction (FFT), not the model.

**Q: Can the app capture the other person's voice during a call?**
A: AudioSource.VOICE_CALL/VOICE_DOWNLINK need system permission not available to third-party apps. Falls back to MIC -- works with speakerphone.

**Q: What's the false positive rate?**
A: 87.4% precision at calibrated threshold -- ~12.6% false positives. Adjustable via sensitivity slider.

**Q: How does the ensemble combine MLP and RF?**
A: Simple average. MLP captures smooth non-linear boundaries; RF captures sharp threshold rules. Errors are uncorrelated, ensemble outperforms either alone by 2-4%.

### Product/Business

**Q: How is this different from Truecaller?**
A: Truecaller checks numbers against a spam database. We analyze actual voice audio and carrier verification. Complementary -- Truecaller handles spam, we handle spoofing and deepfakes.

**Q: What about iOS?**
A: iOS CallKit only supports static blocklists. Manual scan would work, but automatic screening is not possible due to Apple platform restrictions.

**Q: What if someone plays a recording of a real person?**
A: Replay attacks need additional features (room acoustics, pop noise). Our model is trained on Logical Access attacks (TTS/voice conversion). Replay detection is future work.

---

*Built for protecting users from phone scams while preserving complete privacy. All processing on-device. Zero data transmitted. Ever.*
