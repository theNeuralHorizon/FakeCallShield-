# FakeCallShield

**On-device AI that detects fake and spoofed phone calls in real time. 100% offline — no data ever leaves your phone.**

> **Status: experimental.** On voices it never heard, the detector caught 80% of synthetic clips and wrongly flagged 9% of real people speaking languages new to it. With phone-like damage it caught only about half. Treat a warning as a hint, and never treat "authentic" as proof. See [Measured results](#measured-results).

<img src="docs/scan.png" width="300" alt="The Detect screen after a scan: a red ring reading 99% spoofed, with the three sound features that differed most from human speech">

*A synthetic voice played into the scan, running in a browser.*

---

## What It Does

FakeCallShield is an Android application that detects fake, spoofed, and AI-generated phone calls entirely on-device. Rising phone scams exploit caller ID spoofing to impersonate trusted contacts, making it nearly impossible for users to distinguish real calls from fraudulent ones. FakeCallShield solves this by combining carrier-level verification with neural network voice analysis — all without any internet connection.

### Core Features

- **Call Screening** — Intercepts incoming calls via Android CallScreeningService and verifies caller identity through STIR/SHAKEN carrier-level attestation
- **AI Voice Detection** — Analyzes speech using 154 features and a small neural network to classify audio as human or AI-generated
- **Contact Protection** — Mark trusted contacts; get a full-screen alert, or a notification when the app is closed, if the carrier says a call from their number is spoofed
- **Live Analysis** — Continuous voice analysis during active calls using a 3-second sliding window with rolling confidence
- **Zero Network** — No internet, no cloud, no analytics, no data collection. Ever.

---

## How It Works

### Voice Analysis Pipeline

The ML engine extracts **154 acoustic features** from audio and feeds them into an on-device neural network. The first 104 features are:

| Feature Group | Count | Description |
|---|---|---|
| MFCC + Delta + Delta-Delta | 78 | Mel-frequency cepstral coefficients with velocity and acceleration |
| Spectral | 12 | Centroid, spread, flux, rolloff, ZCR, RMS (mean + std) |
| Pitch Jitter | 3 | Local jitter, RAP, PPQ5 — measures pitch irregularity |
| Amplitude Shimmer | 3 | Local shimmer, APQ3, APQ5 — measures amplitude perturbation |
| Harmonic-to-Noise Ratio | 1 | Ratio of harmonic to noise energy in speech |
| F0 Contour Statistics | 4 | Pitch range, variation, rate of change, dynamics |
| Phase Continuity | 2 | Inter-frame phase difference variance (vocoders disrupt this) |
| Spectral Smoothness | 1 | Spectral envelope regularity (TTS tends to be smoother) |

**Why these features?** Real human speech has natural irregularities — micro-variations in pitch (jitter), amplitude (shimmer), and breath noise that AI voice synthesis struggles to replicate perfectly. The model learns to detect these subtle differences.

The other 50 are CQCC (40), group delay (4) and modulation spectrum (6).

### Neural Network

```
Input (154 features) --> Dense(384, ReLU) --> Dense(1, Sigmoid) --> P(fake)
```

- Trained on 6,655 recordings: people speaking 33 languages, and synthetic voices from several engines.
- Every recording is used twice, as recorded and with random echo, noise, tone changes and a phone-like channel. Both classes get the same treatment.
- Features come from `engine/mfcc.ts` itself, so training and the app cannot disagree.
- 50% is the calibrated threshold. In cross-validation it flags 5% of real clips.

### Measured results

Run on 25 December 2026 with the shipped engine and weights, one 3-second window per recording. No voice engine, language or recording set below was used for training or tuning.

| Recordings the model never heard | Flagged as fake | Previous model |
|---|---|---|
| Real people, 9 languages (FLEURS) | 49 of 540 (9%) | 498 of 540 |
| Real people, recorded across rooms (VOiCES) | 1 of 400 (0.3%) | 399 of 400 |
| Synthetic, Supertonic | 90 of 100 | 99 of 100 |
| Synthetic, MMS English | 90 of 100 | 85 of 100 |
| Synthetic, MMS Spanish | 77 of 100 | 99 of 100 |
| Synthetic, Pocket TTS (voice cloning) | 74 of 98 | 59 of 98 |
| Synthetic, MeloTTS English | 67 of 100 | 70 of 100 |

The previous model caught many fakes only because it flagged nearly everyone.

**Known weak spots**

- **Phone-like audio.** With simulated echo, noise and phone channels, it caught 28% to 67% of the fakes, depending on the engine (51% on average).
- **Some real speakers.** 17 of 60 Danish and 11 of 60 Hebrew speakers were flagged. Telugu, Assamese, Odia and Thai had 0 to 3 of 60.
- **Converted real voices.** Recordings of real people that were only passed through a vocoder were not detected in our experiments, so they were left out of training. Voice conversion may slip through.

**Not tested:** real phone calls, the Android app on a device, commercial voice services such as ElevenLabs, and studio-quality recordings of real people. Speakers may repeat within a set, so real error rates can differ.

`npm test` checks that the shipped engine still gives its recorded scores on three generated sounds, that only decoded audio reaches it, that scan history is kept correctly, and that warnings follow the sound and vibration settings. It catches accidental changes. It does not measure accuracy.

Repeat the test on your own recordings (16 kHz mono WAV, 3 seconds or longer):

```bash
npx tsx scripts/evaluate.ts --real path/to/human --fake path/to/synthetic
```

### Call Screening

- Android `CallScreeningService` intercepts incoming calls at the OS level
- Checks **STIR/SHAKEN** attestation (carrier-level caller verification)
- Matches caller ID against your trusted contacts list
- Risk score from attestation (40%), contact match (30%) and time of day (15%). The other 15% is reserved for the voice score, which is not connected yet
- A trusted number that fails the carrier check also gets an Android notification, so the warning does not need the app to be open. Carriers that send no check result give no warning
- Must respond within 5 seconds — all processing is local and fast

### Real-Time Streaming

During active calls:
1. Native `AudioRecord` captures audio (tries VOICE_CALL → VOICE_DOWNLINK → MIC)
2. 3-second PCM chunks streamed to TypeScript via React Native bridge
3. Feature extraction + inference runs on each chunk (about 0.3 s per chunk on one server CPU core, not timed on a phone)
4. Rolling average across last 5 predictions for stable confidence

---

## Tech Stack

| Layer | Technology |
|---|---|
| **App Framework** | React Native 0.76 + Expo SDK 52 |
| **Language (App)** | TypeScript |
| **Language (Native)** | Kotlin |
| **ML Inference** | Pure TypeScript MLP (no TensorFlow/ONNX dependency) |
| **ML Training** | Python + scikit-learn, features from the app's engine |
| **State Management** | Zustand + AsyncStorage |
| **Call Screening** | Android CallScreeningService + STIR/SHAKEN |
| **Audio Capture** | Android AudioRecord (native module) |
| **UI** | Custom dark theme with animated components |

---

## Project Structure

```
FakeCallShield/
├── app/                          # Expo Router screens
│   ├── (tabs)/
│   │   ├── index.tsx             # Detection + monitoring dashboard
│   │   ├── contacts.tsx          # Trusted contacts management
│   │   ├── history.tsx           # Scan history + call events
│   │   └── settings.tsx          # App settings + call screening config
│   └── _layout.tsx               # Root layout + event wiring
├── engine/                       # Core ML + audio processing
│   ├── mfcc.ts                   # 154-feature extraction (TypeScript)
│   ├── inference.ts              # MLP forward pass + feature-derived reasons
│   ├── pipeline.ts               # Record → extract → classify pipeline
│   ├── pcm.ts                    # Recorded bytes → samples
│   ├── streamingPipeline.ts      # Real-time streaming analysis
│   ├── warning.ts                # Sound and vibration for a detected fake
│   ├── contacts.ts               # Contact loading + phone number matching
│   ├── callScreening.ts          # Native call screening bridge
│   └── riskScoring.ts            # Multi-signal risk assessment
├── store/                        # Zustand state stores
│   ├── settingsStore.ts
│   ├── contactsStore.ts
│   └── callEventsStore.ts
├── components/
│   └── SpoofAlert.tsx            # Full-screen spoofed call warning
├── ml/                           # Python ML training pipeline
│   ├── build_clips.py            # Recordings -> 3-second training clips
│   ├── train_real.py             # Trains and exports the shipped model
│   ├── generate_data.py          # Older pipeline from here down
│   ├── preprocess.py             # Audio normalization + trimming
│   ├── features.py               # 104-feature extraction (Python)
│   ├── train.py                  # MLP training + ROC calibration
│   ├── eval.py                   # Evaluation + plots
│   ├── export_weights.py         # Export to model_weights.json
│   ├── infer.py                  # Single-file inference
│   └── run_pipeline.py           # Full pipeline orchestrator
├── scripts/
│   ├── extractFeatures.ts        # Training features from the app's engine
│   └── evaluate.ts               # Counts mistakes on your recordings
├── android/                      # Native Android code
│   └── app/src/main/java/com/fakecallshield/app/
│       ├── FakeCallScreeningService.kt  # CallScreeningService
│       ├── CallScreeningModule.kt       # RN bridge for screening
│       ├── AudioCaptureModule.kt        # In-call audio capture
│       └── ...
├── assets/
│   └── model_weights.json        # Trained model (weights + stats + calibration)
├── plugins/
│   └── withCallScreening.js      # Expo config plugin
└── constants/
    └── theme.ts                  # Dark UI theme
```

---

## Getting Started

### Prerequisites

- Node.js 18+ (22 for `npm test`)
- Python 3.10+ (for ML training)
- Android Studio with SDK 35
- Physical Android device (not emulator — needs real audio)

### 1. Install Dependencies

```bash
git clone git@github.com:theNeuralHorizon/FakeCallShield-.git
cd FakeCallShield-
npm install
```

### 2. Train the ML Model

The trained model is already in `assets/model_weights.json`, so you can skip this step. To train your own, collect 16 kHz mono WAV files and list them in a `manifest.csv` (columns are described in `ml/build_clips.py`):

```bash
pip install numpy scipy scikit-learn soundfile
python ml/build_clips.py manifest.csv clips/
npx tsx scripts/extractFeatures.ts clips/
python ml/train_real.py clips/
```

The last command overwrites `assets/model_weights.json` and prints how often each held-out voice was flagged. The audio itself is not in this repo. The shipped model used:

- **Real speech:** [FLEURS](https://huggingface.co/datasets/google/fleurs) in 33 languages for training and 9 others for testing, plus the VOiCES room recordings (AWS bucket `lab41openaudiocorpus`) for testing.
- **Synthetic speech:** voices from the [sherpa-onnx model list](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models): Piper, Coqui, VITS, Kokoro, Matcha and KittenTTS for training. Supertonic, Pocket TTS, MeloTTS and MMS for testing.

These voices and recordings have their own licenses, and some may not allow commercial use. Check them before you use the model commercially.

`ml/run_pipeline.py` is the older pipeline. It also overwrites `assets/model_weights.json`, with a model that has the problems described in [pull request 2](https://github.com/theNeuralHorizon/FakeCallShield-/pull/2).

### 3. Try It in a Browser

```bash
npx expo start --web
```

The voice scan and its history work with your computer's microphone. Call screening, live analysis and contacts need Android.

### 4. Build for Android

```bash
cd android
./gradlew assembleDebug
```

Do not run `npx expo prebuild --clean`. It recreates the `android/` folder and deletes the Kotlin code for call screening and recording.

Or open the `android/` folder in Android Studio and click Run.

### 5. Run on Device

```bash
npx expo run:android
```

---

## Permissions

| Permission | Purpose |
|---|---|
| `RECORD_AUDIO` | Voice recording for ML analysis |
| `READ_CONTACTS` | Identify trusted contacts for spoof detection |
| `READ_PHONE_STATE` | Call screening functionality |
| `READ_CALL_LOG` | Call history for pattern analysis |
| `VIBRATE` | Haptic alerts on fake call detection |
| `POST_NOTIFICATIONS` | Warn about a spoofed call when the app is closed |

All permissions are used locally. No data is transmitted.

---

## Privacy

- **Zero data collection** — No audio, metadata, analytics, or usage data is ever transmitted
- **Zero network requests** — The app functions fully offline with no internet requirement
- **Zero third-party services** — No analytics, crash reporting, advertising, or cloud services
- **Local storage only** — Scan history stored via AsyncStorage on-device; deletable anytime
- **Open source** — Verify the privacy claims yourself by reading the code

---

## Architecture Decisions

**Why TypeScript for ML inference instead of TensorFlow Lite?**
Eliminates a 5MB+ native dependency. The MLP forward pass is ~2ms in pure TypeScript — fast enough for real-time use. No JNI bridge overhead.

**Why not use iOS CallKit?**
iOS CallKit only supports static blocklists via Call Directory Extension. It cannot dynamically screen calls or access caller details in real time. Android's CallScreeningService is fundamentally more capable for this use case.

**Why 154 features instead of raw audio / deep learning?**
Hand-crafted features (jitter, shimmer, HNR) capture the exact acoustic properties that differentiate human from synthetic speech. They're interpretable (the app can explain *why* it flagged a call), lightweight (no GPU needed), and fast enough for the 5-second Android call screening timeout.

---

## License

MIT

---

*Built for the purpose of protecting users from phone scams while preserving complete privacy.*
