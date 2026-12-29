# FakeCallShield: technical summary

How the app works inside, which choices were made, and what is still missing. For what it does, how to run it and the full test results, start with the [README](README.md).

> **Status: experimental.** Nothing here has been tested on a phone or on a real call.

## 1. The problem

Scammers fake the number a call comes from, and synthetic voices can imitate people. A list of known spam numbers does not help when the number belongs to someone you trust. FakeCallShield looks at two other signals, both on the phone itself:

- **The carrier's check of the caller's number** (STIR/SHAKEN), compared with contacts you marked as trusted.
- **The sound of the voice**, scored by a small neural network.

## 2. Tech stack

| Layer | Technology | Why |
|---|---|---|
| App | React Native 0.76, Expo SDK 52, TypeScript | One codebase for the screens and the voice engine |
| Navigation | Expo Router 4 | Routes follow the files in `app/` |
| Call screening and recording | Kotlin (`CallScreeningService`, `AudioRecord`) | Android offers these only to native code |
| Voice engine | Plain TypeScript | No TensorFlow or ONNX dependency, and training can run the same code |
| Training | Python, scikit-learn | The network is small enough to train without a GPU |
| State and storage | Zustand, AsyncStorage | Settings and history stay on the device |

## 3. How it works

### Voice scan

```
Tap SCAN
  -> record 3 seconds at 16 kHz
       Android: native AudioRecord. iOS: expo-av WAV. Browser: decoded recording
  -> stop with an error if the recording is silent
  -> 154 features                 engine/mfcc.ts
  -> scale with training statistics
  -> network 154 -> 384 -> 1      engine/inference.ts
  -> divide by the temperature (2.22), sigmoid -> P(fake)
  -> compare with the threshold (50%, adjustable in Settings)
  -> verdict, risk level and up to three features that explain it
```

### Live analysis (Android)

The native recorder tries `VOICE_CALL`, then `VOICE_DOWNLINK`, then the microphone, and sends 3-second pieces to the same engine. The screen shows the average of the last five results. Android reserves the first two sources for system apps, so a normal install should end up on the microphone and hear the other person only through the speaker.

### Incoming calls (Android 10 and later)

```
FakeCallScreeningService.onScreenCall()
  -> read the number and the carrier's result: PASSED, FAILED or NOT_VERIFIED
  -> look the number up in the trusted contacts
  -> tell the app, then let the call ring
  -> engine/riskScoring.ts gives a score, a level and the reasons
  -> SPOOFED or HIGH: full-screen warning
```

The app never blocks a call. The score is a weighted sum of carrier check (40%), contact match (30%), time of day (15%) and voice (15%). One rule overrides it: a trusted contact whose carrier check failed is always SPOOFED. That is the only case that opens the full-screen warning today. A trusted contact without a carrier result is rated MEDIUM.

## 4. Voice model

### Features (154)

| Group | Count | What it measures |
|---|---|---|
| MFCC, delta, delta-delta | 78 | Shape of the voice spectrum and how it changes |
| Spectral | 12 | Centroid, spread, flux, rolloff, zero crossings, loudness |
| Jitter, shimmer | 6 | Small irregularities in pitch and loudness |
| Harmonic-to-noise ratio | 1 | Tone compared with breath and noise |
| Pitch contour | 4 | Range, variation and movement of the pitch |
| Phase continuity, spectral smoothness | 3 | Traces some speech generators leave |
| CQCC | 40 | Spectrum with finer detail at low frequencies |
| Group delay | 4 | Phase across frequencies |
| Modulation spectrum | 6 | How loudness moves in three frequency bands |

### Training

- 6,655 recordings: people speaking 33 languages, and synthetic voices from several engines. Each is used as recorded and again with random echo, noise, tone changes and a phone-like channel.
- One hidden layer. Three networks of 128 units, trained from different seeds, are averaged into one of 384 (59,905 parameters, 0.6 MB as JSON).
- Features come from the app's own `engine/mfcc.ts`, so training and the app cannot disagree.
- The threshold comes from cross-validation that holds out whole voice engines and whole languages. It is set so that 5% of real clips are flagged.
- Code: `ml/build_clips.py`, `scripts/extractFeatures.ts` and `ml/train_real.py`. Commands are in the [README](README.md#2-train-the-ml-model).

### Results

On voices from sources never used in training, it caught 398 of 498 synthetic clips (80%). It wrongly flagged 49 of 540 real people speaking languages new to it (9%). With simulated phone damage it caught about half of the fakes. The [README](README.md#measured-results) has every test set and the weak spots.

Extracting the features takes about 0.2 to 0.3 seconds per 3-second clip on one server core, and the network itself under 1 ms. Neither was timed on a phone.

### The model before this one

Until December 2026 the app shipped a network and a random forest trained on ASVspoof 2019, with a reported accuracy of 96.3%. On recordings from other sources it flagged 498 of 540 real people as fake. A good score on data like the training set said nothing about other microphones and languages. That is why the current tests hold out whole sources. `ml/run_pipeline.py` still contains the old pipeline.

## 5. Choices

| Alternative | Why not |
|---|---|
| Large speech models such as Wav2Vec2 | Hundreds of megabytes, and harder to explain a verdict. May well detect more. Not tried here |
| TensorFlow Lite | A native dependency for a network that is two matrix multiplications |
| Kotlin only | The screens and engine could not be tried in a browser |
| iOS call screening | Apple's call directory takes fixed number lists and gives apps no access to a live call |

## 6. Faults found, and what fixed them

| Fault | Effect | Fix |
|---|---|---|
| Trained and tested on one dataset | Nearly every real person was flagged | Many sources, whole sources held out |
| Scan read a compressed recording as raw sound | 10 of 10 synthetic clips were called authentic | Record raw samples, or decode first |
| Python and TypeScript computed features differently | The model saw numbers it was not trained on | Training runs the app's own code |
| WAV reader searched only the first 100 bytes | iOS recordings start later, so it read padding as sound | Follow the file format to where the sound starts |
| `AudioRecord.read()` waits for 3 seconds of sound | The stop button seemed dead | Stop the recorder first |

## 7. Privacy

- The code makes no network requests. The one `fetch` call opens the recording that was just made on the device.
- The Android build still declares the `INTERNET` permission, and nobody has recorded its network traffic to confirm the point above.
- Scan and call history, settings and trusted contacts are stored on the device. History can be deleted in the app.
- On Android the sound stays in memory. On iOS the recorder writes a temporary file, which the app does not delete itself.

## 8. Known gaps

- **Trusted contacts are forgotten when the app restarts.** At start the app sends the screening service an empty list, and the real one follows only once the Contacts tab is opened.
- **Warnings need the app to be running.** The screening service reports only to the open app. If the app is closed, the call rings with no warning.
- **The voice score does not reach the call score.** Its 15% is always zero.
- **Phone-like sound** is where the detector is weakest, and phone calls are what the app is for.
- **Not tested:** real calls, an Android device, commercial voice services such as ElevenLabs.

## 9. Questions and answers

**How often is it wrong about a real person?**
In our tests, 9% of the time for languages it had not heard, and 1 of 400 for English recorded across rooms. Some groups did worse: 17 of 60 Danish speakers were flagged. The slider in Settings trades false alarms against missed fakes.

**Does it catch voice systems it has never heard?**
Every engine in the test set was new to it. It caught between 67% and 90% of their clips. Voices converted from a real person's recording may slip through.

**How is this different from Truecaller?**
Truecaller mainly identifies numbers. This looks at the carrier's check and the voice, so the two can be used together.

**What if someone plays a recording of a real person?**
It is not designed to notice that.

**Why does the app explain its verdict with features?**
It lists the measurements that differ most from the average human recording in the training data. They are clues, not the network's actual reasoning.
