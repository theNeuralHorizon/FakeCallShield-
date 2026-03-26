"""
generate_data.py
────────────────────────────────────────────────────────────────────────────
Generates realistic synthetic voice data with OVERLAPPING distributions
between real and fake classes. Unlike the previous version which made
the classes trivially separable, this produces challenging data that
forces the model to learn genuine discriminative features.

Real voice characteristics (wide natural variation):
  - Jitter: 0.3%–5% (varies by speaker, emotion, age)
  - Shimmer: 2%–12%
  - Pink/brown noise floor (vocal tract turbulence)
  - Non-stationary F0 with drift, micro-prosody
  - Breath noise, pauses, onset/offset transients
  - Formant bandwidth variation

Fake/AI voice characteristics (realistic modern TTS):
  - Jitter: 0.05%–0.8% (modern TTS adds some, but less than real)
  - Shimmer: 0.5%–3% (some variation, but more controlled)
  - Whiter noise characteristics (vocoder residual)
  - Smoother F0 contours, less micro-prosody
  - Unnaturally consistent formant structure
  - Phase regularity from vocoder synthesis

The distributions OVERLAP intentionally — this is what makes the
classification problem real and non-trivial.
"""

import numpy as np
import os
import wave
import logging
import argparse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DURATION    = 3
N_SAMPLES   = DURATION * SAMPLE_RATE
SEED        = 42


def write_wav(path: str, signal: np.ndarray, sr: int = SAMPLE_RATE):
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak
    pcm = (signal * 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ── Synthesis core ───────────────────────────────────────────────────────

def glottal_pulse_train(rng, f0_contour, jitter_rate, shimmer_rate, n_samples):
    """Generate a glottal pulse train with jitter and shimmer."""
    signal = np.zeros(n_samples)
    pos = 0
    amp = 1.0
    sample_idx = 0

    while pos < n_samples:
        # Get current F0 from contour
        contour_idx = min(int(pos / n_samples * len(f0_contour)), len(f0_contour) - 1)
        f0 = f0_contour[contour_idx]

        # Apply jitter (cycle-to-cycle F0 perturbation)
        period = int(SAMPLE_RATE / f0 * (1 + rng.normal(0, jitter_rate)))
        period = max(period, 8)

        # Apply shimmer (cycle-to-cycle amplitude perturbation)
        amp *= (1 + rng.normal(0, shimmer_rate))
        amp = np.clip(amp, 0.2, 3.0)

        end = min(pos + period, n_samples)
        # Rosenberg glottal pulse (more realistic than sawtooth)
        t_pulse = np.linspace(0, 1, end - pos)
        pulse = 3 * t_pulse**2 - 2 * t_pulse**3  # rising phase
        pulse[int(len(pulse)*0.6):] *= np.linspace(1, 0, len(pulse) - int(len(pulse)*0.6))  # falling
        signal[pos:end] += amp * pulse
        pos += period

    return signal


def apply_formants(signal, rng, formant_jitter=0.0):
    """Apply formant filtering with optional frequency jitter."""
    from scipy.signal import iirpeak, lfilter

    # Standard formant frequencies with variation
    base_formants = [
        (rng.uniform(600, 800), rng.uniform(60, 120)),    # F1
        (rng.uniform(1000, 1400), rng.uniform(80, 160)),  # F2
        (rng.uniform(2200, 3000), rng.uniform(100, 250)), # F3
        (rng.uniform(3200, 4000), rng.uniform(150, 300)), # F4
    ]

    filtered = signal.copy()
    for (fc, bw) in base_formants:
        # Add formant frequency jitter for natural variation
        fc_actual = fc * (1 + rng.normal(0, formant_jitter))
        w0 = fc_actual / (SAMPLE_RATE / 2)
        if w0 >= 0.99 or w0 <= 0.01:
            continue
        Q = fc_actual / bw
        b, a = iirpeak(w0, Q)
        filtered = lfilter(b, a, filtered)

    return filtered


def add_noise(signal, rng, noise_type="pink", snr_db=20):
    """Add noise at specified SNR."""
    n = len(signal)
    if noise_type == "pink":
        white = rng.normal(0, 1, n)
        # 1/f noise via cumulative sum approximation
        noise = np.cumsum(white)
        noise -= noise.mean()
        noise /= (np.std(noise) + 1e-9)
    elif noise_type == "brown":
        white = rng.normal(0, 1, n)
        noise = np.cumsum(np.cumsum(white))
        noise -= noise.mean()
        noise /= (np.std(noise) + 1e-9)
    else:  # white
        noise = rng.normal(0, 1, n)

    # Scale noise to achieve target SNR
    sig_power = np.mean(signal**2) + 1e-10
    noise_power = np.mean(noise**2) + 1e-10
    scale = np.sqrt(sig_power / (noise_power * 10**(snr_db/10)))
    return signal + scale * noise


def generate_f0_contour(rng, f0_base, n_points, variation_type="natural"):
    """Generate an F0 contour over time."""
    t = np.linspace(0, 1, n_points)

    if variation_type == "natural":
        # Natural speech: declination + micro-prosody + phrase boundaries
        declination = -f0_base * 0.1 * t  # gradual pitch fall
        # Micro-prosody: small rapid fluctuations
        micro = f0_base * 0.03 * np.sin(2 * np.pi * rng.uniform(3, 8) * t)
        # Phrase-level variation
        phrase = f0_base * rng.uniform(0.05, 0.15) * np.sin(2 * np.pi * rng.uniform(0.5, 2) * t)
        # Random walk component
        walk = np.cumsum(rng.normal(0, f0_base * 0.005, n_points))
        contour = f0_base + declination + micro + phrase + walk
    else:
        # TTS: smoother but NOT flat — modern TTS does prosody modeling
        declination = -f0_base * rng.uniform(0.02, 0.06) * t
        # Smoother phrase variation (fewer harmonics, less random)
        phrase = f0_base * rng.uniform(0.01, 0.06) * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t)
        # Very small micro-prosody (TTS adds some but less than natural)
        micro = f0_base * 0.008 * np.sin(2 * np.pi * rng.uniform(2, 5) * t)
        contour = f0_base + declination + phrase + micro

    return np.clip(contour, f0_base * 0.6, f0_base * 1.5)


# ── Sample generators ────────────────────────────────────────────────────

def make_real_sample(rng):
    """
    Human voice with natural variation. Wide parameter ranges that
    reflect real speaker diversity.
    """
    f0_base = rng.uniform(85, 280)  # full male-female range
    n_segments = rng.integers(4, 10)
    signal = np.zeros(N_SAMPLES)

    for seg_i in range(n_segments):
        seg_start = int(seg_i * N_SAMPLES / n_segments)
        seg_end = int((seg_i + 1) * N_SAMPLES / n_segments)
        seg_len = seg_end - seg_start

        # Per-segment variation (emotion, emphasis changes)
        f0_seg = f0_base * rng.uniform(0.8, 1.25)
        jitter = rng.uniform(0.002, 0.035)     # 0.2%-3.5% — natural range
        shimmer = rng.uniform(0.015, 0.08)     # 1.5%-8%

        f0_contour = generate_f0_contour(rng, f0_seg, 100, "natural")
        seg_signal = glottal_pulse_train(rng, f0_contour, jitter, shimmer, seg_len)

        # Apply formants with natural bandwidth jitter
        seg_signal = apply_formants(seg_signal, rng, formant_jitter=0.015)
        signal[seg_start:seg_end] = seg_signal

    # Breath noise and pauses
    n_pauses = rng.integers(1, 4)
    for _ in range(n_pauses):
        pause_center = rng.integers(N_SAMPLES // 8, 7 * N_SAMPLES // 8)
        pause_width = rng.integers(400, 3200)  # 25ms-200ms pauses
        start = max(0, pause_center - pause_width // 2)
        end = min(N_SAMPLES, pause_center + pause_width // 2)
        fade = np.linspace(1, 0, (end - start) // 2)
        unfade = np.linspace(0, 1, end - start - len(fade))
        envelope = np.concatenate([fade, unfade])
        signal[start:end] *= envelope[:end-start]

    # Natural amplitude envelope (breath groups)
    env = np.ones(N_SAMPLES)
    for _ in range(rng.integers(2, 5)):
        center = rng.integers(0, N_SAMPLES)
        width = rng.integers(N_SAMPLES // 6, N_SAMPLES // 2)
        env *= 1 - rng.uniform(0.2, 0.5) * np.exp(-0.5 * ((np.arange(N_SAMPLES) - center) / width) ** 2)
    signal *= env

    # Add pink/brown noise (vocal tract turbulence)
    noise_type = rng.choice(["pink", "brown"])
    snr = rng.uniform(12, 30)
    signal = add_noise(signal, rng, noise_type, snr)

    return signal


def make_fake_sample(rng):
    """
    AI/TTS voice with characteristics of modern neural TTS systems.
    Parameters OVERLAP with real voice range but are biased toward
    lower jitter/shimmer and smoother contours.
    """
    f0_base = rng.uniform(100, 250)
    n_segments = rng.integers(4, 8)
    signal = np.zeros(N_SAMPLES)

    for seg_i in range(n_segments):
        seg_start = int(seg_i * N_SAMPLES / n_segments)
        seg_end = int((seg_i + 1) * N_SAMPLES / n_segments)
        seg_len = seg_end - seg_start

        # TTS: moderate variation — modern TTS is quite good
        # These ranges INTENTIONALLY OVERLAP with real voice ranges
        f0_seg = f0_base * rng.uniform(0.92, 1.08)
        jitter = rng.uniform(0.0008, 0.015)    # 0.08%-1.5% — overlaps with real!
        shimmer = rng.uniform(0.004, 0.04)     # 0.4%-4% — overlaps with real!

        # Mix of TTS and natural-like contours (modern TTS does prosody)
        contour_type = "tts" if rng.random() < 0.7 else "natural"
        f0_contour = generate_f0_contour(rng, f0_seg, 100, contour_type)
        seg_signal = glottal_pulse_train(rng, f0_contour, jitter, shimmer, seg_len)

        # TTS: slightly more stable formants
        seg_signal = apply_formants(seg_signal, rng, formant_jitter=0.008)
        signal[seg_start:seg_end] = seg_signal

    # TTS: more uniform amplitude (dynamic range compression)
    # Apply soft compression
    rms_window = 1600  # 100ms
    for i in range(0, N_SAMPLES - rms_window, rms_window // 2):
        chunk = signal[i:i+rms_window]
        rms = np.sqrt(np.mean(chunk**2)) + 1e-10
        target_rms = 0.3
        gain = min(target_rms / rms, 3.0)
        signal[i:i+rms_window] *= gain * 0.5 + 0.5  # partial compression

    # TTS noise: whiter characteristics (vocoder residual)
    noise_type = rng.choice(["white", "pink"])  # TTS can have either
    snr = rng.uniform(18, 35)  # generally cleaner than real voice
    signal = add_noise(signal, rng, noise_type, snr)

    # Vocoder artifact: slight phase regularity in harmonics
    # Add a subtle comb-filter effect (vocoder frame boundaries)
    vocoder_frame = rng.integers(160, 320)  # 10-20ms frames typical
    if rng.random() < 0.5:
        for i in range(0, N_SAMPLES - vocoder_frame, vocoder_frame):
            # Slight discontinuity at frame boundaries
            if i > 0:
                signal[i] = signal[i] * 0.95 + signal[i-1] * 0.05

    return signal


# ── Main ─────────────────────────────────────────────────────────────────

def generate_dataset(n_real, n_fake, out_real, out_fake, seed=SEED):
    rng = np.random.default_rng(seed)

    os.makedirs(out_real, exist_ok=True)
    os.makedirs(out_fake, exist_ok=True)

    log.info(f"Generating {n_real} REAL samples (realistic human voice)...")
    for i in range(n_real):
        sig = make_real_sample(rng)
        write_wav(os.path.join(out_real, f"real_{i:04d}.wav"), sig)
        if (i + 1) % 500 == 0:
            log.info(f"  {i+1}/{n_real} real samples done")
    log.info(f"Done: {n_real} real samples")

    log.info(f"Generating {n_fake} FAKE samples (realistic TTS voice)...")
    for i in range(n_fake):
        sig = make_fake_sample(rng)
        write_wav(os.path.join(out_fake, f"fake_{i:04d}.wav"), sig)
        if (i + 1) % 500 == 0:
            log.info(f"  {i+1}/{n_fake} fake samples done")
    log.info(f"Done: {n_fake} fake samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate realistic synthetic voice dataset")
    parser.add_argument("--n_real", type=int, default=5000)
    parser.add_argument("--n_fake", type=int, default=5000)
    parser.add_argument("--out_real", type=str, default="data/raw/real")
    parser.add_argument("--out_fake", type=str, default="data/raw/fake")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    generate_dataset(args.n_real, args.n_fake, args.out_real, args.out_fake, args.seed)
    log.info("Dataset generation complete.")
