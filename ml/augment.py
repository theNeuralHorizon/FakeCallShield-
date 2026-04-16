"""
augment.py
Dataset balancing and telephony-realistic audio augmentation.
Simulates real phone call conditions: codec compression, background noise,
room reverb, speed variation, and gain changes.
"""

import numpy as np
import logging
from scipy.signal import butter, sosfilt, resample_poly
from math import gcd

log = logging.getLogger("PIPELINE")

SAMPLE_RATE = 16000
TARGET_LEN = SAMPLE_RATE * 3  # 48000


def _augment_one(signal, seed):
    """Multiprocessing-safe augmentation wrapper."""
    rng = np.random.RandomState(seed)
    return augment_pipeline(signal, rng)


# ── Balancing ────────────────────────────────────────────────────────────

def balance_dataset(signals, labels, attack_types=None, target_ratio=1.0, seed=42):
    """
    Balance by DOWNSAMPLING the majority class (real) to match minority (fake),
    then AUGMENTING fake with noise/codec to boost variety.

    This ensures ~1:1 ratio so the model learns both classes equally.
    """
    rng = np.random.RandomState(seed)
    real_idx = np.where(labels == 0)[0]
    fake_idx = np.where(labels == 1)[0]
    n_real = len(real_idx)
    n_fake = len(fake_idx)

    log.info(f"Balancing: {n_real} real, {n_fake} fake (ratio 1:{n_fake/max(n_real,1):.2f})")

    # Step 1: Downsample real to match fake count (with small multiplier)
    n_real_target = int(n_fake * target_ratio)
    if n_real_target < n_real:
        real_idx = rng.choice(real_idx, n_real_target, replace=False)
        log.info(f"  Downsampled real: {n_real} -> {n_real_target}")

    # Step 2: Augment fake class to add variety (50% more fakes via augmentation)
    n_aug_fake = int(n_fake * 0.5)
    log.info(f"  Augmenting {n_aug_fake} fake samples with noise/codec simulation")
    aug_signals = []
    aug_labels = []
    aug_attacks = []
    for i in range(n_aug_fake):
        src_idx = fake_idx[rng.randint(len(fake_idx))]
        aug_sig = augment_pipeline(signals[src_idx].copy(), rng)
        aug_signals.append(aug_sig)
        aug_labels.append(1)
        aug_attacks.append(attack_types[src_idx] + '_aug' if attack_types is not None else 'fake_aug')

    # Also augment some real for telephony robustness (30% of downsampled real)
    n_aug_real = int(len(real_idx) * 0.3)
    log.info(f"  Augmenting {n_aug_real} real samples with telephony simulation")
    for i in range(n_aug_real):
        src_idx = real_idx[rng.randint(len(real_idx))]
        aug_sig = augment_pipeline(signals[src_idx].copy(), rng)
        aug_signals.append(aug_sig)
        aug_labels.append(0)
        aug_attacks.append('bonafide_aug')

    # Combine
    all_idx = np.concatenate([real_idx, fake_idx])
    out_signals = list(signals[all_idx]) + aug_signals
    out_labels = list(labels[all_idx]) + aug_labels

    if attack_types is not None:
        out_attacks = list(attack_types[all_idx]) + aug_attacks
    else:
        out_attacks = ['unknown'] * len(out_signals)

    # Shuffle
    perm = rng.permutation(len(out_signals))
    out_signals = np.array(out_signals, dtype=np.float32)[perm]
    out_labels = np.array(out_labels, dtype=np.int32)[perm]
    out_attacks = np.array(out_attacks)[perm]

    n_real_final = int(np.sum(out_labels == 0))
    n_fake_final = int(np.sum(out_labels == 1))
    log.info(f"  Balanced: {n_real_final} real + {n_fake_final} fake = {len(out_signals)} total")
    log.info(f"  Final ratio: 1:{n_fake_final/max(n_real_final,1):.2f}")

    return out_signals, out_labels, out_attacks


# ── Augmentation functions ───────────────────────────────────────────────

def telephone_codec(signal, sr=SAMPLE_RATE):
    """
    Simulate AMR-NB narrowband telephone codec.
    Bandpass filter 300-3400 Hz (standard telephone bandwidth).
    """
    nyq = sr / 2
    low = 300 / nyq
    high = min(3400 / nyq, 0.99)
    sos = butter(4, [low, high], btype='bandpass', output='sos')
    filtered = sosfilt(sos, signal).astype(np.float32)
    return filtered


def add_noise(signal, rng, tier=None):
    """
    Add realistic background noise at various SNR levels.

    Tiers:
      clean (40%): no noise added
      light (25%): SNR 25-35 dB (quiet office)
      medium (20%): SNR 15-25 dB (cafe)
      heavy (15%): SNR 5-15 dB (street/crowd)
    """
    if tier is None:
        r = rng.random()
        if r < 0.40:
            tier = 'clean'
        elif r < 0.65:
            tier = 'light'
        elif r < 0.85:
            tier = 'medium'
        else:
            tier = 'heavy'

    if tier == 'clean':
        return signal

    snr_ranges = {
        'light':  (25, 35),
        'medium': (15, 25),
        'heavy':  (5, 15),
    }
    snr_lo, snr_hi = snr_ranges[tier]
    snr_db = rng.uniform(snr_lo, snr_hi)

    # Generate noise (mix of white and pink)
    n = len(signal)
    white = rng.randn(n).astype(np.float32)

    # Simple pink noise approximation via cumulative filtering
    pink = np.cumsum(rng.randn(n)).astype(np.float32)
    pink -= np.mean(pink)
    pink_std = np.std(pink)
    if pink_std > 1e-8:
        pink /= pink_std

    noise = 0.7 * white + 0.3 * pink

    # Scale noise to target SNR
    sig_power = np.mean(signal ** 2) + 1e-10
    noise_power = np.mean(noise ** 2) + 1e-10
    target_noise_power = sig_power / (10 ** (snr_db / 10))
    noise *= np.sqrt(target_noise_power / noise_power)

    return (signal + noise).astype(np.float32)


def speed_perturb(signal, rng, sr=SAMPLE_RATE):
    """
    Random speed perturbation +/-5-10%.
    Changes both pitch and tempo (simulates different speaking rates).
    """
    factor = rng.uniform(0.9, 1.1)
    new_len = int(len(signal) / factor)

    if new_len == len(signal):
        return signal

    # Use resample_poly for high-quality resampling
    up = new_len
    down = len(signal)
    g = gcd(up, down)
    up //= g
    down //= g

    # Limit resampling ratio to avoid memory issues
    if up > 1000 or down > 1000:
        # Fall back to simple interpolation
        x_old = np.linspace(0, 1, len(signal))
        x_new = np.linspace(0, 1, new_len)
        resampled = np.interp(x_new, x_old, signal).astype(np.float32)
    else:
        resampled = resample_poly(signal, up, down).astype(np.float32)

    # Trim or pad back to original length
    target = len(signal)
    if len(resampled) >= target:
        return resampled[:target]
    else:
        return np.pad(resampled, (0, target - len(resampled)), mode='constant').astype(np.float32)


def room_reverb(signal, rng, sr=SAMPLE_RATE):
    """
    Simple room reverb simulation via exponential decay impulse response.
    RT60 randomly sampled from 0.1-0.5 seconds.
    """
    rt60 = rng.uniform(0.1, 0.5)
    ir_len = int(rt60 * sr)
    t = np.arange(ir_len, dtype=np.float32)
    # Exponential decay
    ir = np.exp(-6.908 * t / ir_len).astype(np.float32)  # -60dB at RT60
    ir[0] = 1.0  # direct sound
    ir /= np.sum(ir)  # normalize

    # Convolve (truncate to original length)
    convolved = np.convolve(signal, ir, mode='full')[:len(signal)].astype(np.float32)

    # Mix: 70% dry + 30% wet
    mix = rng.uniform(0.2, 0.4)
    result = (1 - mix) * signal + mix * convolved
    return result.astype(np.float32)


def random_gain(signal, rng):
    """Random gain adjustment +/-6 dB."""
    gain_db = rng.uniform(-6, 6)
    gain = 10 ** (gain_db / 20)
    return (signal * gain).astype(np.float32)


# ── Pipeline ─────────────────────────────────────────────────────────────

def augment_pipeline(signal, rng):
    """
    Apply a random chain of 1-3 augmentations to an audio signal.
    Always normalizes output to [-1, 1].
    """
    augmentations = [
        ('codec', telephone_codec),
        ('noise', lambda s, r=rng: add_noise(s, r)),
        ('speed', lambda s, r=rng: speed_perturb(s, r)),
        ('reverb', lambda s, r=rng: room_reverb(s, r)),
        ('gain', lambda s, r=rng: random_gain(s, r)),
    ]

    # Pick 1-3 random augmentations
    n_augs = rng.randint(1, 4)  # 1, 2, or 3
    chosen = rng.choice(len(augmentations), n_augs, replace=False)

    for idx in sorted(chosen):
        name, fn = augmentations[idx]
        try:
            signal = fn(signal)
        except Exception:
            pass  # skip failed augmentation, keep signal as-is

    # Normalize
    peak = np.max(np.abs(signal))
    if peak > 1e-6:
        signal = signal / peak

    # Ensure correct length
    if len(signal) > TARGET_LEN:
        signal = signal[:TARGET_LEN]
    elif len(signal) < TARGET_LEN:
        signal = np.pad(signal, (0, TARGET_LEN - len(signal)), mode='constant')

    return signal.astype(np.float32)


# ── Augment entire dataset ───────────────────────────────────────────────

def augment_training_set(signals, labels, attack_types=None, aug_fraction=0.3, seed=42):
    """
    Augment a fraction of the training set with telephony effects.
    Applied to BOTH classes (real and fake go through phone codec simulation).
    This teaches the model to work on phone-quality audio.

    Args:
        signals: training signals
        labels: training labels
        aug_fraction: fraction of samples to augment (0.3 = 30%)
        seed: random seed

    Returns:
        augmented signals, labels, attack_types (originals + augmented copies)
    """
    rng = np.random.RandomState(seed)
    n_aug = int(len(signals) * aug_fraction)

    log.info(f"  Augmenting {n_aug} samples with telephony simulation")

    idx = rng.choice(len(signals), n_aug, replace=False)
    aug_signals = [augment_pipeline(signals[i].copy(), rng) for i in idx]
    aug_labels = labels[idx]

    all_signals = np.concatenate([signals, np.array(aug_signals, dtype=np.float32)])
    all_labels = np.concatenate([labels, aug_labels])

    if attack_types is not None:
        aug_attacks = np.array([attack_types[i] + '_aug' for i in idx])
        all_attacks = np.concatenate([attack_types, aug_attacks])
    else:
        all_attacks = None

    # Shuffle
    perm = rng.permutation(len(all_signals))
    all_signals = all_signals[perm]
    all_labels = all_labels[perm]
    if all_attacks is not None:
        all_attacks = all_attacks[perm]

    log.info(f"  After augmentation: {len(all_signals)} total samples")
    return all_signals, all_labels, all_attacks


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')

    # Quick test
    rng = np.random.RandomState(42)
    test_signal = rng.randn(TARGET_LEN).astype(np.float32) * 0.5

    for name, fn in [
        ('codec', telephone_codec),
        ('noise', lambda s: add_noise(s, rng, 'medium')),
        ('speed', lambda s: speed_perturb(s, rng)),
        ('reverb', lambda s: room_reverb(s, rng)),
        ('gain', lambda s: random_gain(s, rng)),
        ('pipeline', lambda s: augment_pipeline(s, rng)),
    ]:
        out = fn(test_signal.copy())
        log.info(f"  {name}: shape={out.shape}, range=[{out.min():.3f}, {out.max():.3f}]")
