"""
preprocess.py
─────────────────────────────────────────────────────────────────────────────
Loads .wav files from data/raw/{real,fake}, validates them, resamples to
16 kHz, and trims/pads to a fixed duration.  Saves processed audio as
numpy arrays in data/processed/.
"""

import os
import wave
import struct
import logging
import argparse
import numpy as np
from scipy.signal import resample_poly
from math import gcd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

TARGET_SR   = 16000
DURATION    = 3           # seconds
TARGET_LEN  = TARGET_SR * DURATION   # 48 000 samples


# ── I/O helpers ───────────────────────────────────────────────────────────

def read_wav(path: str):
    """
    Read WAV file → (signal: float64, sample_rate: int).
    Returns (None, None) on failure.
    """
    try:
        with wave.open(path, "r") as wf:
            sr      = wf.getframerate()
            n_ch    = wf.getnchannels()
            sw      = wf.getsampwidth()
            n_fr    = wf.getnframes()
            raw     = wf.readframes(n_fr)

        dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
        if sw not in dtype_map:
            log.warning(f"Unsupported sample width {sw} in {path}")
            return None, None

        data = np.frombuffer(raw, dtype=dtype_map[sw]).astype(np.float64)

        # Mix down to mono
        if n_ch > 1:
            data = data.reshape(-1, n_ch).mean(axis=1)

        # Normalise to [-1, 1]
        max_val = {1: 127, 2: 32767, 4: 2147483647}[sw]
        data /= max_val

        return data, sr

    except Exception as e:
        log.warning(f"Corrupt / unreadable file {path}: {e}")
        return None, None


def resample(signal: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return signal
    g  = gcd(orig_sr, target_sr)
    up = target_sr // g
    dn = orig_sr  // g
    return resample_poly(signal, up, dn)


def trim_or_pad(signal: np.ndarray, target_len: int) -> np.ndarray:
    if len(signal) >= target_len:
        return signal[:target_len]
    pad = target_len - len(signal)
    return np.pad(signal, (0, pad), mode="constant")


def validate_signal(signal: np.ndarray, path: str) -> bool:
    """Fail loudly if signal is silent or constant."""
    if signal is None:
        return False
    if len(signal) == 0:
        log.error(f"EMPTY signal: {path}")
        return False
    if np.std(signal) < 1e-6:
        log.error(f"CONSTANT signal (std≈0): {path}")
        return False
    return True


# ── Batch processor ───────────────────────────────────────────────────────

def process_directory(src_dir: str, label: int,
                      target_sr: int = TARGET_SR,
                      target_len: int = TARGET_LEN):
    """
    Process all .wav files in src_dir.
    Returns list of (signal_array, label) tuples.
    """
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Directory not found: {src_dir}")

    wav_files = [f for f in sorted(os.listdir(src_dir))
                 if f.lower().endswith(".wav")]

    if len(wav_files) == 0:
        raise RuntimeError(f"No .wav files found in {src_dir}")

    log.info(f"Processing {len(wav_files)} files from {src_dir} (label={label})")

    samples = []
    skipped = 0
    for fname in wav_files:
        path   = os.path.join(src_dir, fname)
        sig, sr = read_wav(path)

        if not validate_signal(sig, path):
            skipped += 1
            continue

        sig = resample(sig, sr, target_sr)
        sig = trim_or_pad(sig, target_len)
        samples.append((sig.astype(np.float32), label))

    log.info(f"  [OK] {len(samples)} valid  |  {skipped} skipped")

    if len(samples) == 0:
        raise RuntimeError(f"All files in {src_dir} were invalid!")

    return samples


def run_preprocessing(raw_real: str, raw_fake: str,
                      out_dir: str,
                      target_sr: int = TARGET_SR,
                      target_len: int = TARGET_LEN):

    real_samples = process_directory(raw_real, label=0,
                                     target_sr=target_sr,
                                     target_len=target_len)
    fake_samples = process_directory(raw_fake, label=1,
                                     target_sr=target_sr,
                                     target_len=target_len)

    all_samples = real_samples + fake_samples
    log.info(f"Total samples: {len(all_samples)}  "
             f"(real={len(real_samples)}, fake={len(fake_samples)})")

    # ── Class balance check ────────────────────────────────────────────────
    ratio = len(real_samples) / (len(fake_samples) + 1e-9)
    if ratio < 0.5 or ratio > 2.0:
        log.warning(f"⚠  Class imbalance ratio={ratio:.2f}. "
                    f"Consider resampling.")

    # ── Save ───────────────────────────────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)
    signals = np.stack([s for s, _ in all_samples])
    labels  = np.array([l for _, l in all_samples], dtype=np.int32)

    np.save(os.path.join(out_dir, "signals.npy"), signals)
    np.save(os.path.join(out_dir, "labels.npy"),  labels)

    log.info(f"Saved signals.npy  shape={signals.shape}")
    log.info(f"Saved labels.npy   shape={labels.shape}, "
             f"class counts={np.bincount(labels).tolist()}")

    return signals, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess raw audio")
    parser.add_argument("--raw_real",   default="data/raw/real")
    parser.add_argument("--raw_fake",   default="data/raw/fake")
    parser.add_argument("--out_dir",    default="data/processed")
    args = parser.parse_args()

    run_preprocessing(args.raw_real, args.raw_fake, args.out_dir)
    log.info("Preprocessing complete.")
