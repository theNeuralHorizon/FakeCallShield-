"""
load_asvspoof.py
Load ASVspoof 2019 LA dataset — either from local files or HuggingFace.
Preserves speaker-disjoint train/dev/eval splits.
"""

import os
import logging
import numpy as np
from pathlib import Path

log = logging.getLogger("PIPELINE")

SAMPLE_RATE = 16000
DURATION_SEC = 3
TARGET_LEN = SAMPLE_RATE * DURATION_SEC  # 48000


def _try_import_soundfile():
    try:
        import soundfile as sf
        return sf
    except ImportError:
        raise ImportError("soundfile is required for FLAC loading. Run: pip install soundfile")


def _try_import_datasets():
    try:
        import datasets
        return datasets
    except ImportError:
        raise ImportError("datasets is required for HuggingFace download. Run: pip install datasets")


# ── Load from local files ────────────────────────────────────────────────

def parse_protocol_file(protocol_path: str) -> list:
    """
    Parse ASVspoof protocol file.
    Format: SPEAKER_ID UTTERANCE_ID SYSTEM_ID - KEY
    Returns list of dicts with speaker_id, utt_id, attack_type, label.
    """
    entries = []
    with open(protocol_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker_id = parts[0]
            utt_id = parts[1]
            attack_type = parts[2]  # '-' for bonafide, A01-A19 for spoof
            label = parts[4]       # 'bonafide' or 'spoof'
            entries.append({
                'speaker_id': speaker_id,
                'utt_id': utt_id,
                'attack_type': attack_type if attack_type != '-' else 'bonafide',
                'label': 0 if label == 'bonafide' else 1,
                'label_str': label,
            })
    return entries


def load_asvspoof_local(data_root: str, split: str = 'train') -> tuple:
    """
    Load ASVspoof 2019 LA from local directory.

    Expected structure:
      data_root/
        ASVspoof2019_LA_train/flac/  (or LA_train/flac/)
        ASVspoof2019_LA_dev/flac/
        ASVspoof2019_LA_eval/flac/
        ASVspoof2019_LA_cm_protocols/
          ASVspoof2019.LA.cm.train.trn.txt
          ASVspoof2019.LA.cm.dev.trl.txt
          ASVspoof2019.LA.cm.eval.trl.txt

    Returns (signals, labels, attack_types, speaker_ids)
    """
    sf = _try_import_soundfile()
    data_root = Path(data_root)

    # Map split name to directory and protocol file
    split_map = {
        'train': ('ASVspoof2019_LA_train', 'ASVspoof2019.LA.cm.train.trn.txt'),
        'dev':   ('ASVspoof2019_LA_dev',   'ASVspoof2019.LA.cm.dev.trl.txt'),
        'eval':  ('ASVspoof2019_LA_eval',  'ASVspoof2019.LA.cm.eval.trl.txt'),
    }

    if split not in split_map:
        raise ValueError(f"Invalid split: {split}. Must be train/dev/eval.")

    audio_dir_name, protocol_file = split_map[split]

    # Find audio directory (handle various folder structures)
    audio_dir = None
    for candidate in [
        data_root / audio_dir_name / 'flac',
        data_root / f'LA_{split}' / 'flac',
        data_root / 'flac',
    ]:
        if candidate.exists():
            audio_dir = candidate
            break

    if audio_dir is None:
        raise FileNotFoundError(
            f"Cannot find audio directory for split '{split}' in {data_root}. "
            f"Expected: {data_root / audio_dir_name / 'flac'}"
        )

    # Find protocol file
    protocol_path = None
    for candidate in [
        data_root / 'ASVspoof2019_LA_cm_protocols' / protocol_file,
        data_root / 'protocols' / protocol_file,
        data_root / protocol_file,
    ]:
        if candidate.exists():
            protocol_path = candidate
            break

    if protocol_path is None:
        raise FileNotFoundError(
            f"Cannot find protocol file: {protocol_file} in {data_root}"
        )

    entries = parse_protocol_file(str(protocol_path))
    log.info(f"Loaded protocol: {len(entries)} entries for split '{split}'")

    signals = []
    labels = []
    attack_types = []
    speaker_ids = []
    skipped = 0

    for i, entry in enumerate(entries):
        flac_path = audio_dir / f"{entry['utt_id']}.flac"
        if not flac_path.exists():
            skipped += 1
            continue

        try:
            audio, sr = sf.read(str(flac_path), dtype='float32')

            # Resample if needed (ASVspoof should already be 16kHz)
            if sr != SAMPLE_RATE:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(SAMPLE_RATE, sr)
                audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)

            # Trim or pad to target length
            if len(audio) >= TARGET_LEN:
                audio = audio[:TARGET_LEN]
            else:
                audio = np.pad(audio, (0, TARGET_LEN - len(audio)), mode='constant')

            # Normalize
            peak = np.max(np.abs(audio))
            if peak > 1e-6:
                audio = audio / peak

            signals.append(audio)
            labels.append(entry['label'])
            attack_types.append(entry['attack_type'])
            speaker_ids.append(entry['speaker_id'])

        except Exception as e:
            skipped += 1
            if skipped <= 5:
                log.warning(f"  Skipped {flac_path.name}: {e}")

        if (i + 1) % 5000 == 0:
            log.info(f"  {i+1}/{len(entries)} loaded ({skipped} skipped)")

    signals = np.array(signals, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)

    n_real = np.sum(labels == 0)
    n_fake = np.sum(labels == 1)
    unique_attacks = sorted(set(attack_types))

    log.info(f"Loaded {len(signals)} samples: {n_real} bonafide + {n_fake} spoof ({skipped} skipped)")
    log.info(f"Attack types: {unique_attacks}")

    return signals, labels, np.array(attack_types), np.array(speaker_ids)


# ── Load from HuggingFace ────────────────────────────────────────────────

def load_asvspoof_huggingface(split: str = 'train', max_samples: int = 0) -> tuple:
    """
    Load ASVspoof 2019 LA from HuggingFace datasets.
    Handles automatic downloading and caching.

    Returns (signals, labels, attack_types, speaker_ids)
    """
    hf_datasets = _try_import_datasets()

    hf_split_map = {
        'train': 'train',
        'dev': 'validation',
        'eval': 'test',
    }
    hf_split = hf_split_map.get(split, split)

    log.info(f"Loading ASVspoof 2019 LA '{hf_split}' from HuggingFace...")
    log.info("(First run will download ~7GB. Subsequent runs use cache.)")

    ds = hf_datasets.load_dataset("LanceaKing/asvspoof2019", "LA", split=hf_split)

    if max_samples > 0 and max_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(max_samples))
        log.info(f"  Limited to {max_samples} samples for fast iteration")

    signals = []
    labels = []
    attack_types = []
    speaker_ids = []
    skipped = 0

    for i, sample in enumerate(ds):
        try:
            audio = np.array(sample['audio']['array'], dtype=np.float32)
            sr = sample['audio']['sampling_rate']

            # Resample if needed
            if sr != SAMPLE_RATE:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(SAMPLE_RATE, sr)
                audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)

            # Trim or pad
            if len(audio) >= TARGET_LEN:
                audio = audio[:TARGET_LEN]
            else:
                audio = np.pad(audio, (0, TARGET_LEN - len(audio)), mode='constant')

            # Normalize
            peak = np.max(np.abs(audio))
            if peak > 1e-6:
                audio = audio / peak

            # Extract metadata
            label = 0 if sample.get('is_bonafide', sample.get('key', '')) in [True, 'bonafide'] else 1
            attack = sample.get('attack_type', sample.get('system_id', 'unknown'))
            speaker = sample.get('speaker_id', 'unknown')

            signals.append(audio)
            labels.append(label)
            attack_types.append(str(attack))
            speaker_ids.append(str(speaker))

        except Exception as e:
            skipped += 1
            if skipped <= 5:
                log.warning(f"  Skipped sample {i}: {e}")

        if (i + 1) % 5000 == 0:
            log.info(f"  {i+1}/{len(ds)} loaded ({skipped} skipped)")

    signals = np.array(signals, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)

    n_real = np.sum(labels == 0)
    n_fake = np.sum(labels == 1)
    log.info(f"Loaded {len(signals)} samples: {n_real} bonafide + {n_fake} spoof ({skipped} skipped)")

    return signals, labels, np.array(attack_types), np.array(speaker_ids)


# ── Unified loader ───────────────────────────────────────────────────────

def load_asvspoof(split: str = 'train', data_root: str = None,
                  use_huggingface: bool = False, max_samples: int = 0) -> tuple:
    """
    Unified ASVspoof loader. Tries local first, falls back to HuggingFace.

    Returns (signals, labels, attack_types, speaker_ids)
    """
    if use_huggingface:
        return load_asvspoof_huggingface(split, max_samples)

    if data_root and os.path.exists(data_root):
        log.info(f"Loading ASVspoof from local: {data_root}")
        result = load_asvspoof_local(data_root, split)
        if max_samples > 0:
            idx = np.random.RandomState(42).permutation(len(result[0]))[:max_samples]
            return tuple(arr[idx] for arr in result)
        return result

    log.info("Local data not found. Trying HuggingFace download...")
    return load_asvspoof_huggingface(split, max_samples)


def print_dataset_stats(labels, attack_types):
    """Print detailed dataset statistics."""
    n_real = np.sum(labels == 0)
    n_fake = np.sum(labels == 1)
    ratio = n_fake / max(n_real, 1)

    log.info(f"\n  Dataset Stats:")
    log.info(f"    Total:     {len(labels)}")
    log.info(f"    Bonafide:  {n_real} ({100*n_real/len(labels):.1f}%)")
    log.info(f"    Spoofed:   {n_fake} ({100*n_fake/len(labels):.1f}%)")
    log.info(f"    Ratio:     1:{ratio:.1f}")

    if attack_types is not None:
        from collections import Counter
        counts = Counter(attack_types)
        log.info(f"    Attack types ({len(counts)}):")
        for attack, count in sorted(counts.items()):
            log.info(f"      {attack}: {count}")


# ── CLI entry point ──────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')

    parser = argparse.ArgumentParser(description='Load ASVspoof 2019 LA dataset')
    parser.add_argument('--split', default='train', choices=['train', 'dev', 'eval'])
    parser.add_argument('--data_root', default='data/asvspoof2019_LA')
    parser.add_argument('--use_huggingface', action='store_true')
    parser.add_argument('--max_samples', type=int, default=0)
    args = parser.parse_args()

    signals, labels, attack_types, speaker_ids = load_asvspoof(
        split=args.split,
        data_root=args.data_root,
        use_huggingface=args.use_huggingface,
        max_samples=args.max_samples,
    )

    print_dataset_stats(labels, attack_types)
    log.info(f"Signal shape: {signals.shape}")
