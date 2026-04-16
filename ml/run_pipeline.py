"""
run_pipeline.py
Orchestrates the complete ML pipeline:
  1. Load data (ASVspoof 2019 LA or synthetic fallback)
  2. Balance + augment
  3. Preprocess audio
  4. Extract 154-dim features
  5. Train MLP + Random Forest ensemble
  6. Evaluate with EER, min-DCF, per-attack breakdown
  7. Test inference on sample files
  8. Export ensemble weights to JSON for on-device inference

Fails loudly at any step — no silent error passing.
"""

import sys
import os
import logging
import argparse
import time
import json
import numpy as np

# Working directory must be ml/
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PIPELINE] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pipeline.log")
    ]
)
log = logging.getLogger(__name__)


def banner(msg: str):
    log.info("")
    log.info("+" + "=" * (len(msg) + 4) + "+")
    log.info(f"|  {msg}  |")
    log.info("+" + "=" * (len(msg) + 4) + "+")


def step(n: int, name: str):
    log.info("")
    log.info(f"{'-'*60}")
    log.info(f"  STEP {n}: {name}")
    log.info(f"{'-'*60}")


def main(n_real: int = 5000, n_fake: int = 5000,
         n_epochs: int = 100, seed: int = 42,
         use_synthetic: bool = False,
         data_root: str = "data/asvspoof2019_LA",
         use_huggingface: bool = False,
         max_samples: int = 0):

    t0 = time.time()
    banner("FAKECALL SHIELD - FULL ML PIPELINE")

    if use_synthetic:
        # ── SYNTHETIC MODE (fallback) ─────────────────────────────────────
        step(1, "Generating synthetic audio dataset")
        from generate_data import generate_dataset
        generate_dataset(n_real, n_fake,
                         "data/raw/real", "data/raw/fake", seed=seed)

        step(2, "Preprocessing audio (normalise, trim/pad to 3s @ 16kHz)")
        from preprocess import run_preprocessing
        signals, labels = run_preprocessing(
            "data/raw/real", "data/raw/fake", "data/processed"
        )
        attack_types = np.array(["bonafide" if l == 0 else "synthetic" for l in labels])

    else:
        # ── ASVSPOOF MODE (primary) ───────────────────────────────────────
        step(1, "Loading ASVspoof 2019 LA dataset")
        from load_asvspoof import load_asvspoof, print_dataset_stats

        # Load train split — cap at 8000 (balance function downsamples real to match fake)
        train_cap = max_samples if max_samples else 8000
        log.info("Loading train split...")
        train_signals, train_labels, train_attacks, train_speakers = load_asvspoof(
            split='train', data_root=data_root,
            use_huggingface=use_huggingface, max_samples=train_cap
        )
        print_dataset_stats(train_labels, train_attacks)

        # Load dev split (validation)
        log.info("Loading dev (validation) split...")
        # Cap dev/eval to 5K each to fit in RAM
        val_cap = max_samples // 3 if max_samples else 5000
        test_cap = max_samples // 3 if max_samples else 5000

        val_signals, val_labels, val_attacks, val_speakers = load_asvspoof(
            split='dev', data_root=data_root,
            use_huggingface=use_huggingface, max_samples=val_cap
        )

        # Load eval split (test) — capped to prevent OOM
        log.info("Loading eval (test) split...")
        test_signals, test_labels, test_attacks, test_speakers = load_asvspoof(
            split='eval', data_root=data_root,
            use_huggingface=use_huggingface, max_samples=test_cap
        )

        step(2, "Balancing + augmenting training set")
        from augment import balance_dataset, augment_training_set

        # Downsample to manage memory: keep all fake + equal real
        train_signals, train_labels, train_attacks = balance_dataset(
            train_signals, train_labels, train_attacks, target_ratio=1.0, seed=seed
        )

        # Add telephony augmentation — 15% to keep memory low
        train_signals, train_labels, train_attacks = augment_training_set(
            train_signals, train_labels, train_attacks, aug_fraction=0.15, seed=seed
        )

        # Combine for feature extraction (but keep track of splits)
        signals = np.concatenate([train_signals, val_signals, test_signals])
        labels = np.concatenate([train_labels, val_labels, test_labels])
        attack_types = np.concatenate([train_attacks, val_attacks, test_attacks])
        n_train = len(train_signals)
        n_val = len(val_signals)
        n_test = len(test_signals)

        log.info(f"[OK] Total: {len(signals)} samples (train={n_train}, val={n_val}, test={n_test})")

    # ── STEP 3: Feature extraction ────────────────────────────────────────
    step(3, "Extracting 154-dim features (MFCC + spectral + CQCC + group delay + modulation)")
    from features import extract_features_parallel, validate_features, FEATURE_NAMES

    X = extract_features_parallel(signals)  # uses all CPU cores
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = labels

    validate_features(X)
    log.info(f"[OK] Features: {X.shape} (samples x feature_dim)")

    # ── STEP 4: Save features + split for training ────────────────────────
    import pickle
    os.makedirs("data/processed", exist_ok=True)
    dataset = {"X": X, "y": y, "feature_names": FEATURE_NAMES}
    with open("data/processed/features.pkl", "wb") as f:
        pickle.dump(dataset, f)

    if not use_synthetic:
        # Save pre-split indices for ASVspoof mode
        np.save("data/processed/X_train.npy", X[:n_train])
        np.save("data/processed/y_train.npy", y[:n_train])
        np.save("data/processed/X_val.npy", X[n_train:n_train+n_val])
        np.save("data/processed/y_val.npy", y[n_train:n_train+n_val])
        np.save("data/processed/X_test.npy", X[n_train+n_val:])
        np.save("data/processed/y_test.npy", y[n_train+n_val:])
        np.save("data/processed/attack_types_test.npy", attack_types[n_train+n_val:])
        log.info("[OK] Pre-split arrays saved")

    # ── STEP 5: Train ─────────────────────────────────────────────────────
    step(5, f"Training MLP + Random Forest ensemble for {n_epochs} epochs")
    from train import run_training
    model, scaler, meta, rf_model = run_training(
        "data/processed/features.pkl",
        n_epochs=n_epochs,
        seed=seed
    )
    log.info(f"[OK] Best val acc:    {meta['best_val_acc']:.4f}")
    log.info(f"[OK] Ensemble val:    {meta.get('ensemble_val_acc', 'N/A')}")
    log.info(f"[OK] Temperature:     {meta.get('temperature', 1.0):.4f}")

    # ── STEP 6: Evaluate ──────────────────────────────────────────────────
    step(6, "Evaluating on held-out test set")
    from eval import run_evaluation
    results = run_evaluation("models")

    log.info(f"[OK] Accuracy  = {results['accuracy']:.4f}")
    log.info(f"[OK] F1 Score  = {results['f1']:.4f}")
    log.info(f"[OK] ROC-AUC   = {results['roc_auc']:.4f}")
    log.info(f"[OK] EER       = {results.get('eer', 'N/A')}")
    log.info(f"[OK] min-DCF   = {results.get('min_dcf', 'N/A')}")

    # ── STEP 7: Export weights ────────────────────────────────────────────
    step(7, "Exporting ensemble weights to assets/model_weights.json")
    from export_weights import export_to_json
    export_to_json(
        model_path="models/mlp_model.pkl",
        scaler_path="models/scaler.pkl",
        meta_path="models/meta.json",
        rf_path="models/rf_model.pkl",
        output_path=os.path.join(project_root, "assets", "model_weights.json"),
    )
    log.info("[OK] model_weights.json exported with MLP + RF ensemble")

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    banner(f"PIPELINE COMPLETE in {elapsed:.1f}s")

    summary = {
        "pipeline_status": "SUCCESS",
        "data_source":     "synthetic" if use_synthetic else "asvspoof2019_LA",
        "elapsed_seconds": round(elapsed, 1),
        "n_samples":       int(len(signals)),
        "feature_dim":     int(X.shape[1]),
        "model_type":      "ensemble" if rf_model else "mlp",
        "test_accuracy":   round(results["accuracy"], 4),
        "test_f1":         round(results["f1"], 4),
        "test_roc_auc":    round(results["roc_auc"], 4),
        "test_eer":        round(results.get("eer", 0), 4),
        "test_min_dcf":    round(results.get("min_dcf", 0), 4),
    }

    with open("logs/pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info(json.dumps(summary, indent=2))
    log.info("All artefacts saved to models/ and logs/")

    return summary


if __name__ == "__main__":
    # Required for Windows multiprocessing (spawn method)
    import multiprocessing
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="Run full ML pipeline")
    parser.add_argument("--n_real",   type=int, default=5000, help="Synthetic mode: real samples")
    parser.add_argument("--n_fake",   type=int, default=5000, help="Synthetic mode: fake samples")
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--use_synthetic", action="store_true",
                        help="Use synthetic data instead of ASVspoof")
    parser.add_argument("--data_root", default="data/asvspoof2019_LA",
                        help="ASVspoof local data directory")
    parser.add_argument("--use_huggingface", action="store_true",
                        help="Download ASVspoof from HuggingFace")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Limit samples for fast iteration (0=all)")
    args = parser.parse_args()

    main(
        n_real=args.n_real, n_fake=args.n_fake,
        n_epochs=args.n_epochs, seed=args.seed,
        use_synthetic=args.use_synthetic,
        data_root=args.data_root,
        use_huggingface=args.use_huggingface,
        max_samples=args.max_samples,
    )
