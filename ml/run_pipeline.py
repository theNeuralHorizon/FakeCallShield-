"""
run_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Orchestrates the complete ML pipeline:
  1. Generate synthetic dataset
  2. Preprocess audio
  3. Extract features
  4. Train model
  5. Evaluate
  6. Test inference on sample files

Fails loudly at any step — no silent error passing.
"""

import sys
import os
import logging
import argparse
import time
import json

# ── Working directory must be project root ────────────────────────────────
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)
sys.path.insert(0, os.path.join(project_root, "src"))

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
         n_epochs: int = 100, seed: int = 42):

    t0 = time.time()
    banner("FAKE CALL DETECTOR — FULL ML PIPELINE")

    # ── STEP 1: Generate data ──────────────────────────────────────────────
    step(1, "Generating synthetic audio dataset")
    from generate_data import generate_dataset
    generate_dataset(n_real, n_fake,
                     "data/raw/real",
                     "data/raw/fake",
                     seed=seed)

    # ── STEP 2: Preprocess ────────────────────────────────────────────────
    step(2, "Preprocessing audio (normalise, trim/pad to 3s @ 16kHz)")
    from preprocess import run_preprocessing
    signals, labels = run_preprocessing(
        "data/raw/real", "data/raw/fake", "data/processed"
    )
    assert len(signals) == n_real + n_fake, \
        f"Expected {n_real+n_fake} samples, got {len(signals)}"
    log.info(f"[OK] {len(signals)} signals ready")

    # ── STEP 3: Feature extraction ────────────────────────────────────────
    step(3, "Extracting MFCC + spectral features")
    from features import run_feature_extraction
    X, y = run_feature_extraction("data/processed", "data/processed")
    assert X.shape[0] == len(signals), "Feature count mismatch"
    log.info(f"[OK] Features: {X.shape}  (samples x feature_dim)")

    # ── STEP 4: Train ─────────────────────────────────────────────────────
    step(4, f"Training MLP (256>128>64>2) for {n_epochs} epochs")
    from train import run_training
    model, scaler, meta = run_training(
        "data/processed/features.pkl",
        n_epochs=n_epochs,
        seed=seed
    )
    log.info(f"[OK] Best val acc  : {meta['best_val_acc']:.4f}")
    log.info(f"[OK] Final train loss: {meta['final_train_loss']:.4f}")

    # ── STEP 5: Evaluate ──────────────────────────────────────────────────
    step(5, "Evaluating on held-out test set")
    from eval import run_evaluation
    results = run_evaluation("models")

    log.info(f"[OK] Accuracy  = {results['accuracy']:.4f}")
    log.info(f"[OK] F1 Score  = {results['f1']:.4f}")
    log.info(f"[OK] ROC-AUC   = {results['roc_auc']:.4f}")

    # ── STEP 6: Inference on sample files ─────────────────────────────────
    step(6, "Running inference on unseen sample files")
    from infer import predict
    import glob

    real_wavs = sorted(glob.glob("data/raw/real/*.wav"))[-5:]   # last 5
    fake_wavs = sorted(glob.glob("data/raw/fake/*.wav"))[-5:]

    correct = 0
    total   = 0
    for wav in real_wavs + fake_wavs:
        expected = "REAL" if "real" in wav else "FAKE"
        res = predict(wav, "models")
        match = "[OK]" if res["label"] == expected else "[X]"
        log.info(f"  {match} {os.path.basename(wav):20s}  "
                 f"predicted={res['label']:4s}  "
                 f"expected={expected:4s}  "
                 f"P(fake)={res['p_fake']:.3f}")
        if res["label"] == expected:
            correct += 1
        total += 1

    infer_acc = correct / total
    log.info(f"\n  Inference accuracy on 10 samples: {correct}/{total} = {infer_acc:.2f}")

    if infer_acc < 0.5:
        raise RuntimeError(
            f"FAILURE: Inference accuracy {infer_acc:.2f} < 0.5 on spot-check. "
            f"Model is not generalising correctly."
        )

    # ── STEP 7: Export weights to JSON for on-device inference ─────────
    step(7, "Exporting model weights + feature stats to assets/model_weights.json")
    from export_weights import export_to_json
    export_to_json(
        model_path="models/mlp_model.pkl",
        scaler_path="models/scaler.pkl",
        meta_path="models/meta.json",
        output_path=os.path.join(project_root, "assets", "model_weights.json"),
    )
    log.info("[OK] model_weights.json exported with calibration thresholds and feature stats")

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    banner(f"PIPELINE COMPLETE in {elapsed:.1f}s")

    summary = {
        "pipeline_status": "SUCCESS",
        "elapsed_seconds": round(elapsed, 1),
        "n_samples":       n_real + n_fake,
        "feature_dim":     int(X.shape[1]),
        "test_accuracy":   round(results["accuracy"], 4),
        "test_f1":         round(results["f1"],       4),
        "test_roc_auc":    round(results["roc_auc"],  4),
        "test_precision":  round(results["precision"],4),
        "test_recall":     round(results["recall"],   4),
        "inference_spot_check_acc": round(infer_acc, 2),
    }

    with open("logs/pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info(json.dumps(summary, indent=2))
    log.info("All artefacts saved to models/ and logs/")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full ML pipeline")
    parser.add_argument("--n_real",   type=int, default=5000)
    parser.add_argument("--n_fake",   type=int, default=5000)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    main(args.n_real, args.n_fake, args.n_epochs, args.seed)
