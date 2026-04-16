"""
eval.py
─────────────────────────────────────────────────────────────────────────────
Full evaluation of trained fake-call detector.
Outputs:
  - Classification report (accuracy, precision, recall, F1)
  - Confusion matrix (text + saved PNG)
  - ROC-AUC curve (saved PNG)
  - Learning curve plot (saved PNG)
  - Prediction distribution histogram
All plots → logs/
"""

import os
import pickle
import logging
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")      # headless
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/eval.log")
    ]
)
log = logging.getLogger(__name__)

CLASS_NAMES = ["real", "fake"]


# ── ASVspoof-standard metrics ────────────────────────────────────────────

def compute_eer(y_true, scores):
    """
    Compute Equal Error Rate (EER) — the point where FPR == FNR.
    Standard metric for speaker/spoof verification systems.
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1 - tpr

    # Find intersection of FPR and FNR curves
    try:
        eer = brentq(lambda x: interp1d(fpr, fpr)(x) - interp1d(fpr, fnr)(x), 0.0, 1.0)
    except ValueError:
        # Fallback: find closest point
        idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[idx] + fnr[idx]) / 2

    eer_threshold = float(thresholds[np.argmin(np.abs(fpr - fnr))])
    return float(eer), eer_threshold


def compute_min_dcf(y_true, scores, c_miss=10, c_fa=1, p_target=0.05):
    """
    Compute minimum Detection Cost Function (min-DCF).
    ASVspoof standard: Cmiss=10, Cfa=1, Ptarget=0.05
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1 - tpr

    dcf = c_miss * p_target * fnr + c_fa * (1 - p_target) * fpr
    # Normalize by the best constant system
    dcf_default = min(c_miss * p_target, c_fa * (1 - p_target))
    min_dcf = float(np.min(dcf) / dcf_default)

    return min_dcf


def per_attack_breakdown(y_true, preds, scores, attack_types):
    """
    Compute metrics per attack type for ASVspoof evaluation.
    Returns dict of {attack_type: {accuracy, eer, count}}.
    """
    results = {}
    unique_attacks = sorted(set(attack_types))

    for attack in unique_attacks:
        mask = attack_types == attack
        if mask.sum() < 2:
            continue

        y_a = y_true[mask]
        p_a = preds[mask]
        s_a = scores[mask]

        acc = accuracy_score(y_a, p_a)
        count = int(mask.sum())

        # EER only makes sense if both classes present
        if len(np.unique(y_a)) >= 2:
            eer, _ = compute_eer(y_a, s_a)
        else:
            eer = 0.0

        results[attack] = {
            'accuracy': round(acc, 4),
            'eer': round(eer, 4),
            'count': count,
        }

    return results


# ── Loaders ───────────────────────────────────────────────────────────────

def load_model(model_dir: str = "models"):
    model_path  = os.path.join(model_dir, "mlp_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    meta_path   = os.path.join(model_dir, "meta.json")

    for p in [model_path, scaler_path, meta_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p}. Run train.py first.")

    with open(model_path,  "rb") as f: model  = pickle.load(f)
    with open(scaler_path, "rb") as f: scaler = pickle.load(f)
    with open(meta_path,   "r")  as f: meta   = json.load(f)

    log.info(f"Model loaded. Trained at: {meta['timestamp']}")
    return model, scaler, meta


def load_test_split():
    X_path = "data/processed/X_test.npy"
    y_path = "data/processed/y_test.npy"
    if not os.path.exists(X_path):
        raise FileNotFoundError(
            f"Missing {X_path}. "
            f"Run train.py — it saves the test split automatically."
        )
    return np.load(X_path), np.load(y_path)


# ── Metrics ───────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, optimal_threshold=None):
    proba = model.predict_proba(X_test)

    # Use 0.5 for standard evaluation, report calibrated threshold separately
    preds = (proba[:, 1] >= 0.5).astype(int)
    if optimal_threshold is not None:
        log.info(f"  (Calibrated threshold from training: {optimal_threshold:.4f})")

    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="binary",
                           pos_label=1, zero_division=0)
    rec  = recall_score(y_test, preds, average="binary",
                        pos_label=1, zero_division=0)
    f1   = f1_score(y_test, preds, average="binary",
                    pos_label=1, zero_division=0)
    auc  = roc_auc_score(y_test, proba[:, 1])
    cm   = confusion_matrix(y_test, preds)

    # ── Fail-loud checks ───────────────────────────────────────────────────
    if len(np.unique(preds)) < 2:
        raise RuntimeError(
            f"FAILURE: Constant predictions on test set ({np.unique(preds)}). "
            f"Model is degenerate."
        )
    if acc < 0.55:
        raise RuntimeError(
            f"FAILURE: Test accuracy {acc:.4f} < 0.55 — model is near random. "
            f"Re-train with better features or more data."
        )

    report = classification_report(y_test, preds,
                                   target_names=CLASS_NAMES)

    # ASVspoof-standard metrics
    eer, eer_threshold = compute_eer(y_test, proba[:, 1])
    min_dcf = compute_min_dcf(y_test, proba[:, 1])

    return {
        "accuracy":  acc,
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "roc_auc":   auc,
        "eer":       eer,
        "eer_threshold": eer_threshold,
        "min_dcf":   min_dcf,
        "confusion_matrix": cm.tolist(),
        "proba":     proba,
        "preds":     preds,
        "report":    report
    }


# ── Plots ─────────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm, out_path: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        ax=ax, linewidths=0.5
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Confusion matrix -> {out_path}")


def plot_roc_curve(y_test, proba, auc: float, out_path: str):
    fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#2E86AB", lw=2,
            label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Fake Call Detector", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"ROC curve -> {out_path}")


def plot_learning_curves(meta: dict, out_path: str):
    train_losses = meta.get("train_losses", [])
    val_losses   = meta.get("val_losses",   [])
    train_accs   = meta.get("train_accs",   [])
    val_accs     = meta.get("val_accs",     [])

    if not train_losses:
        log.warning("No loss history in meta — skipping learning curve plot.")
        return

    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # Loss
    ax1.plot(epochs, train_losses, label="Train Loss", color="#2E86AB", lw=2)
    ax1.plot(epochs, val_losses,   label="Val Loss",   color="#E84855", lw=2,
             linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Training & Validation Loss", fontweight="bold")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy
    ax2.plot(epochs, train_accs, label="Train Acc", color="#2E86AB", lw=2)
    ax2.plot(epochs, val_accs,   label="Val Acc",   color="#E84855", lw=2,
             linestyle="--")
    ax2.axhline(0.5, color="gray", lw=1, linestyle=":", label="Random baseline")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy", fontweight="bold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Learning curves -> {out_path}")


def plot_prediction_distribution(proba, y_test, out_path: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    real_scores = proba[y_test == 0, 1]
    fake_scores = proba[y_test == 1, 1]
    ax.hist(real_scores, bins=30, alpha=0.6, color="#2E86AB", label="Real calls")
    ax.hist(fake_scores, bins=30, alpha=0.6, color="#E84855", label="Fake calls")
    ax.axvline(0.5, color="black", lw=1.5, linestyle="--", label="Decision boundary")
    ax.set_xlabel("P(fake)")
    ax.set_ylabel("Count")
    ax.set_title("Predicted Probability Distribution", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Prediction distribution -> {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────

def run_evaluation(model_dir: str = "models"):
    model, scaler, meta = load_model(model_dir)
    X_test, y_test = load_test_split()

    # Get calibrated threshold from training
    optimal_threshold = meta.get("calibration", {}).get("optimal_threshold", None)

    log.info(f"Evaluating on {len(X_test)} test samples...")
    results = evaluate(model, X_test, y_test, optimal_threshold=optimal_threshold)

    # ── Print report ───────────────────────────────────────────────────────
    log.info("\n" + "=" * 50)
    log.info("  EVALUATION RESULTS")
    log.info("=" * 50)
    log.info(f"  Accuracy  : {results['accuracy']:.4f}")
    log.info(f"  Precision : {results['precision']:.4f}")
    log.info(f"  Recall    : {results['recall']:.4f}")
    log.info(f"  F1 Score  : {results['f1']:.4f}")
    log.info(f"  ROC-AUC   : {results['roc_auc']:.4f}")
    log.info(f"  EER       : {results['eer']:.4f} (threshold: {results['eer_threshold']:.4f})")
    log.info(f"  min-DCF   : {results['min_dcf']:.4f}")
    log.info("\nClassification Report:\n" + results["report"])
    log.info("Confusion Matrix:")
    cm = np.array(results["confusion_matrix"])
    log.info(f"  TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
    log.info(f"  FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")
    log.info("=" * 50)

    # ── Generate plots ─────────────────────────────────────────────────────
    os.makedirs("logs", exist_ok=True)
    plot_confusion_matrix(cm, "logs/confusion_matrix.png")
    plot_roc_curve(y_test, results["proba"], results["roc_auc"],
                   "logs/roc_curve.png")
    plot_learning_curves(meta, "logs/learning_curves.png")
    plot_prediction_distribution(results["proba"], y_test,
                                 "logs/prediction_distribution.png")

    # ── Save JSON summary ──────────────────────────────────────────────────
    summary = {
        "accuracy":  round(results["accuracy"],  4),
        "precision": round(results["precision"], 4),
        "recall":    round(results["recall"],    4),
        "f1":        round(results["f1"],        4),
        "roc_auc":   round(results["roc_auc"],   4),
        "eer":       round(results["eer"],       4),
        "min_dcf":   round(results["min_dcf"],   4),
        "confusion_matrix": results["confusion_matrix"],
    }
    with open("logs/eval_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Full results -> logs/eval_results.json")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate fake-call detector")
    parser.add_argument("--model_dir", default="models")
    args = parser.parse_args()

    run_evaluation(args.model_dir)
    log.info("Evaluation complete.")
