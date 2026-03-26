"""
train.py
─────────────────────────────────────────────────────────────────────────────
Trains a Multi-Layer Perceptron (neural network) classifier on MFCC features.
Uses sklearn.neural_network.MLPClassifier (same architecture as a small
PyTorch MLP).  Implements:
  - 70/15/15 train/val/test split
  - StandardScaler normalisation
  - Per-epoch loss + accuracy logging
  - Automatic failure detection (constant predictions, non-decreasing loss)
  - Model + scaler serialised to models/
  - Full training log to logs/training.log
"""

import os
import pickle
import logging
import argparse
import json
import numpy as np
from datetime import datetime
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss, roc_curve, precision_score, recall_score

# ── Logging setup ─────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
log_path = "logs/training.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_path)
    ]
)
log = logging.getLogger(__name__)

SEED = 42


# ── Data loading ──────────────────────────────────────────────────────────

def load_features(feature_path: str):
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"Missing {feature_path}. Run features.py first.")
    with open(feature_path, "rb") as f:
        d = pickle.load(f)
    X, y = d["X"], d["y"]
    log.info(f"Loaded features: X={X.shape}, y={y.shape}, "
             f"class_counts={np.bincount(y).tolist()}")
    return X, y


# ── Split ─────────────────────────────────────────────────────────────────

def split_data(X, y, val_ratio=0.15, test_ratio=0.15, seed=SEED):
    """Stratified 70/15/15 split."""
    # First split off test
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        random_state=seed,
        stratify=y
    )
    # Then split val from train
    val_size = val_ratio / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv,
        test_size=val_size,
        random_state=seed,
        stratify=y_tv
    )
    log.info(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Normalisation ─────────────────────────────────────────────────────────

def normalise(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)
    return X_train, X_val, X_test, scaler


# ── Per-epoch training loop ───────────────────────────────────────────────

def train_epoch_by_epoch(model: MLPClassifier,
                         X_train, y_train,
                         X_val, y_val,
                         n_epochs: int = 50):
    """
    MLPClassifier doesn't expose per-epoch hooks, so we use warm_start to
    simulate epochs: call partial_fit in mini-batches or re-fit with
    increasing max_iter=1 repeatedly.
    """
    train_losses = []
    val_losses   = []
    train_accs   = []
    val_accs     = []

    log.info("-" * 60)
    log.info("Starting training...")
    log.info(f"{'Epoch':>6} {'TrainLoss':>10} {'ValLoss':>10} "
             f"{'TrainAcc':>10} {'ValAcc':>10}")
    log.info("-" * 60)

    # Initialise weights via first call with max_iter=1
    model.set_params(max_iter=1, warm_start=True)

    classes = np.array([0, 1])

    for epoch in range(1, n_epochs + 1):
        model.partial_fit(X_train, y_train, classes=classes)

        # Compute losses
        p_train = model.predict_proba(X_train)
        p_val   = model.predict_proba(X_val)

        tl = log_loss(y_train, p_train)
        vl = log_loss(y_val,   p_val)
        ta = accuracy_score(y_train, p_train.argmax(1))
        va = accuracy_score(y_val,   p_val.argmax(1))

        train_losses.append(tl)
        val_losses.append(vl)
        train_accs.append(ta)
        val_accs.append(va)

        log.info(f"{epoch:>6}   {tl:>10.4f}   {vl:>10.4f}   "
                 f"{ta:>10.4f}   {va:>10.4f}")

    log.info("-" * 60)
    return train_losses, val_losses, train_accs, val_accs


# ── Validation checks ─────────────────────────────────────────────────────

def validate_training(y_val, p_val_proba,
                      train_losses, val_accs):
    """Fail loudly on degenerate training outcomes."""
    preds = p_val_proba.argmax(1)

    # 1. Constant prediction check
    unique = np.unique(preds)
    if len(unique) < 2:
        raise RuntimeError(
            f"FAILURE: Model outputs CONSTANT predictions ({unique}). "
            f"All samples predicted as class {unique[0]}. "
            f"Check class balance and learning rate."
        )

    # 2. Loss must decrease (first 10 epochs vs last 10)
    if len(train_losses) >= 20:
        early_loss = np.mean(train_losses[:10])
        late_loss  = np.mean(train_losses[-10:])
        if late_loss >= early_loss * 0.99:
            raise RuntimeError(
                f"FAILURE: Training loss did NOT decrease. "
                f"Early={early_loss:.4f}, Late={late_loss:.4f}. "
                f"Try increasing learning rate or network capacity."
            )

    # 3. Accuracy must beat random
    best_val_acc = max(val_accs)
    if best_val_acc < 0.55:
        raise RuntimeError(
            f"FAILURE: Best val accuracy {best_val_acc:.4f} < 0.55. "
            f"Model is no better than random. Debug features or architecture."
        )

    log.info(f"[OK] Validation checks passed. Best val acc = {best_val_acc:.4f}")


# ── Save artefacts ────────────────────────────────────────────────────────

def save_model(model, scaler, meta: dict, out_dir: str = "models"):
    os.makedirs(out_dir, exist_ok=True)
    model_path  = os.path.join(out_dir, "mlp_model.pkl")
    scaler_path = os.path.join(out_dir, "scaler.pkl")
    meta_path   = os.path.join(out_dir, "meta.json")

    with open(model_path,  "wb") as f: pickle.dump(model,  f)
    with open(scaler_path, "wb") as f: pickle.dump(scaler, f)
    with open(meta_path,   "w")  as f: json.dump(meta, f, indent=2)

    log.info(f"Model saved  -> {model_path}")
    log.info(f"Scaler saved -> {scaler_path}")
    log.info(f"Meta saved   -> {meta_path}")


# ── Main ──────────────────────────────────────────────────────────────────

def run_training(feature_path: str = "data/processed/features.pkl",
                 n_epochs: int = 50,
                 seed: int = SEED):

    np.random.seed(seed)

    X, y = load_features(feature_path)

    # Also load feature names if available
    feature_names = None
    try:
        import pickle as _pkl
        with open(feature_path, "rb") as _f:
            _d = _pkl.load(_f)
            feature_names = _d.get("feature_names", None)
    except:
        pass

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=seed)

    X_train, X_val, X_test, scaler = normalise(X_train, X_val, X_test)

    # ── Model architecture ─────────────────────────────────────────────────
    # input_dim → 256 → 128 → 64 → 2
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,               # L2 regularisation
        learning_rate_init=1e-3,
        max_iter=1,               # controlled manually
        random_state=seed,
        verbose=False
    )

    train_losses, val_losses, train_accs, val_accs = train_epoch_by_epoch(
        model, X_train, y_train, X_val, y_val, n_epochs=n_epochs
    )

    # Validate training quality
    p_val = model.predict_proba(X_val)
    validate_training(y_val, p_val, train_losses, val_accs)

    # Final test-set evaluation
    p_test = model.predict_proba(X_test)
    test_acc = accuracy_score(y_test, p_test.argmax(1))
    test_precision = precision_score(y_test, p_test.argmax(1), zero_division=0)
    test_recall = recall_score(y_test, p_test.argmax(1), zero_division=0)
    log.info(f"Hold-out TEST accuracy:  {test_acc:.4f}")
    log.info(f"Hold-out TEST precision: {test_precision:.4f}")
    log.info(f"Hold-out TEST recall:    {test_recall:.4f}")

    # ── ROC-based calibration thresholds ─────────────────────────────────
    # Use validation set to find optimal thresholds
    p_val_fake = model.predict_proba(X_val)[:, 1]  # probability of FAKE class
    fpr, tpr, thresholds = roc_curve(y_val, p_val_fake)

    # Optimal threshold (Youden's J statistic: maximize TPR - FPR)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = float(thresholds[optimal_idx])

    # High-risk threshold (FPR < 5%)
    high_risk_idx = np.where(fpr <= 0.05)[0]
    high_risk_threshold = float(thresholds[high_risk_idx[-1]]) if len(high_risk_idx) > 0 else 0.9

    # Critical threshold (FPR < 1%)
    critical_idx = np.where(fpr <= 0.01)[0]
    critical_threshold = float(thresholds[critical_idx[-1]]) if len(critical_idx) > 0 else 0.95

    log.info(f"Calibration thresholds:")
    log.info(f"  Optimal (Youden's J): {optimal_threshold:.4f}")
    log.info(f"  High-risk (FPR<5%):   {high_risk_threshold:.4f}")
    log.info(f"  Critical (FPR<1%):    {critical_threshold:.4f}")

    # ── Per-feature statistics from training data ────────────────────────
    # These are used by the TS inference engine to generate
    # data-driven explanations instead of hardcoded reasons.
    # We compute stats on the UN-normalized training data.
    X_train_raw, _, _, _, _, _ = split_data(X, y, seed=seed)
    feature_means = X_train_raw.mean(axis=0).tolist()
    feature_stds = X_train_raw.std(axis=0).tolist()

    # Per-class stats (real=0, fake=1)
    real_mask = y_train == 0
    fake_mask = y_train == 1
    real_means = X_train[real_mask].mean(axis=0).tolist() if real_mask.sum() > 0 else feature_means
    fake_means = X_train[fake_mask].mean(axis=0).tolist() if fake_mask.sum() > 0 else feature_means

    meta = {
        "timestamp":      datetime.now().isoformat(),
        "seed":           seed,
        "n_epochs":       n_epochs,
        "feature_dim":    int(X.shape[1]),
        "n_train":        int(len(X_train)),
        "n_val":          int(len(X_val)),
        "n_test":         int(len(X_test)),
        "best_val_acc":   float(max(val_accs)),
        "test_acc":       float(test_acc),
        "test_precision": float(test_precision),
        "test_recall":    float(test_recall),
        "final_train_loss": float(train_losses[-1]),
        "final_val_loss":   float(val_losses[-1]),
        "calibration": {
            "optimal_threshold":    optimal_threshold,
            "high_risk_threshold":  high_risk_threshold,
            "critical_threshold":   critical_threshold,
        },
        "feature_stats": {
            "means": feature_means,
            "stds":  feature_stds,
            "real_means": real_means,
            "fake_means": fake_means,
            "names": feature_names or [],
        },
        "train_losses":   [round(x, 6) for x in train_losses],
        "val_losses":     [round(x, 6) for x in val_losses],
        "train_accs":     [round(x, 6) for x in train_accs],
        "val_accs":       [round(x, 6) for x in val_accs],
        "X_test_path":    "data/processed/X_test.npy",
        "y_test_path":    "data/processed/y_test.npy",
    }

    # Save test split for eval.py
    np.save("data/processed/X_test.npy",  X_test)
    np.save("data/processed/y_test.npy",  y_test)
    log.info("Test split saved for eval.py")

    save_model(model, scaler, meta)

    return model, scaler, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fake-call detector")
    parser.add_argument("--feature_path", default="data/processed/features.pkl")
    parser.add_argument("--n_epochs", type=int, default=50)
    parser.add_argument("--seed",     type=int, default=SEED)
    args = parser.parse_args()

    run_training(args.feature_path, args.n_epochs, args.seed)
    log.info("Training complete.")
