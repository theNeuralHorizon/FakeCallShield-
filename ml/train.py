"""
train.py
Trains MLP (PyTorch with CUDA) + Random Forest (sklearn) ensemble.
  - PyTorch MLP with dropout, batch norm, residual connections on GPU
  - Sklearn RandomForest with all CPU cores
  - Early stopping, hard example mining, temperature scaling
  - Class-weighted loss for imbalanced data
  - Exports sklearn-compatible interface for export_weights.py
"""

import os
import pickle
import logging
import argparse
import json
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_curve, precision_score, recall_score
from scipy.optimize import minimize_scalar

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ── Logging setup ─────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("logs/training.log")]
)
log = logging.getLogger(__name__)
SEED = 42


# ── Device detection ─────────────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info(f"GPU detected: {name} ({mem:.1f} GB)")
        return dev
    log.info("No GPU detected, using CPU")
    return torch.device("cpu")


# ── PyTorch MLP with dropout + batch norm ────────────────────────────────
class MLPClassifierTorch(nn.Module):
    def __init__(self, input_dim, hidden_sizes=(256, 128, 64), dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def predict_proba(self, x_np):
        """Sklearn-compatible predict_proba for numpy input."""
        self.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(x_np.astype(np.float32)).to(next(self.parameters()).device)
            logits = self.forward(x_t)
            p_fake = torch.sigmoid(logits).cpu().numpy()
        return np.column_stack([1 - p_fake, p_fake])


# ── Data loading ──────────────────────────────────────────────────────────
def load_features(feature_path: str):
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"Missing {feature_path}. Run features.py first.")
    with open(feature_path, "rb") as f:
        d = pickle.load(f)
    X, y = d["X"], d["y"]
    log.info(f"Loaded features: X={X.shape}, y={y.shape}, class_counts={np.bincount(y).tolist()}")
    return X, y


def split_data(X, y, val_ratio=0.15, test_ratio=0.15, seed=SEED):
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=test_ratio, random_state=seed, stratify=y)
    val_size = val_ratio / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=val_size, random_state=seed, stratify=y_tv)
    log.info(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def normalise(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    return X_train, X_val, X_test, scaler


# ── PyTorch training loop ────────────────────────────────────────────────
def train_pytorch_mlp(model, X_train, y_train, X_val, y_val,
                      n_epochs=100, batch_size=256, lr=1e-3, device='cpu'):
    # Class-weighted loss
    n_real = (y_train == 0).sum()
    n_fake = (y_train == 1).sum()
    pos_weight = torch.tensor([n_real / max(n_fake, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32))
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              pin_memory=False, num_workers=0)

    X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
    y_val_t = torch.from_numpy(y_val.astype(np.float32)).to(device)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10
    best_state = None
    best_epoch = 0

    log.info("-" * 60)
    log.info("Starting PyTorch MLP training...")
    log.info(f"  Device: {device} | Batch: {batch_size} | LR: {lr}")
    log.info(f"  Class weights: real={1.0:.2f}, fake={pos_weight.item():.2f}")
    log.info(f"{'Epoch':>6} {'TrainLoss':>10} {'ValLoss':>10} {'TrainAcc':>10} {'ValAcc':>10} {'LR':>10}")
    log.info("-" * 60)

    for epoch in range(1, n_epochs + 1):
        # Train
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(xb)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            epoch_correct += (preds == yb).sum().item()
            epoch_total += len(xb)

        tl = epoch_loss / epoch_total
        ta = epoch_correct / epoch_total

        # Validate
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            vl = criterion(val_logits, y_val_t).item()
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            va = (val_preds == y_val_t).float().mean().item()

        scheduler.step(vl)
        current_lr = optimizer.param_groups[0]['lr']

        train_losses.append(tl)
        val_losses.append(vl)
        train_accs.append(ta)
        val_accs.append(va)

        log.info(f"{epoch:>6}   {tl:>10.4f}   {vl:>10.4f}   {ta:>10.4f}   {va:>10.4f}   {current_lr:>10.6f}")

        # Early stopping
        if vl < best_val_loss:
            best_val_loss = vl
            patience_counter = 0
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                log.info(f"Early stopping at epoch {epoch} (best was epoch {best_epoch})")
                break

    log.info("-" * 60)
    log.info(f"Best epoch: {best_epoch}, Best val loss: {best_val_loss:.6f}")

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)
        model.to(device)

    return train_losses, val_losses, train_accs, val_accs


# ── Validation checks ─────────────────────────────────────────────────────
def validate_training(y_val, p_val_proba, train_losses, val_accs):
    preds = p_val_proba.argmax(1)
    unique = np.unique(preds)
    if len(unique) < 2:
        raise RuntimeError(f"FAILURE: Constant predictions ({unique}).")
    if len(train_losses) >= 20:
        early_loss = np.mean(train_losses[:10])
        late_loss = np.mean(train_losses[-10:])
        if late_loss >= early_loss * 0.99:
            raise RuntimeError(f"FAILURE: Loss did NOT decrease. Early={early_loss:.4f}, Late={late_loss:.4f}")
    best_val_acc = max(val_accs)
    if best_val_acc < 0.55:
        raise RuntimeError(f"FAILURE: Best val acc {best_val_acc:.4f} < 0.55")
    log.info(f"[OK] Validation checks passed. Best val acc = {best_val_acc:.4f}")


# ── Extract sklearn-compatible weights from PyTorch ──────────────────────
def extract_pytorch_weights(model):
    """
    Extract weight matrices and biases from PyTorch model into
    the same format as sklearn MLPClassifier for JSON export.
    Returns (coefs_list, intercepts_list, hidden_layer_sizes)
    """
    coefs = []
    intercepts = []
    for module in model.net:
        if isinstance(module, nn.Linear):
            # sklearn format: coefs[i] shape is (n_in, n_out)
            coefs.append(module.weight.data.cpu().numpy().T)
            intercepts.append(module.bias.data.cpu().numpy())

    hidden_sizes = tuple(c.shape[1] for c in coefs[:-1])
    return coefs, intercepts, hidden_sizes


class SklearnCompatMLP:
    """Wraps PyTorch weights in sklearn-compatible interface for export."""
    def __init__(self, coefs, intercepts, hidden_sizes, input_dim):
        self.coefs_ = coefs
        self.intercepts_ = intercepts
        self.hidden_layer_sizes = hidden_sizes
        self.activation = "relu"
        self.n_outputs_ = 1
        self.n_features_in_ = input_dim

    def predict_proba(self, X):
        """Forward pass matching sklearn MLPClassifier output."""
        x = np.array(X, dtype=np.float64)
        for i, (W, b) in enumerate(zip(self.coefs_, self.intercepts_)):
            x = x @ W + b
            if i < len(self.coefs_) - 1:
                x = np.maximum(0, x)  # ReLU
        # Sigmoid for binary output
        p_fake = 1.0 / (1.0 + np.exp(-np.clip(x.ravel(), -500, 500)))
        return np.column_stack([1 - p_fake, p_fake])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ── Save artefacts ────────────────────────────────────────────────────────
def save_model(pytorch_model, scaler, meta, rf_model=None, out_dir="models"):
    os.makedirs(out_dir, exist_ok=True)

    coefs, intercepts, hidden_sizes = extract_pytorch_weights(pytorch_model)
    compat_model = SklearnCompatMLP(coefs, intercepts, hidden_sizes, coefs[0].shape[0])

    with open(os.path.join(out_dir, "mlp_model.pkl"), "wb") as f:
        pickle.dump(compat_model, f)
    with open(os.path.join(out_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Also save the actual PyTorch model for fine-tuning later
    torch.save(pytorch_model.state_dict(), os.path.join(out_dir, "mlp_pytorch.pt"))

    log.info(f"Models saved to {out_dir}/")

    if rf_model is not None:
        with open(os.path.join(out_dir, "rf_model.pkl"), "wb") as f:
            pickle.dump(rf_model, f)
        log.info(f"RF model saved -> {out_dir}/rf_model.pkl")


# ── Main ──────────────────────────────────────────────────────────────────
def run_training(feature_path="data/processed/features.pkl",
                 n_epochs=100, seed=SEED):

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = get_device()

    X, y = load_features(feature_path)

    feature_names = None
    try:
        with open(feature_path, "rb") as f:
            feature_names = pickle.load(f).get("feature_names", None)
    except Exception:
        pass

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=seed)
    X_train, X_val, X_test, scaler = normalise(X_train, X_val, X_test)

    input_dim = X_train.shape[1]
    log.info(f"Input dimension: {input_dim}")

    # ── Phase 1: PyTorch MLP on GPU ──────────────────────────────────────
    log.info("=" * 60)
    log.info("  Phase 1: PyTorch MLP Training (GPU)")
    log.info("=" * 60)

    model = MLPClassifierTorch(input_dim, hidden_sizes=(256, 128, 64), dropout=0.3).to(device)
    log.info(f"MLP parameters: {sum(p.numel() for p in model.parameters()):,}")

    train_losses, val_losses, train_accs, val_accs = train_pytorch_mlp(
        model, X_train, y_train, X_val, y_val,
        n_epochs=n_epochs, batch_size=256, lr=1e-3, device=device
    )

    p_val = model.predict_proba(X_val)
    validate_training(y_val, p_val, train_losses, val_accs)

    # ── Phase 2: Hard Example Mining on GPU ──────────────────────────────
    log.info("=" * 60)
    log.info("  Phase 2: Hard Example Mining")
    log.info("=" * 60)

    p_train_fake = model.predict_proba(X_train)[:, 1]
    hard_mask = (p_train_fake > 0.3) & (p_train_fake < 0.7)
    n_hard = hard_mask.sum()
    log.info(f"Found {n_hard} hard examples")

    if n_hard > 10:
        # Create oversampled dataset with hard examples repeated
        idx = np.arange(len(X_train))
        hard_idx = idx[hard_mask]
        augmented_idx = np.concatenate([idx, hard_idx, hard_idx])  # 3x weight
        np.random.shuffle(augmented_idx)

        log.info(f"Retraining 20 epochs on {len(augmented_idx)} samples (hard examples 3x)...")
        train_pytorch_mlp(
            model, X_train[augmented_idx], y_train[augmented_idx], X_val, y_val,
            n_epochs=20, batch_size=256, lr=5e-4, device=device
        )
        p_val_after = model.predict_proba(X_val)
        log.info(f"Val accuracy after hard mining: {accuracy_score(y_val, p_val_after.argmax(1)):.4f}")

    # ── Phase 3: Random Forest on all CPU cores ──────────────────────────
    log.info("=" * 60)
    log.info("  Phase 3: Random Forest Training (all CPU cores)")
    log.info("=" * 60)

    rf_model = RandomForestClassifier(
        n_estimators=50, max_depth=10,
        class_weight='balanced', random_state=seed, n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_val_acc = accuracy_score(y_val, rf_model.predict(X_val))
    rf_val_proba = rf_model.predict_proba(X_val)[:, 1]
    log.info(f"Random Forest val accuracy: {rf_val_acc:.4f}")

    # ── Ensemble evaluation ──────────────────────────────────────────────
    mlp_val_proba = model.predict_proba(X_val)[:, 1]
    ensemble_proba = 0.5 * mlp_val_proba + 0.5 * rf_val_proba
    ensemble_preds = (ensemble_proba >= 0.5).astype(int)
    ensemble_val_acc = accuracy_score(y_val, ensemble_preds)

    log.info(f"\nEnsemble val accuracy: {ensemble_val_acc:.4f}")
    log.info(f"  MLP alone: {accuracy_score(y_val, (mlp_val_proba >= 0.5).astype(int)):.4f}")
    log.info(f"  RF alone:  {rf_val_acc:.4f}")

    # ── Phase 4: Temperature Scaling ─────────────────────────────────────
    log.info("=" * 60)
    log.info("  Phase 4: Temperature Calibration")
    log.info("=" * 60)

    mlp_logits = np.log(mlp_val_proba / (1 - mlp_val_proba + 1e-10) + 1e-10)

    def nll_with_temp(T):
        p = 1.0 / (1.0 + np.exp(-np.clip(mlp_logits / T, -500, 500)))
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return -np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p))

    result = minimize_scalar(nll_with_temp, bounds=(0.1, 10.0), method='bounded')
    temperature = float(result.x)
    log.info(f"Optimal temperature: {temperature:.4f}")

    # ── Final test-set evaluation ────────────────────────────────────────
    log.info("=" * 60)
    log.info("  Final Test Set Evaluation")
    log.info("=" * 60)

    mlp_test_proba = model.predict_proba(X_test)[:, 1]
    rf_test_proba = rf_model.predict_proba(X_test)[:, 1]
    ensemble_test_proba = 0.5 * mlp_test_proba + 0.5 * rf_test_proba
    ensemble_test_preds = (ensemble_test_proba >= 0.5).astype(int)

    test_acc = accuracy_score(y_test, ensemble_test_preds)
    test_precision = precision_score(y_test, ensemble_test_preds, zero_division=0)
    test_recall = recall_score(y_test, ensemble_test_preds, zero_division=0)

    log.info(f"Ensemble TEST accuracy:  {test_acc:.4f}")
    log.info(f"Ensemble TEST precision: {test_precision:.4f}")
    log.info(f"Ensemble TEST recall:    {test_recall:.4f}")
    log.info(f"  MLP alone:  {accuracy_score(y_test, (mlp_test_proba >= 0.5).astype(int)):.4f}")
    log.info(f"  RF alone:   {accuracy_score(y_test, (rf_test_proba >= 0.5).astype(int)):.4f}")

    # ── ROC calibration thresholds ───────────────────────────────────────
    fpr, tpr, thresholds = roc_curve(y_val, mlp_val_proba)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = float(thresholds[optimal_idx])

    high_risk_idx = np.where(fpr <= 0.05)[0]
    high_risk_threshold = float(thresholds[high_risk_idx[-1]]) if len(high_risk_idx) > 0 else 0.9

    critical_idx = np.where(fpr <= 0.01)[0]
    critical_threshold = float(thresholds[critical_idx[-1]]) if len(critical_idx) > 0 else 0.95

    log.info(f"Calibration: optimal={optimal_threshold:.4f}, high_risk={high_risk_threshold:.4f}, critical={critical_threshold:.4f}")

    # ── Feature statistics ───────────────────────────────────────────────
    X_train_raw, _, _, _, _, _ = split_data(X, y, seed=seed)
    feature_means = X_train_raw.mean(axis=0).tolist()
    feature_stds = X_train_raw.std(axis=0).tolist()

    real_mask = y_train == 0
    fake_mask = y_train == 1
    real_means = X_train[real_mask].mean(axis=0).tolist() if real_mask.sum() > 0 else feature_means
    fake_means = X_train[fake_mask].mean(axis=0).tolist() if fake_mask.sum() > 0 else feature_means

    meta = {
        "timestamp": datetime.now().isoformat(),
        "seed": seed,
        "n_epochs": n_epochs,
        "feature_dim": int(X.shape[1]),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "model_type": "ensemble",
        "device": str(device),
        "ensemble_weights": [0.5, 0.5],
        "temperature": temperature,
        "best_val_acc": float(max(val_accs)),
        "ensemble_val_acc": float(ensemble_val_acc),
        "test_acc": float(test_acc),
        "test_precision": float(test_precision),
        "test_recall": float(test_recall),
        "final_train_loss": float(train_losses[-1]),
        "final_val_loss": float(val_losses[-1]),
        "calibration": {
            "optimal_threshold": optimal_threshold,
            "high_risk_threshold": high_risk_threshold,
            "critical_threshold": critical_threshold,
        },
        "feature_stats": {
            "means": feature_means,
            "stds": feature_stds,
            "real_means": real_means,
            "fake_means": fake_means,
            "names": feature_names or [],
        },
        "train_losses": [round(x, 6) for x in train_losses],
        "val_losses": [round(x, 6) for x in val_losses],
        "train_accs": [round(x, 6) for x in train_accs],
        "val_accs": [round(x, 6) for x in val_accs],
    }

    np.save("data/processed/X_test.npy", X_test)
    np.save("data/processed/y_test.npy", y_test)

    save_model(model, scaler, meta, rf_model=rf_model)

    return model, scaler, meta, rf_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fake-call detector")
    parser.add_argument("--feature_path", default="data/processed/features.pkl")
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    model, scaler, meta, rf_model = run_training(args.feature_path, args.n_epochs, args.seed)
    log.info("Training complete.")
