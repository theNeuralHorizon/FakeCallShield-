"""
export_weights.py
─────────────────────────────────────────────────────────────────────────────
Exports trained sklearn MLPClassifier, StandardScaler, feature statistics,
and calibration thresholds to a single JSON file for on-device inference.

The exported JSON includes:
  - Model weights and biases (for MLP forward pass)
  - Scaler mean/scale (for z-score normalization)
  - Feature statistics (means, stds, per-class means) for generating
    data-driven explanations instead of hardcoded reasons
  - Calibration thresholds (from ROC analysis) for risk level assignment
  - Feature names for interpretable output
"""

import os
import pickle
import json
import numpy as np


def export_to_json(model_path="models/mlp_model.pkl",
                   scaler_path="models/scaler.pkl",
                   meta_path="models/meta.json",
                   output_path="assets/model_weights.json"):

    print(f"Reading model from {model_path}...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    print(f"Reading scaler from {scaler_path}...")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    print(f"Reading meta from {meta_path}...")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # Extract weights and biases
    weights = [w.tolist() for w in model.coefs_]
    biases  = [b.tolist() for b in model.intercepts_]

    architecture = [model.coefs_[0].shape[0]] + list(model.hidden_layer_sizes) + [model.n_outputs_]

    data = {
        "architecture":   architecture,
        "activation":     model.activation,
        "output":         "sigmoid" if model.n_outputs_ == 1 else "softmax",
        "input_dim":      model.coefs_[0].shape[0],
        "output_classes": ["REAL", "FAKE"],
        "weights":        weights,
        "biases":         biases,
        "scaler_mean":    scaler.mean_.tolist(),
        "scaler_scale":   scaler.scale_.tolist(),

        # Feature statistics for data-driven explanations
        "feature_stats":  meta.get("feature_stats", {}),

        # Calibration thresholds from ROC analysis
        "calibration":    meta.get("calibration", {
            "optimal_threshold": 0.5,
            "high_risk_threshold": 0.8,
            "critical_threshold": 0.9,
        }),
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(data, f)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"Exported to {output_path} ({size_kb:.1f} KB)")
    print(f"  Architecture: {architecture}")
    print(f"  Input dim: {data['input_dim']}")
    print(f"  Calibration: {data['calibration']}")
    print(f"  Feature names: {len(data['feature_stats'].get('names', []))} features")


if __name__ == "__main__":
    export_to_json(
        model_path="models/mlp_model.pkl",
        scaler_path="models/scaler.pkl",
        meta_path="models/meta.json",
        output_path="assets/model_weights.json"
    )
