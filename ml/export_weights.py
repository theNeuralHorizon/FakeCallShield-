"""
export_weights.py
Export trained MLP + Random Forest ensemble to a single JSON file for
on-device TypeScript inference. Includes:
  - MLP weights and biases
  - Random Forest decision trees (serialized node arrays)
  - Scaler statistics
  - Feature statistics for data-driven explanations
  - Calibration thresholds from ROC analysis
  - Temperature scaling parameter
"""

import os
import pickle
import json
import numpy as np


def export_rf_to_json(rf_model):
    """
    Serialize a sklearn RandomForestClassifier to JSON-compatible format.
    Each tree is stored as parallel arrays (like sklearn's internal format):
      feature[i]       - feature index to split on (-2 for leaf)
      threshold[i]     - split threshold
      children_left[i] - left child index (-1 for leaf)
      children_right[i]- right child index (-1 for leaf)
      value[i]         - [real, fake] class weights at node (fractions since scikit-learn 1.3)
    """
    trees = []
    for estimator in rf_model.estimators_:
        tree = estimator.tree_
        tree_data = {
            "feature": tree.feature.tolist(),
            "threshold": [round(float(t), 6) for t in tree.threshold],
            "children_left": tree.children_left.tolist(),
            "children_right": tree.children_right.tolist(),
            "value": [[round(float(v[0][0]), 6), round(float(v[0][1]), 6)] for v in tree.value],
        }
        trees.append(tree_data)
    return {"trees": trees, "n_estimators": len(trees)}


def export_to_json(model_path="models/mlp_model.pkl",
                   scaler_path="models/scaler.pkl",
                   meta_path="models/meta.json",
                   rf_path="models/rf_model.pkl",
                   output_path="assets/model_weights.json"):

    print(f"Reading MLP model from {model_path}...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    print(f"Reading scaler from {scaler_path}...")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    print(f"Reading meta from {meta_path}...")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # MLP weights and biases
    weights = [w.tolist() for w in model.coefs_]
    biases  = [b.tolist() for b in model.intercepts_]
    architecture = [model.coefs_[0].shape[0]] + list(model.hidden_layer_sizes) + [model.n_outputs_]

    data = {
        "model_type":     meta.get("model_type", "mlp"),
        "input_dim":      model.coefs_[0].shape[0],
        "output_classes": ["REAL", "FAKE"],

        # MLP
        "mlp": {
            "architecture": architecture,
            "activation":   model.activation,
            "output":       "sigmoid" if model.n_outputs_ == 1 else "softmax",
            "weights":      weights,
            "biases":       biases,
        },

        # Scaler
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

        # Ensemble config
        "ensemble_weights": meta.get("ensemble_weights", [0.5, 0.5]),
        "temperature":      meta.get("temperature", 1.0),
    }

    # Backward compatibility: also expose weights/biases at top level
    data["architecture"] = architecture
    data["activation"]   = model.activation
    data["output"]       = "sigmoid" if model.n_outputs_ == 1 else "softmax"
    data["weights"]      = weights
    data["biases"]       = biases

    # Random Forest (if available)
    if os.path.exists(rf_path):
        print(f"Reading RF model from {rf_path}...")
        with open(rf_path, "rb") as f:
            rf_model = pickle.load(f)
        data["rf"] = export_rf_to_json(rf_model)
        print(f"  RF: {data['rf']['n_estimators']} trees serialized")
    else:
        print(f"  No RF model found at {rf_path} — MLP only export")
        data["model_type"] = "mlp"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(data, f)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nExported to {output_path} ({size_mb:.2f} MB)")
    print(f"  Model type:    {data['model_type']}")
    print(f"  Architecture:  {architecture}")
    print(f"  Input dim:     {data['input_dim']}")
    print(f"  Temperature:   {data['temperature']}")
    print(f"  Calibration:   {data['calibration']}")
    print(f"  Feature names: {len(data['feature_stats'].get('names', []))} features")

    if size_mb > 10:
        print(f"  WARNING: Model file is {size_mb:.1f} MB — exceeds 10MB budget!")


if __name__ == "__main__":
    export_to_json(
        model_path="models/mlp_model.pkl",
        scaler_path="models/scaler.pkl",
        meta_path="models/meta.json",
        rf_path="models/rf_model.pkl",
        output_path="assets/model_weights.json"
    )
