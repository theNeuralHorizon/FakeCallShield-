"""
infer.py
Run inference on an unseen .wav file.
"""

import os
import sys
import pickle
import logging
import argparse
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import read_wav, resample, trim_or_pad, validate_signal
from features   import extract_features_from_signal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

TARGET_SR  = 16000
TARGET_LEN = TARGET_SR * 3


def load_model(model_dir="models"):
    model_path  = os.path.join(model_dir, "mlp_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    meta_path   = os.path.join(model_dir, "meta.json")

    for p in [model_path, scaler_path, meta_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p}. Run train.py first.")

    with open(model_path,  "rb") as f: model  = pickle.load(f)
    with open(scaler_path, "rb") as f: scaler = pickle.load(f)
    with open(meta_path,   "r")  as f: meta   = json.load(f)

    return model, scaler, meta


def preprocess_audio(wav_path):
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    sig, sr = read_wav(wav_path)
    if not validate_signal(sig, wav_path):
        raise ValueError(f"Invalid or corrupt audio: {wav_path}")

    sig = resample(sig, sr, TARGET_SR)
    sig = trim_or_pad(sig, TARGET_LEN)
    return sig.astype(np.float32)


def predict(wav_path, model_dir="models"):
    log.info(f"Loading model from {model_dir}...")
    model, scaler, meta = load_model(model_dir)

    log.info(f"Preprocessing {wav_path}...")
    signal = preprocess_audio(wav_path)

    log.info("Extracting features...")
    feat = extract_features_from_signal(signal)

    # Clean NaN/Inf instead of crashing
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    feat_scaled = scaler.transform(feat.reshape(1, -1))

    proba = model.predict_proba(feat_scaled)[0]
    p_fake = float(proba[1])
    p_real = float(proba[0])

    label      = "FAKE" if p_fake >= 0.5 else "REAL"
    confidence = max(p_fake, p_real)

    # Use calibration thresholds if available
    calibration = meta.get("calibration", {})
    optimal = calibration.get("optimal_threshold", 0.5)
    high_risk = calibration.get("high_risk_threshold", 0.8)
    critical = calibration.get("critical_threshold", 0.9)

    label = "FAKE" if p_fake >= optimal else "REAL"

    if p_fake >= critical:
        reason = f"Model confidence {p_fake*100:.1f}% -- strong synthetic voice indicators."
    elif p_fake >= high_risk:
        reason = f"Model confidence {p_fake*100:.1f}% -- likely synthetic voice."
    elif p_fake >= optimal:
        reason = f"Model confidence {p_fake*100:.1f}% -- above detection threshold."
    else:
        reason = f"Model confidence {(1-p_fake)*100:.1f}% authentic -- natural voice characteristics."

    result = {
        "file":       wav_path,
        "label":      label,
        "p_fake":     round(p_fake, 4),
        "p_real":     round(p_real, 4),
        "confidence": round(confidence, 4),
        "reason":     reason,
    }

    log.info(f"  Result: {label} (p_fake={p_fake:.4f}, confidence={confidence:.4f})")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Infer on a single WAV file")
    parser.add_argument("wav_path",   type=str, help="Path to input .wav file")
    parser.add_argument("--model_dir", default="models")
    args = parser.parse_args()

    result = predict(args.wav_path, args.model_dir)
    print(json.dumps(result, indent=2))
