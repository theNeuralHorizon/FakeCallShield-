"""
train_real.py
Trains the voice detector the app ships and writes assets/model_weights.json.

    python ml/train_real.py <folder from ml/build_clips.py>

Run scripts/extractFeatures.ts on the folder first. The threshold comes from
cross-validation in which a whole family (a TTS engine, or one language of real
speech) is always scored by a model that never saw it. The "test" rows are only
used for the printed report. They influence nothing in the exported file.
"""

import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

N_FEATURES = 154
FOLDS = 5
SEEDS = 3
HIDDEN = 128
FALSE_ALARMS = 0.05  # accepted share of real 3-second clips flagged in cross-validation
WEIGHTS = os.path.join(os.path.dirname(__file__), "..", "assets", "model_weights.json")


def load(folder):
    parts = sorted(glob.glob(os.path.join(folder, "features.*")), key=lambda p: int(p.rsplit(".", 1)[1]))
    X = np.concatenate([np.fromfile(p, dtype="<f4") for p in parts]).reshape(-1, N_FEATURES).astype(float)
    with open(os.path.join(folder, "clips.csv"), newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(X):
        raise SystemExit(f"{len(rows)} clips but {len(X)} feature rows: run every part of extractFeatures.ts")
    column = lambda name: np.array([r[name] for r in rows])
    return X, column("label").astype(int), column("collection"), column("family"), column("split"), column("variant")


def balance(y, collection):
    """Both classes weigh the same, and large collections do not drown small ones."""
    w = np.zeros(len(y))
    for label in (0, 1):
        for name in np.unique(collection[y == label]):
            rows = (y == label) & (collection == name)
            w[rows] = 1 / np.sqrt(rows.sum())
        w[y == label] /= w[y == label].sum()
    return w * len(y)


def fit(X, y, collection):
    """One hidden layer. Several seeds are averaged, which is itself one wider network."""
    scaler = StandardScaler().fit(X)
    Z, w = scaler.transform(X), balance(y, collection)
    nets = [MLPClassifier((HIDDEN,), alpha=0.3, max_iter=12, batch_size=256, random_state=s).fit(Z, y, w)
            for s in range(SEEDS)]
    return {
        "scaler": scaler,
        "weights": [np.hstack([n.coefs_[0] for n in nets]), np.vstack([n.coefs_[1] for n in nets]) / SEEDS],
        "biases": [np.concatenate([n.intercepts_[0] for n in nets]), np.mean([n.intercepts_[1] for n in nets], axis=0)],
    }


def logit(model, X):
    hidden = np.maximum(0, model["scaler"].transform(X) @ model["weights"][0] + model["biases"][0])
    return (hidden @ model["weights"][1] + model["biases"][1]).ravel()


def held_out_scores(X, y, collection, family):
    rng, scores = np.random.default_rng(1), np.zeros(len(X))
    fold = np.zeros(len(X), int)
    for label in (0, 1):
        names, sizes = np.unique(family[y == label], return_counts=True)
        load_ = np.zeros(FOLDS)
        for i in np.argsort(-(sizes + rng.random(len(sizes)))):  # largest family into the emptiest fold
            k = int(load_.argmin())
            load_[k] += sizes[i]
            fold[(y == label) & (family == names[i])] = k
    for k in range(FOLDS):
        out = fold == k
        scores[out] = logit(fit(X[~out], y[~out], collection[~out]), X[out])
    return scores


def false_alarm_threshold(scores, collection, rate):
    """Lowest cut at which at most `rate` of clips are flagged, each collection counting equally."""
    names = np.unique(collection)
    lo, hi = scores.min(), scores.max() + 1e-6
    for _ in range(50):
        mid = (lo + hi) / 2
        if np.mean([np.mean(scores[collection == n] >= mid) for n in names]) <= rate:
            hi = mid
        else:
            lo = mid
    return hi


def report(title, scores, cut, y, group, variant):
    print(f"\n{title} (share flagged as synthetic: as recorded / degraded)")
    for label, kind in ((0, "person   "), (1, "synthetic")):
        rates = []
        for name in np.unique(group[y == label]):
            rows = (y == label) & (group == name)
            pair = [np.mean(scores[rows & (variant == v)] >= cut) for v in ("clean", "degraded")]
            rates.append(pair)
            print(f"  {kind} {name:44s} {pair[0]:6.1%} / {pair[1]:6.1%}  of {rows.sum() // 2}")
        print(f"  {kind} {'average':44s} {np.mean(rates, 0)[0]:6.1%} / {np.mean(rates, 0)[1]:6.1%}")


def main(folder):
    X, y, collection, family, split, variant = load(folder)
    dev, test = split == "dev", split == "test"
    names = json.load(open(WEIGHTS))["feature_stats"]["names"]

    scores = held_out_scores(X[dev], y[dev], collection[dev], family[dev])
    yd, real = y[dev], y[dev] == 0
    cut = false_alarm_threshold(scores[real], collection[dev][real], FALSE_ALARMS)
    report("Cross-validation, whole families held out", scores, cut, yd,
           np.where(real, "real languages", family[dev]), variant[dev])

    model = fit(X[dev], yd, collection[dev])
    if test.any():
        report("Test, never used for training or tuning", logit(model, X[test]), cut, y[test], collection[test], variant[test])

    # Move the calibrated cut to exactly 0.5. The settings slider, its labels and
    # the live-call view all treat 0.5 as the balanced point.
    model["biases"][1] = model["biases"][1] - cut
    shifted, w = scores - cut, balance(yd, collection[dev])
    loss = lambda t: np.average(np.logaddexp(0, np.where(real, 1, -1) * shifted / t), weights=w)
    temperature = float(minimize_scalar(loss, bounds=(0.5, 20), method="bounded").x)
    probability = lambda s: float(1 / (1 + np.exp(-s / temperature)))

    digits = lambda a: np.round(a, 6).tolist()
    data = {
        "model_type": "mlp",
        "input_dim": N_FEATURES,
        "output_classes": ["REAL", "FAKE"],
        "architecture": [N_FEATURES, HIDDEN * SEEDS, 1],
        "activation": "relu",
        "output": "sigmoid",
        "weights": [digits(m) for m in model["weights"]],
        "biases": [digits(b) for b in model["biases"]],
        "scaler_mean": model["scaler"].mean_.tolist(),
        "scaler_scale": model["scaler"].scale_.tolist(),
        "temperature": temperature,
        "calibration": {
            "optimal_threshold": 0.5,
            "high_risk_threshold": probability(false_alarm_threshold(shifted[real], collection[dev][real], 0.02)),
            "critical_threshold": probability(false_alarm_threshold(shifted[real], collection[dev][real], 0.005)),
        },
        "feature_stats": {
            "means": X[dev].mean(0).tolist(),
            "stds": X[dev].std(0).tolist(),
            "real_means": X[dev][real].mean(0).tolist(),
            "fake_means": X[dev][~real].mean(0).tolist(),
            "names": names,
        },
    }
    with open(WEIGHTS, "w") as f:
        json.dump(data, f)
    print(f"\nWrote {os.path.normpath(WEIGHTS)}, {os.path.getsize(WEIGHTS) / 1e6:.1f} MB, "
          f"temperature {temperature:.2f}, calibration {data['calibration']}")


if __name__ == "__main__":
    main(sys.argv[1])
