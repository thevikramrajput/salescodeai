"""
Threshold optimization: ROC search, Youden Index, Max-F1.
"""

import numpy as np
from sklearn.metrics import roc_curve, f1_score


def find_optimal_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> dict:
    """Run all threshold optimization methods, return best threshold and report."""
    youden_t, youden_j = youden_index(y_true, y_scores)
    f1_t, f1_val = max_f1_threshold(y_true, y_scores)
    roc_t = roc_closest_threshold(y_true, y_scores)

    results = {
        "youden": {"threshold": youden_t, "J": youden_j},
        "max_f1": {"threshold": f1_t, "f1": f1_val},
        "roc_closest": {"threshold": roc_t},
    }

    thresholds = [youden_t, f1_t, roc_t]
    scores = []
    for t in thresholds:
        preds = (y_scores >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        scores.append(f1)

    best_idx = int(np.argmax(scores))
    results["best_threshold"] = thresholds[best_idx]
    results["best_method"] = ["youden", "max_f1", "roc_closest"][best_idx]
    results["best_f1"] = scores[best_idx]

    return results


def youden_index(y_true: np.ndarray, y_scores: np.ndarray):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx]), float(j_scores[best_idx])


def max_f1_threshold(y_true: np.ndarray, y_scores: np.ndarray):
    thresholds = np.linspace(0.01, 0.99, 200)
    best_f1 = 0.0
    best_t = 0.5
    for t in thresholds:
        preds = (y_scores >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return float(best_t), float(best_f1)


def roc_closest_threshold(y_true: np.ndarray, y_scores: np.ndarray):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    distances = np.sqrt(fpr ** 2 + (1 - tpr) ** 2)
    best_idx = np.argmin(distances)
    return float(thresholds[best_idx])


def print_threshold_report(results: dict):
    print(f"\nThreshold Optimization Report")
    print(f"{'-' * 50}")
    print(f"Youden Index:   threshold={results['youden']['threshold']:.4f}  J={results['youden']['J']:.4f}")
    print(f"Max F1:         threshold={results['max_f1']['threshold']:.4f}  F1={results['max_f1']['f1']:.4f}")
    print(f"ROC Closest:    threshold={results['roc_closest']['threshold']:.4f}")
    print(f"{'-' * 50}")
    print(f"Selected:       threshold={results['best_threshold']:.4f}  (method={results['best_method']}, F1={results['best_f1']:.4f})")
