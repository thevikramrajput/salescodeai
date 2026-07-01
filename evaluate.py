"""
Evaluation pipeline with full metrics suite.

Usage:
    python evaluate.py                        # Evaluate on data/ directory
    python evaluate.py --data-dir ./test_data # Custom test directory
"""

import os
import sys
import argparse
import time
import warnings
import numpy as np
import cv2

warnings.filterwarnings("ignore")
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
)

from feature_extraction import extract_all_features, FEATURE_NAMES
from utils import load_model, get_image_paths, MODEL_PATH


def evaluate_on_directory(data_dir: str, model_path: str = None):
    model_data = load_model(model_path)
    model = model_data["model"]
    selected_indices = model_data["selected_indices"]
    threshold = model_data["threshold"]

    real_dir = os.path.join(data_dir, "real")
    screen_dir = os.path.join(data_dir, "screen")

    real_paths = get_image_paths(real_dir) if os.path.isdir(real_dir) else []
    screen_paths = get_image_paths(screen_dir) if os.path.isdir(screen_dir) else []

    print(f"Evaluating: {len(real_paths)} real + {len(screen_paths)} screen images")

    all_probs = []
    all_labels = []
    all_paths = []
    latencies = []

    for label, paths in [(0, real_paths), (1, screen_paths)]:
        for path in paths:
            try:
                start = time.perf_counter()
                features = extract_all_features(path)
                fv = np.array([[features[f] for f in FEATURE_NAMES]])
                fv_selected = fv[:, selected_indices]
                prob = model.predict_proba(fv_selected)[:, 1][0]
                elapsed_ms = (time.perf_counter() - start) * 1000

                all_probs.append(prob)
                all_labels.append(label)
                all_paths.append(path)
                latencies.append(elapsed_ms)
            except Exception as e:
                print(f"  Error on {os.path.basename(path)}: {e}")

    if len(all_probs) == 0:
        print("No images processed successfully.")
        return

    y_true = np.array(all_labels)
    y_scores = np.array(all_probs)
    y_pred = (y_scores >= threshold).astype(int)

    print(f"\n{'=' * 60}")
    print(f"EVALUATION RESULTS (threshold={threshold:.4f})")
    print(f"{'=' * 60}")

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print(f"\n  Accuracy:          {acc:.4f}")
    print(f"  Balanced Accuracy: {bal_acc:.4f}")
    print(f"  Precision (macro): {prec_macro:.4f}")
    print(f"  Recall (macro):    {rec_macro:.4f}")
    print(f"  F1 (macro):        {f1_macro:.4f}")

    if len(np.unique(y_true)) > 1:
        auc_roc = roc_auc_score(y_true, y_scores)
        auc_pr = average_precision_score(y_true, y_scores)
        print(f"  ROC-AUC:           {auc_roc:.4f}")
        print(f"  PR-AUC:            {auc_pr:.4f}")

    print(f"\n  Per-class report:")
    print(classification_report(
        y_true, y_pred, target_names=["Real (0)", "Screen (1)"], digits=4
    ))

    cm = confusion_matrix(y_true, y_pred)
    print(f"  Confusion Matrix:")
    print(f"                 Pred Real  Pred Screen")
    print(f"  Actual Real    {cm[0][0]:>8d}  {cm[0][1]:>11d}")
    print(f"  Actual Screen  {cm[1][0]:>8d}  {cm[1][1]:>11d}")

    print(f"\n{'=' * 60}")
    print("LATENCY & RESOURCE METRICS")
    print(f"{'=' * 60}")

    lat = np.array(latencies)
    print(f"  Mean latency:   {lat.mean():.1f} ms")
    print(f"  Median latency: {np.median(lat):.1f} ms")
    print(f"  P95 latency:    {np.percentile(lat, 95):.1f} ms")
    print(f"  P99 latency:    {np.percentile(lat, 99):.1f} ms")
    print(f"  Min latency:    {lat.min():.1f} ms")
    print(f"  Max latency:    {lat.max():.1f} ms")

    model_size = os.path.getsize(model_path or MODEL_PATH)
    print(f"  Model size:     {model_size / 1024:.1f} KB")

    misclassified = np.where(y_true != y_pred)[0]
    if len(misclassified) > 0:
        print(f"\n{'=' * 60}")
        print(f"MISCLASSIFIED IMAGES ({len(misclassified)})")
        print(f"{'=' * 60}")
        for idx in misclassified:
            true_label = "Real" if y_true[idx] == 0 else "Screen"
            pred_label = "Real" if y_pred[idx] == 0 else "Screen"
            print(f"  {os.path.basename(all_paths[idx]):40s}  true={true_label}  pred={pred_label}  prob={y_scores[idx]:.4f}")

    try:
        _save_plots(y_true, y_scores, y_pred, threshold, data_dir)
    except Exception as e:
        print(f"\n  Could not save plots: {e}")

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1": f1_macro,
        "precision": prec_macro,
        "recall": rec_macro,
        "mean_latency_ms": float(lat.mean()),
        "model_size_kb": model_size / 1024,
        "n_misclassified": len(misclassified),
    }


def _save_plots(y_true, y_scores, y_pred, threshold, data_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(os.path.dirname(data_dir), "plots")
    os.makedirs(plot_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc_val = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else 0
    axes[0].plot(fpr, tpr, "b-", linewidth=2, label=f"AUC = {auc_val:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    prec, rec, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    axes[1].plot(rec, prec, "r-", linewidth=2, label=f"AP = {ap:.4f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    cm = confusion_matrix(y_true, y_pred)
    im = axes[2].imshow(cm, cmap="Blues", aspect="auto")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Real", "Screen"])
    axes[2].set_yticklabels(["Real", "Screen"])
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")
    axes[2].set_title(f"Confusion Matrix (t={threshold:.3f})")
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, fontweight="bold")
    plt.colorbar(im, ax=axes[2])

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "evaluation.png"), dpi=150)
    plt.close()
    print(f"\n  Plots saved to {plot_dir}/evaluation.png")


def main():
    parser = argparse.ArgumentParser(description="Evaluate screen recapture detector")
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    evaluate_on_directory(args.data_dir, args.model)


if __name__ == "__main__":
    main()
