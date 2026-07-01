"""
Training pipeline for screen recapture detector.

Usage:
    python training.py                                   # Default: data/ dir, 3x augmentation
    python training.py --data-dir ./data --aug-factor 3   # Custom
    python training.py --no-augment                       # Skip augmentation
"""

import os
import sys
import argparse
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, classification_report,
)
from lightgbm import LGBMClassifier

from feature_extraction import extract_all_features, FEATURE_NAMES
from feature_selection import FeatureSelector
from threshold_search import find_optimal_threshold, print_threshold_report
from augment import random_augment
from utils import get_image_paths, save_model, ensure_dir, MODEL_PATH

import cv2


def load_dataset(data_dir: str, aug_factor: int = 0):
    """Load images from data/real/ and data/screen/, extract features."""
    real_dir = os.path.join(data_dir, "real")
    screen_dir = os.path.join(data_dir, "screen")

    if not os.path.isdir(real_dir) or not os.path.isdir(screen_dir):
        print(f"Error: Expected directories {real_dir} and {screen_dir}")
        sys.exit(1)

    real_paths = get_image_paths(real_dir)
    screen_paths = get_image_paths(screen_dir)
    print(f"Found {len(real_paths)} real + {len(screen_paths)} screen images")

    if len(real_paths) == 0 or len(screen_paths) == 0:
        print("Error: Need at least 1 image in each class directory")
        sys.exit(1)

    all_features = []
    all_labels = []
    failed = 0

    for label, paths in [(0, real_paths), (1, screen_paths)]:
        for path in paths:
            try:
                img = cv2.imread(path)
                if img is None:
                    failed += 1
                    continue

                features = extract_all_features(img)
                all_features.append([features[f] for f in FEATURE_NAMES])
                all_labels.append(label)

                for _ in range(aug_factor):
                    aug_img = random_augment(img)
                    features_aug = extract_all_features(aug_img)
                    all_features.append([features_aug[f] for f in FEATURE_NAMES])
                    all_labels.append(label)

            except Exception as e:
                print(f"  Warning: Failed on {os.path.basename(path)}: {e}")
                failed += 1

    if failed > 0:
        print(f"  Skipped {failed} images due to errors")

    X = np.array(all_features, dtype=np.float64)
    y = np.array(all_labels, dtype=np.int32)

    nan_mask = np.isnan(X) | np.isinf(X)
    if nan_mask.any():
        X[nan_mask] = 0.0
        print(f"  Replaced {nan_mask.sum()} NaN/Inf values with 0")

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Class 0 (real):   {(y == 0).sum()}")
    print(f"  Class 1 (screen): {(y == 1).sum()}")

    return X, y


def train_model(X: np.ndarray, y: np.ndarray, n_folds: int = 5):
    """Full training pipeline: feature selection -> CV -> threshold optimization."""
    print(f"\n{'=' * 60}")
    print("FEATURE SELECTION")
    print(f"{'=' * 60}")

    selector = FeatureSelector(
        variance_threshold=0.01,
        correlation_threshold=0.95,
        n_features=min(28, X.shape[1]),
    )
    X_selected = selector.fit_transform(X, y, FEATURE_NAMES)
    selector.print_report()
    selected_names = selector.selected_names_

    print(f"\n{'=' * 60}")
    print(f"CROSS-VALIDATION ({n_folds}-fold)")
    print(f"{'=' * 60}")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_metrics = []
    all_val_probs = np.zeros(len(y))
    all_val_flags = np.zeros(len(y), dtype=bool)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_selected, y)):
        X_train, X_val = X_selected[train_idx], X_selected[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="binary",
            metric="binary_logloss",
            verbose=-1,
            n_jobs=-1,
            random_state=42 + fold,
        )
        model.fit(X_train, y_train)

        val_probs = model.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)

        acc = accuracy_score(y_val, val_preds)
        bal_acc = balanced_accuracy_score(y_val, val_preds)
        f1 = f1_score(y_val, val_preds)
        auc = roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else 0.0

        fold_metrics.append({"acc": acc, "bal_acc": bal_acc, "f1": f1, "auc": auc})
        all_val_probs[val_idx] = val_probs
        all_val_flags[val_idx] = True

        print(f"  Fold {fold + 1}: Acc={acc:.4f}  Bal_Acc={bal_acc:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

    mean_acc = np.mean([m["acc"] for m in fold_metrics])
    mean_f1 = np.mean([m["f1"] for m in fold_metrics])
    mean_auc = np.mean([m["auc"] for m in fold_metrics])
    std_acc = np.std([m["acc"] for m in fold_metrics])

    print(f"\n  Mean Accuracy:   {mean_acc:.4f} +/- {std_acc:.4f}")
    print(f"  Mean F1:         {mean_f1:.4f}")
    print(f"  Mean AUC:        {mean_auc:.4f}")

    print(f"\n{'=' * 60}")
    print("THRESHOLD OPTIMIZATION")
    print(f"{'=' * 60}")

    val_mask = all_val_flags
    threshold_results = find_optimal_threshold(y[val_mask], all_val_probs[val_mask])
    print_threshold_report(threshold_results)
    best_threshold = threshold_results["best_threshold"]

    print(f"\n{'=' * 60}")
    print("TRAINING FINAL MODEL (all data)")
    print(f"{'=' * 60}")

    final_model = LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="binary",
        metric="binary_logloss",
        verbose=-1,
        n_jobs=-1,
        random_state=42,
    )
    final_model.fit(X_selected, y)

    train_probs = final_model.predict_proba(X_selected)[:, 1]
    train_preds = (train_probs >= best_threshold).astype(int)
    train_acc = accuracy_score(y, train_preds)
    print(f"  Training accuracy (threshold={best_threshold:.4f}): {train_acc:.4f}")

    model_data = {
        "model": final_model,
        "feature_names": FEATURE_NAMES,
        "selected_features": selected_names,
        "selected_indices": selector.selected_indices_,
        "threshold": best_threshold,
        "cv_accuracy": mean_acc,
        "cv_std": std_acc,
        "cv_f1": mean_f1,
        "cv_auc": mean_auc,
        "n_train_samples": len(y),
        "version": "2.0.0",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    save_model(model_data)
    model_size = os.path.getsize(MODEL_PATH)
    print(f"\n  Model saved to {MODEL_PATH}")
    print(f"  Model size: {model_size / 1024:.1f} KB")

    print(f"\n{'=' * 60}")
    print("FEATURE IMPORTANCE (top 10)")
    print(f"{'=' * 60}")

    importances = final_model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    for rank, idx in enumerate(sorted_idx[:10]):
        name = selected_names[idx]
        imp = importances[idx]
        print(f"  {rank + 1:2d}. {name:25s}  importance={imp}")

    return model_data


def main():
    parser = argparse.ArgumentParser(description="Train screen recapture detector")
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    parser.add_argument("--aug-factor", type=int, default=3, help="Augmentation factor (0 to disable)")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    aug = 0 if args.no_augment else args.aug_factor

    print(f"{'=' * 60}")
    print("SCREEN RECAPTURE DETECTOR -- TRAINING")
    print(f"{'=' * 60}")
    print(f"Data directory:   {args.data_dir}")
    print(f"Augmentation:     {aug}x")
    print(f"CV folds:         {args.folds}")

    start = time.time()

    print(f"\n{'=' * 60}")
    print("LOADING & EXTRACTING FEATURES")
    print(f"{'=' * 60}")

    X, y = load_dataset(args.data_dir, aug_factor=aug)
    model_data = train_model(X, y, n_folds=args.folds)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE in {elapsed:.1f}s")
    print(f"{'=' * 60}")
    print(f"  CV Accuracy:  {model_data['cv_accuracy']:.4f} +/- {model_data['cv_std']:.4f}")
    print(f"  CV F1:        {model_data['cv_f1']:.4f}")
    print(f"  CV AUC:       {model_data['cv_auc']:.4f}")
    print(f"  Threshold:    {model_data['threshold']:.4f}")


if __name__ == "__main__":
    main()
