"""
Hard negative mining: iterative failure-driven data collection and retraining.

Usage:
    python hard_negative_mining.py                     # Analyze current model failures
    python hard_negative_mining.py --retrain            # Retrain after adding new data
"""

import os
import sys
import argparse
import numpy as np
import cv2

from feature_extraction import extract_all_features, FEATURE_NAMES
from utils import load_model, get_image_paths, MODEL_PATH


def analyze_failures(data_dir: str, model_path: str = None, margin: float = 0.3):
    """Identify misclassified and low-confidence images for hard negative mining."""
    model_data = load_model(model_path)
    model = model_data["model"]
    selected_indices = model_data["selected_indices"]
    threshold = model_data["threshold"]

    real_dir = os.path.join(data_dir, "real")
    screen_dir = os.path.join(data_dir, "screen")

    results = {"misclassified": [], "uncertain": [], "hard_positives": [], "hard_negatives": []}

    for label, label_name, directory in [(0, "real", real_dir), (1, "screen", screen_dir)]:
        if not os.path.isdir(directory):
            continue
        paths = get_image_paths(directory)

        for path in paths:
            try:
                features = extract_all_features(path)
                fv = np.array([[features[f] for f in FEATURE_NAMES]])
                fv[np.isnan(fv) | np.isinf(fv)] = 0.0
                fv_selected = fv[:, selected_indices]
                prob = float(model.predict_proba(fv_selected)[:, 1][0])
                pred = 1 if prob >= threshold else 0

                entry = {
                    "path": path,
                    "filename": os.path.basename(path),
                    "true_label": label,
                    "true_name": label_name,
                    "probability": prob,
                    "predicted": pred,
                }

                if pred != label:
                    results["misclassified"].append(entry)
                    if label == 0:
                        results["hard_positives"].append(entry)
                    else:
                        results["hard_negatives"].append(entry)

                if abs(prob - threshold) < margin:
                    results["uncertain"].append(entry)

            except Exception as e:
                print(f"  Error: {os.path.basename(path)}: {e}")

    print(f"\n{'=' * 60}")
    print("HARD NEGATIVE MINING REPORT")
    print(f"{'=' * 60}")
    print(f"  Misclassified:  {len(results['misclassified'])}")
    print(f"  Uncertain:      {len(results['uncertain'])} (within {margin} of threshold)")
    print(f"  Hard positives: {len(results['hard_positives'])} (real images predicted as screen)")
    print(f"  Hard negatives: {len(results['hard_negatives'])} (screen images predicted as real)")

    if results["misclassified"]:
        print(f"\n  Misclassified images:")
        for entry in results["misclassified"]:
            print(f"    {entry['filename']:40s}  true={entry['true_name']:6s}  prob={entry['probability']:.4f}")

    if results["uncertain"]:
        print(f"\n  Uncertain images (near decision boundary):")
        for entry in sorted(results["uncertain"], key=lambda x: abs(x["probability"] - threshold)):
            status = "OK" if entry["predicted"] == entry["true_label"] else "X"
            print(f"    {status} {entry['filename']:40s}  true={entry['true_name']:6s}  prob={entry['probability']:.4f}")

    print(f"\n  Recommendations:")
    if results["hard_positives"]:
        print(f"    -> Collect more real photos similar to misclassified ones (reduce false positives)")
    if results["hard_negatives"]:
        print(f"    -> Collect more screen photos similar to misclassified ones (reduce false negatives)")
    if results["uncertain"]:
        print(f"    -> Collect images with similar characteristics to uncertain ones")
    if not results["misclassified"] and not results["uncertain"]:
        print(f"    -> Model performs well. Consider testing on new data sources.")

    return results


def main():
    parser = argparse.ArgumentParser(description="Hard negative mining for screen recapture detector")
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--retrain", action="store_true", help="Retrain after analysis")
    args = parser.parse_args()

    results = analyze_failures(args.data_dir, args.model, args.margin)

    if args.retrain:
        print(f"\n{'=' * 60}")
        print("RETRAINING")
        print(f"{'=' * 60}")
        from training import main as train_main
        sys.argv = ["training.py", "--data-dir", args.data_dir]
        train_main()


if __name__ == "__main__":
    main()
