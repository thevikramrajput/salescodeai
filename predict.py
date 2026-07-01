"""
Screen recapture detector — single-image inference.

Usage:
    python predict.py some_image.jpg
Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)
"""

import sys
import os
import warnings
import numpy as np

warnings.filterwarnings("ignore")

_MODEL_CACHE = {}


def _get_model_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


def _load_model():
    if "data" in _MODEL_CACHE:
        return _MODEL_CACHE["data"]

    import joblib
    model_path = os.path.join(_get_model_dir(), "detector.pkl")
    if not os.path.exists(model_path):
        print("Error: Model not found. Run training.py first.", file=sys.stderr)
        sys.exit(1)

    data = joblib.load(model_path)
    _MODEL_CACHE["data"] = data
    return data


def _extract_and_predict(image, model_data):
    from feature_extraction import extract_all_features, FEATURE_NAMES

    model = model_data["model"]
    selected_indices = model_data["selected_indices"]

    features = extract_all_features(image)
    fv = np.array([[features[f] for f in FEATURE_NAMES]])

    nan_mask = np.isnan(fv) | np.isinf(fv)
    if nan_mask.any():
        fv[nan_mask] = 0.0

    fv_selected = fv[:, selected_indices]
    prob = float(model.predict_proba(fv_selected)[:, 1][0])
    return prob


def _refine_prediction(image_path, model_data):
    """Multi-patch analysis for uncertain predictions."""
    import cv2
    img = cv2.imread(image_path)
    if img is None:
        return 0.5

    img = cv2.resize(img, (512, 512))

    patches = [
        img[0:256, 0:256],
        img[0:256, 256:512],
        img[256:512, 0:256],
        img[256:512, 256:512],
        img[128:384, 128:384],
    ]

    probs = []
    for patch in patches:
        try:
            p = _extract_and_predict(patch, model_data)
            probs.append(p)
        except Exception:
            continue

    if not probs:
        return 0.5

    weights = [1.0, 1.0, 1.0, 1.0, 2.0][:len(probs)]
    return float(np.average(probs, weights=weights))


def predict(image_path: str) -> float:
    model_data = _load_model()
    prob = _extract_and_predict(image_path, model_data)

    if 0.3 < prob < 0.7:
        prob = _refine_prediction(image_path, model_data)

    return round(prob, 4)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        sys.exit(1)
    print(predict(sys.argv[1]))
