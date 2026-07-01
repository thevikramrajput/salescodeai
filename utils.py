import os
import time
import glob
import joblib
import cv2
import numpy as np
from contextlib import contextmanager

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(PROJECT_DIR, "model")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_PATH = os.path.join(MODEL_DIR, "detector.pkl")

IMAGE_EXTENSIONS = {"*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.tiff", "*.heic"}


def load_image(path: str, size: int = 512) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    return cv2.resize(img, (size, size))


def load_image_unchanged(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    return img


def get_image_paths(directory: str) -> list:
    paths = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(directory, ext)))
        paths.extend(glob.glob(os.path.join(directory, ext.upper())))
    return sorted(set(paths))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_model(model_data: dict, path: str = None):
    if path is None:
        path = MODEL_PATH
    ensure_dir(os.path.dirname(path))
    joblib.dump(model_data, path, compress=3)


def load_model(path: str = None) -> dict:
    if path is None:
        path = MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run training.py first."
        )
    return joblib.load(path)


@contextmanager
def timer(label: str = ""):
    start = time.perf_counter()
    yield
    elapsed = (time.perf_counter() - start) * 1000
    if label:
        print(f"{label}: {elapsed:.1f} ms")
