"""Data augmentation for screen recapture detection training."""

import cv2
import numpy as np
import random
import os
from utils import get_image_paths, ensure_dir


def jpeg_compress(img: np.ndarray, quality: int = None) -> np.ndarray:
    if quality is None:
        quality = random.randint(30, 95)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def whatsapp_compress(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    max_dim = 1600
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return jpeg_compress(img, quality=random.randint(65, 80))


def instagram_compress(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    max_dim = 1080
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return jpeg_compress(img, quality=random.randint(70, 85))


def perspective_warp(img: np.ndarray, strength: float = 0.05) -> np.ndarray:
    h, w = img.shape[:2]
    offset = int(min(h, w) * strength)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [random.randint(0, offset), random.randint(0, offset)],
        [w - random.randint(0, offset), random.randint(0, offset)],
        [w - random.randint(0, offset), h - random.randint(0, offset)],
        [random.randint(0, offset), h - random.randint(0, offset)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def random_crop(img: np.ndarray, ratio: float = None) -> np.ndarray:
    if ratio is None:
        ratio = random.uniform(0.7, 0.95)
    h, w = img.shape[:2]
    new_h, new_w = int(h * ratio), int(w * ratio)
    y = random.randint(0, h - new_h)
    x = random.randint(0, w - new_w)
    return img[y:y + new_h, x:x + new_w]


def gaussian_blur(img: np.ndarray, ksize: int = None) -> np.ndarray:
    if ksize is None:
        ksize = random.choice([3, 5, 7])
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def motion_blur(img: np.ndarray, size: int = None) -> np.ndarray:
    if size is None:
        size = random.randint(5, 15)
    kernel = np.zeros((size, size))
    kernel[size // 2, :] = 1.0 / size
    angle = random.uniform(0, 180)
    center = (size / 2, size / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (size, size))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def adjust_brightness(img: np.ndarray, factor: float = None) -> np.ndarray:
    if factor is None:
        factor = random.uniform(0.5, 1.5)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def adjust_contrast(img: np.ndarray, factor: float = None) -> np.ndarray:
    if factor is None:
        factor = random.uniform(0.5, 1.5)
    mean = img.mean()
    return np.clip(mean + (img.astype(np.float32) - mean) * factor, 0, 255).astype(np.uint8)


def adjust_gamma(img: np.ndarray, gamma: float = None) -> np.ndarray:
    if gamma is None:
        gamma = random.uniform(0.5, 2.0)
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table)


def random_rotation(img: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    angle = random.uniform(-max_angle, max_angle)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def random_scale(img: np.ndarray, low: float = 0.8, high: float = 1.2) -> np.ndarray:
    scale = random.uniform(low, high)
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))


def add_noise(img: np.ndarray, sigma: float = None) -> np.ndarray:
    if sigma is None:
        sigma = random.uniform(5, 25)
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def sharpen(img: np.ndarray, strength: float = None) -> np.ndarray:
    if strength is None:
        strength = random.uniform(0.3, 1.5)
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(
        img.astype(np.float32) + strength * (img.astype(np.float32) - blurred.astype(np.float32)),
        0, 255
    ).astype(np.uint8)


ALL_AUGMENTATIONS = [
    jpeg_compress, whatsapp_compress, instagram_compress,
    perspective_warp, random_crop, gaussian_blur, motion_blur,
    adjust_brightness, adjust_contrast, adjust_gamma,
    random_rotation, random_scale, add_noise, sharpen,
]


def random_augment(img: np.ndarray, n_transforms: int = 3) -> np.ndarray:
    """Apply n_transforms random augmentations sequentially."""
    result = img.copy()
    transforms = random.sample(ALL_AUGMENTATIONS, min(n_transforms, len(ALL_AUGMENTATIONS)))
    for t in transforms:
        try:
            result = t(result)
            if result is None or result.size == 0:
                return img.copy()
        except Exception:
            continue
    return result


def augment_dataset(data_dir: str, output_dir: str, factor: int = 3):
    """Augment all images in data_dir, saving factor copies per image to output_dir."""
    ensure_dir(output_dir)
    paths = get_image_paths(data_dir)
    print(f"Augmenting {len(paths)} images with factor {factor}x")

    for path in paths:
        img = cv2.imread(path)
        if img is None:
            continue

        base = os.path.splitext(os.path.basename(path))[0]

        for i in range(factor):
            aug = random_augment(img)
            out_path = os.path.join(output_dir, f"{base}_aug{i}.jpg")
            cv2.imwrite(out_path, aug, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"Augmented images saved to {output_dir}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python augment.py <input_dir> <output_dir> [factor]")
        sys.exit(1)
    factor = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    augment_dataset(sys.argv[1], sys.argv[2], factor)
