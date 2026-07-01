"""
31 handcrafted features for screen recapture detection.

Groups:
  Frequency Domain (11): FFT bands, spectral entropy, moiré, wavelets
  Texture (5):           LBP uniformity, GLCM, local entropy
  Noise & Sharpness (7): Laplacian, noise estimate, gradients, edges
  Color (4):             HSV stats, saturation spread, YCbCr correlation
  Compression (4):       JPEG blockiness, DCT statistics
"""

import cv2
import numpy as np
from scipy import stats as scipy_stats
from scipy.signal import find_peaks
import pywt
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

IMG_SIZE = 512
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_LEVELS = 64
LBP_RADIUS = 1
LBP_POINTS = 8
ENTROPY_BLOCK = 32

FEATURE_NAMES = [
    "fft_band_low", "fft_band_midlow", "fft_band_midhigh", "fft_band_high",
    "hf_energy_ratio", "spectral_entropy", "peak_periodicity", "hv_peak_ratio",
    "wavelet_energy_l1", "wavelet_energy_l2", "wavelet_energy_l3",
    "lbp_uniformity",
    "glcm_contrast", "glcm_correlation", "glcm_energy",
    "local_entropy_mean",
    "laplacian_var", "noise_var", "grad_mean", "grad_kurtosis",
    "tenengrad", "modified_laplacian", "edge_density",
    "hsv_sat_std", "hsv_val_std", "sat_spread", "ycbcr_corr",
    "jpeg_blockiness", "dct_energy", "dct_kurtosis", "dct_hf_ratio",
]


def extract_all_features(image) -> dict:
    """Extract all 31 features from an image (path or BGR array)."""
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise ValueError(f"Cannot load image: {image}")
    else:
        img = image.copy()

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    features = {}
    features.update(_frequency_features(gray))
    features.update(_texture_features(gray))
    features.update(_noise_sharpness_features(gray))
    features.update(_color_features(img))
    features.update(_compression_features(gray))
    return features


def extract_features_array(image, feature_names: list = None) -> np.ndarray:
    """Extract features as a 1D numpy array in consistent order."""
    features = extract_all_features(image)
    if feature_names is None:
        feature_names = FEATURE_NAMES
    return np.array([features.get(f, 0.0) for f in feature_names])


# ── Frequency Domain (11 features) ──────────────────────────────────────────

def _frequency_features(gray: np.ndarray) -> dict:
    h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    windowed = gray * window

    f_shift = np.fft.fftshift(np.fft.fft2(windowed))
    magnitude = np.abs(f_shift) + 1e-10

    cy, cx = h // 2, w // 2
    max_r = min(cy, cx)

    y_coords, x_coords = np.ogrid[:h, :w]
    r_map = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2).astype(np.int32)
    r_map = np.clip(r_map, 0, max_r - 1)

    power = magnitude ** 2
    r_flat = r_map.ravel()
    p_flat = power.ravel()
    radial_sum = np.bincount(r_flat, weights=p_flat, minlength=max_r)
    radial_count = np.bincount(r_flat, minlength=max_r)
    radial_count[radial_count == 0] = 1
    radial_power = radial_sum / radial_count

    total = radial_power.sum() + 1e-10
    q = max_r // 4

    features = {
        "fft_band_low": radial_power[:q].sum() / total,
        "fft_band_midlow": radial_power[q:2*q].sum() / total,
        "fft_band_midhigh": radial_power[2*q:3*q].sum() / total,
        "fft_band_high": radial_power[3*q:].sum() / total,
        "hf_energy_ratio": radial_power[max_r//2:].sum() / total,
    }

    p_norm = radial_power / total
    p_norm = p_norm[p_norm > 0]
    features["spectral_entropy"] = float(-np.sum(p_norm * np.log2(p_norm + 1e-15)))

    if len(radial_power) > 10:
        log_freq = np.log(np.arange(1, len(radial_power)) + 1e-10)
        log_pow = np.log(radial_power[1:] + 1e-10)
        coeffs = np.polyfit(log_freq, log_pow, 1)
        residuals = log_pow - np.polyval(coeffs, log_freq)
        std_r = np.std(residuals) + 1e-10
        peaks, _ = find_peaks(residuals, height=std_r * 2.0)
        features["peak_periodicity"] = len(peaks) / len(residuals)
    else:
        features["peak_periodicity"] = 0.0

    h_energy = np.sum(magnitude[cy, cx+1:] ** 2)
    v_energy = np.sum(magnitude[cy+1:, cx] ** 2)
    features["hv_peak_ratio"] = h_energy / (v_energy + 1e-10)

    try:
        coeffs_w = pywt.wavedec2(gray, "haar", level=3)
        for level in range(1, 4):
            detail = coeffs_w[level]
            energy = sum(float(np.sum(d ** 2)) for d in detail)
            features[f"wavelet_energy_l{level}"] = energy
    except Exception:
        for level in range(1, 4):
            features[f"wavelet_energy_l{level}"] = 0.0

    return features


# ── Texture (5 features) ────────────────────────────────────────────────────

def _texture_features(gray: np.ndarray) -> dict:
    gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)

    lbp = local_binary_pattern(gray_uint8, LBP_POINTS, LBP_RADIUS, method="uniform")
    n_bins = LBP_POINTS + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    uniformity = float(hist[:-1].sum())

    quantized = (gray_uint8 // (256 // GLCM_LEVELS)).astype(np.uint8)
    glcm = graycomatrix(
        quantized, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
        levels=GLCM_LEVELS, symmetric=True, normed=True
    )
    contrast = float(graycoprops(glcm, "contrast").mean())
    correlation = float(graycoprops(glcm, "correlation").mean())
    energy = float(graycoprops(glcm, "energy").mean())

    h, w = gray_uint8.shape
    entropies = []
    bs = ENTROPY_BLOCK
    for i in range(0, h - bs + 1, bs):
        for j in range(0, w - bs + 1, bs):
            block = gray_uint8[i:i+bs, j:j+bs]
            hist_b = cv2.calcHist([block], [0], None, [256], [0, 256]).flatten()
            hist_b = hist_b[hist_b > 0]
            p = hist_b / hist_b.sum()
            entropies.append(float(-np.sum(p * np.log2(p))))
    local_ent_mean = float(np.mean(entropies)) if entropies else 0.0

    return {
        "lbp_uniformity": uniformity,
        "glcm_contrast": contrast,
        "glcm_correlation": correlation,
        "glcm_energy": energy,
        "local_entropy_mean": local_ent_mean,
    }


# ── Noise & Sharpness (7 features) ──────────────────────────────────────────

def _noise_sharpness_features(gray: np.ndarray) -> dict:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_var = float(np.var(lap))

    noise_kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray, cv2.CV_64F, noise_kernel)
    h, w = gray.shape
    denom = 6.0 * (h - 2) * (w - 2)
    noise_var = float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / denom) if denom > 0 else 0.0

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    grad_mean = float(np.mean(grad_mag))
    grad_flat = grad_mag.ravel()
    grad_kurtosis = float(scipy_stats.kurtosis(grad_flat, fisher=True))

    tenengrad = float(np.mean(gx ** 2 + gy ** 2))

    lxx = cv2.filter2D(gray, cv2.CV_64F, np.array([[1.0, -2.0, 1.0]]))
    lyy = cv2.filter2D(gray, cv2.CV_64F, np.array([[1.0], [-2.0], [1.0]]))
    mod_lap = float(np.mean(np.abs(lxx) + np.abs(lyy)))

    edges = cv2.Canny(np.clip(gray, 0, 255).astype(np.uint8), 100, 200)
    edge_density = float(np.sum(edges > 0) / edges.size)

    return {
        "laplacian_var": laplacian_var,
        "noise_var": noise_var,
        "grad_mean": grad_mean,
        "grad_kurtosis": grad_kurtosis,
        "tenengrad": tenengrad,
        "modified_laplacian": mod_lap,
        "edge_density": edge_density,
    }


# ── Color (4 features) ──────────────────────────────────────────────────────

def _color_features(img_bgr: np.ndarray) -> dict:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    sat_std = float(np.std(sat))
    val_std = float(np.std(val))
    sat_spread = float(np.percentile(sat, 95) - np.percentile(sat, 5))

    ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float64)
    cb = ycbcr[:, :, 1].ravel()
    cr = ycbcr[:, :, 2].ravel()
    if np.std(cb) > 1e-6 and np.std(cr) > 1e-6:
        corr = float(np.corrcoef(cb, cr)[0, 1])
    else:
        corr = 0.0

    return {
        "hsv_sat_std": sat_std,
        "hsv_val_std": val_std,
        "sat_spread": sat_spread,
        "ycbcr_corr": corr,
    }


# ── Compression (4 features) ────────────────────────────────────────────────

def _compression_features(gray: np.ndarray) -> dict:
    gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)
    h, w = gray_uint8.shape

    cols_b = min(gray[:, 7::8].shape[1], gray[:, 8::8].shape[1])
    rows_b = min(gray[7::8, :].shape[0], gray[8::8, :].shape[0])
    h_boundary = np.abs(gray[:, 7::8][:, :cols_b] - gray[:, 8::8][:, :cols_b])
    v_boundary = np.abs(gray[7::8, :][:rows_b, :] - gray[8::8, :][:rows_b, :])
    h_all = np.abs(np.diff(gray, axis=1))
    v_all = np.abs(np.diff(gray, axis=0))
    denom = h_all.mean() + v_all.mean() + 1e-10
    blockiness = float((h_boundary.mean() + v_boundary.mean()) / denom)

    h8, w8 = (h // 8) * 8, (w // 8) * 8
    cropped = gray[:h8, :w8].astype(np.float64)

    blocks_h = h8 // 8
    blocks_w = w8 // 8
    reshaped = cropped.reshape(blocks_h, 8, blocks_w, 8).transpose(0, 2, 1, 3)
    reshaped = reshaped.reshape(-1, 8, 8)

    all_coeffs = np.zeros((reshaped.shape[0], 64), dtype=np.float64)
    for idx in range(reshaped.shape[0]):
        all_coeffs[idx] = cv2.dct(reshaped[idx]).ravel()

    ac = all_coeffs[:, 1:]
    dct_energy = float(np.mean(all_coeffs ** 2))
    dct_kurt = float(scipy_stats.kurtosis(ac.ravel(), fisher=True))

    total_e = np.mean(all_coeffs ** 2, axis=0)
    total_sum = total_e.sum() + 1e-10
    hf_ratio = float(total_e[32:].sum() / total_sum)

    return {
        "jpeg_blockiness": blockiness,
        "dct_energy": dct_energy,
        "dct_kurtosis": dct_kurt,
        "dct_hf_ratio": hf_ratio,
    }
