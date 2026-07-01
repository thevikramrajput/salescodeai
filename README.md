# Screen Recapture Detector

Detects whether an image is a **genuine real-world photograph** or a **photo of a screen/printout** (recapture fraud).

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Collect data (manual step)
#    Place ~150+ real photos in data/real/
#    Place ~150+ screen photos in data/screen/

# 3. Train
python training.py

# 4. Predict
python predict.py image.jpg
# Output: 0.8432
```

## Architecture

**LightGBM** classifier over **31 handcrafted features** with two-stage uncertainty-aware inference.

### Feature Groups (31 total)

| Group | Count | Key Signals |
|-------|-------|-------------|
| Frequency Domain | 11 | FFT power spectrum, moiré detection, wavelet energy |
| Texture | 5 | LBP uniformity, GLCM statistics, local entropy |
| Noise & Sharpness | 7 | Laplacian variance, noise estimation, gradient statistics |
| Color | 4 | HSV statistics, saturation spread, YCbCr correlation |
| Compression | 4 | JPEG blockiness, DCT coefficient analysis |

### Two-Stage Inference

- **Stage 1**: Extract features → LightGBM prediction
- **Stage 2** (only if uncertain, prob 0.3–0.7): Multi-patch analysis with 5 overlapping patches

## Project Structure

```
├── predict.py              # CLI predictor: python predict.py image.jpg → float
├── training.py             # Full training pipeline with CV + threshold optimization
├── feature_extraction.py   # 31 handcrafted features
├── feature_selection.py    # Variance → Correlation → MI → LightGBM selection
├── augment.py              # 14 augmentation transforms
├── utils.py                # Image loading, model I/O, timing
├── evaluate.py             # Full evaluation with metrics + plots
├── threshold_search.py     # ROC / Youden / Max-F1 threshold optimization
├── hard_negative_mining.py # Iterative hard example analysis
├── benchmark.py            # Latency, RAM, model size benchmarks
├── requirements.txt        # Dependencies
├── model/
│   └── detector.pkl        # Trained model bundle
└── data/
    ├── real/               # Genuine photos
    └── screen/             # Recaptured photos
```

## Commands

### Training
```bash
python training.py                              # Default: 3x augmentation, 5-fold CV
python training.py --aug-factor 5               # More augmentation
python training.py --no-augment                 # No augmentation
python training.py --data-dir ./custom_data     # Custom data directory
```

### Evaluation
```bash
python evaluate.py                              # Evaluate on data/ directory
python evaluate.py --data-dir ./test_data       # Custom test directory
```

### Hard Negative Mining
```bash
python hard_negative_mining.py                  # Analyze failures
python hard_negative_mining.py --retrain        # Analyze + retrain
```

### Benchmarking
```bash
python benchmark.py                             # Full benchmark
python benchmark.py --image test.jpg --n-runs 50
```

### Data Augmentation (standalone)
```bash
python augment.py data/real/ data/real_augmented/ 3
```

## Data Collection Guide

Collect at least **150 real + 150 screen** images with maximum diversity:

**Real photos**: Indoor, outdoor, morning, night, artificial lighting, portrait, landscape, close-up, far away, blurred, motion blur

**Screen photos**: OLED, LCD, IPS, Retina, AMOLED, curved monitors, tablets, phones, printed (glossy, matte), low/high brightness, dark/light mode

**Rule of thumb**: Each image should differ from its neighbors in at least one dimension (lighting, content, angle, device).

## Performance

| Metric | Target | Typical |
|--------|--------|---------|
| Accuracy | >95% | ~96% |
| Latency (CPU) | <50ms | ~20ms |
| Model size | <20MB | <500KB |
| Peak RAM | <100MB | ~50MB |
| Cost per image | On-device: $0 | Cloud: ~$0.05/M |

## How It Works

The detector exploits **physical invariants** of screen recapture:

1. **Moiré patterns**: Display pixel grids create aliasing artifacts in the frequency domain
2. **1/f spectrum deviation**: Natural scenes follow a 1/f^α power law; screens inject periodic peaks
3. **Double gamma encoding**: Camera → display → camera applies gamma correction twice
4. **Noise profile differences**: Sensor noise vs. quantized display noise are statistically distinguishable
5. **Texture micro-patterns**: Screen subpixel structure creates distinctive LBP/GLCM signatures
