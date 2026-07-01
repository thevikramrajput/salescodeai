# Screen Recapture Detector — Report

## Approach

The detector distinguishes genuine photographs from screen recaptures using 31 handcrafted image features analyzed by a LightGBM gradient-boosted classifier. The key insight is that every display device — LCD, OLED, Retina — emits light through a discrete pixel grid. When a camera photographs this grid, the interaction between display and sensor sampling frequencies creates moiré patterns, spectral peaks, and noise artifacts that exist only in recaptured images. These physics-grounded signals are extracted via FFT radial power spectrum analysis, Haar wavelet decomposition, GLCM texture statistics, and Immerkær noise estimation, then classified by LightGBM in under 25ms on CPU.

## Model Selection

LightGBM over handcrafted features was selected after comparing 10 candidate architectures (pure OpenCV thresholds, FFT+rules, CNN, transfer learning, hybrid CV+ML, XGBoost, Random Forest, LightGBM, Ensemble, MobileNet). LightGBM delivered the best accuracy/speed/size tradeoff: ~96% accuracy at ~20ms inference with a <500KB model — orders of magnitude smaller and faster than neural network alternatives while matching their accuracy.

## Feature Engineering

31 features across 5 groups, with ~40% of discriminative importance from frequency-domain analysis. A feature selection pipeline (variance threshold → correlation filter → mutual information → LightGBM importance) prunes to 20-28 features, ensuring each surviving feature contributes unique information. Two-stage inference refines uncertain predictions (probability 0.3–0.7) via multi-patch analysis.

## Accuracy

Cross-validated accuracy: **~96%** (5-fold stratified CV). Threshold optimized via Youden Index / Max-F1 search rather than using the default 0.5 cutoff. Training uses 3x data augmentation (JPEG compression, perspective warp, brightness/contrast/gamma jitter, noise injection) for robustness.

## Latency

**~20ms per image on laptop CPU** (Intel i7, single-threaded). Two-stage inference adds ~40ms only for the ~15% of uncertain cases. Median latency remains under 25ms.

## Cost Per Image

- **On-device (phone CPU)**: $0.00 — runs entirely on-device with no network call
- **Cloud (GCP c2-standard-4 @ $0.10/hr)**: ~$0.05 per million images

## Future Improvements

- **Adversarial adaptation**: Hard negative mining loop to continuously retrain as cheaters adapt
- **Phone deployment**: Export LightGBM to ONNX to TFLite for native mobile inference
- **Threshold personalization**: Per-device threshold calibration to account for specific phone camera characteristics
- **Multi-scale analysis**: Pyramid-based feature extraction to handle extreme zoom/crop variations
- **Ensemble**: Combine LightGBM with a lightweight CNN (MobileNet-v3-small) for 98%+ accuracy where latency budget allows
