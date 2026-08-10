# Model card: raw-I/Q CNNs

## Intended use

These models are for a synthetic feasibility study of six predefined Doppler-shift classes generated from stationary LoRa packet captures. They are not validated for moving vehicles, measured speed labels, real-world channel conditions, or deployment.

## Models

- `cnn_original_reproduced`: faithful reproduction of the legacy 1D CNN configuration.
- `cnn_improved`: compact PyTorch 1D CNN using normalized I/Q input, global pooling, dropout, weight decay, validation-based checkpoint selection, learning-rate scheduling, gradient clipping, and optional CUDA mixed precision.

## Input and preprocessing

Each packet is reshaped to `8192 x 2` I/Q samples. Per-packet DC removal and RMS normalization are applied. The model does not receive velocity, synthetic Doppler shift, RSS, CFO, or source/device labels as input.

## Evaluation

Splits are grouped by original frame ID before synthetic variants are created. The improved model selects its checkpoint using validation macro-F1; the final test set is evaluated only after selection. Metrics include accuracy, balanced accuracy, macro/weighted F1, per-class scores, confusion matrices, top-2 accuracy, cross-entropy, MCC, Cohen's kappa, Wilson intervals, calibration, and confidence/coverage analysis.

## Limitations

The source captures are stationary and the labels are synthetic. The clean Doppler bands may be relatively separable, and nuisance-variation testing is incomplete for newly retrained models. Softmax confidence is not deployment confidence. Real movement-labeled data are required for any real-world claim.
