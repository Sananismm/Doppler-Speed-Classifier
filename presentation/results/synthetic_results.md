# Synthetic Doppler feasibility study: original_bands

## Scientific scope

The source captures are stationary and do not include experimentally measured vehicle speeds. Synthetic labels are created by applying controlled complex phase rotations. Results therefore measure synthetic Doppler-class separability only; they are not real-world speed measurements.

## Protocol

- Classes: stationary, very_low, low, medium, high, very_high.
- Split: 70%/15%/15% by unique original frame ID.
- All variants of one original frame are assigned to one split; leakage assertions are mandatory.
- Model selection uses validation data only; final test data is untouched until evaluation.

## Results status

- Leakage-safe cache validation passed: 10000 unique original frames; split counts train=42000, validation=9000, test=9000.
- Multi-seed CNN headline result: not completed; the runner is implemented, but five full retraining/testing seeds were not completed within the available CPU run budget.
- Legacy checkpoint on the untouched legacy reserved synthetic test: accuracy=1.000000, macro-F1=1.000000, n=9000. This is a legacy contiguous-split evaluation, not a replacement for new grouped multi-seed retraining.
- Improved-CNN smoke run (one epoch, seed 11, full grouped cache): accuracy=0.794333, Wilson 95% CI=[0.785858, 0.802557]. This is not a converged or multi-seed result.

| Baseline | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| phase_slope | 0.166667 | 0.166667 | 0.047619 |
| fft_peak | 0.166667 | 0.166667 | 0.047619 |
| handcrafted_nearest_centroid | 0.201000 | 0.201000 | 0.167624 |
| svm_rbf | 0.670000 | 0.670000 | 0.663684 |

Baseline source: `outputs\experiments\original_bands\baselines_with_deps\baseline_metrics.json`; the SVM result uses the documented 5,000-row training subset.
- Ridge Doppler regression: MAE=28.579 Hz, RMSE=40.627 Hz, R2=0.229212; class accuracy after binning=0.230111.
- Robustness (legacy CNN, balanced 510-packet synthetic subset): AWGN accuracy was 0.4098 at 0 dB and 0.8961 at 5 dB; independent +100 Hz CFO yielded 0.0353; random phase yielded 0.3275.

## Interpretation

A high score on the original separated bands would show that the pipeline can learn the controlled synthetic transformations. The legacy reserved-test score is consistent with synthetic separability, but the robustness results show shortcut sensitivity to nuisance transformations. It does not establish robustness to real channel effects, real oscillator offsets, motion geometry, or measured speed labels.

## Blocked and future experiments

TensorFlow, scikit-learn, SciPy, matplotlib, and h5py are optional dependencies recorded by the runners. If absent, the corresponding neural, SVM, spectrogram, rendering, or HDF5 checks must be reported as blocked rather than replaced with fabricated numbers.

Real movement-labeled validation remains future work.
