# Experiments

## Configurations

- `configs/original_bands.json`: primary six-class synthetic feasibility study.
- `configs/close_bands.json`: closer, non-overlapping bands for a more difficult sensitivity study.
- `configs/overlap_bands.json`: overlapping bands for ambiguity analysis.
- `configs/improved_cnn.json`: PyTorch improved-CNN training and CUDA settings, including a 40-epoch maximum.

## Models and baselines

The source implements the reproduced CNN, improved CNN, phase-slope and FFT frequency estimators, handcrafted features with SVM, ridge Doppler regression, a compact spectrogram model, robustness perturbations, calibration, paired model comparison, and publication-report generation.

## Statistical protocol

1. Audit the HDF5 source and generated metadata.
2. Split unique original frame IDs deterministically.
3. Generate/select synthetic variants only after the grouped split.
4. Assert that no frame ID crosses train, validation, and test.
5. Fit preprocessing, baselines, and calibration only on training/validation data as appropriate.
6. Select neural checkpoints on validation data.
7. Evaluate the untouched synthetic test set explicitly and once per seed.

Accuracy on the fixed test set uses a Wilson 95% interval. Across-seed summaries report descriptive mean, sample SD, median, range, and a normal-approximation 95% interval. Paired classification comparisons use exact McNemar tests with Holm correction; bootstrap paired metric-difference utilities are available in the source.

## Completion status

Completed: source audit, leakage-safe manifests/caches, validation checks, signal baselines, handcrafted SVM, ridge regression, legacy robustness sweep, calibration, PyTorch/CUDA seed-11 evaluation, and four completed PyTorch seeds.

Incomplete or blocked: seed 44 CUDA training stalled twice; the full five-seed headline was therefore not completed; the spectrogram CNN and newly retrained TensorFlow CNN matrix were blocked or incomplete; full close/overlap-band and newly retrained robustness matrices were not completed. See `presentation/results/execution_status.md` for the exact executed status.
