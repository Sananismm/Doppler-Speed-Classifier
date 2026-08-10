# Execution status

## Completed

- Source HDF5 audit, generated-metadata audit, and dry-run split-before-synthesis validation.
- Leakage-safe grouped manifests and caches for 70/15/15 train/validation/test splits.
- Dataset validation and automated leakage tests.
- Signal-processing baselines, handcrafted nearest-centroid baseline, and the documented 5,000-row-training-subset RBF SVM baseline.
- Ridge Doppler regression and class conversion.
- Legacy checkpoint evaluation on the untouched legacy reserved synthetic test set.
- Balanced synthetic robustness sweeps for the legacy CNN and the strongest available classical baseline.
- Spectrogram CNN smoke test on a balanced 510-example subset.
- Calibration and validation-only temperature scaling for the legacy checkpoint.

## Not completed

- A clean five-seed retraining/evaluation of both CNN configurations on the new random grouped protocol.
- Full spectrogram training and the full close/overlap-band experiment matrix.
- Full robustness comparison across newly retrained original and improved CNNs.
- Continuous-Doppler regression across multiple seeds.

## Exact reason

The repository initially had no TensorFlow, h5py, scikit-learn, SciPy, or matplotlib runtime. These dependencies were subsequently installed in the workspace-local `.runtime_pkgs` environment and the dependency-sensitive checks were rerun where feasible. The remaining CNN multi-seed and full experiment matrix were not completed because full 8,192-sample CPU retraining on 42,000 cached training examples exceeded the available execution budget. No missing result is replaced with an estimate.

The one-epoch improved-CNN smoke command eventually produced a checkpoint after approximately 977 seconds of CPU training and was evaluated on the grouped test cache. It achieved 0.794333 accuracy (Wilson 95% CI [0.785858, 0.802557]) after one epoch. This is explicitly smoke-scale evidence and is excluded from headline model claims.
