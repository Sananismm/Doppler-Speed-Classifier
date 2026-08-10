# Presentation and paper bundle

This folder contains the compact, executed artifacts retained for presentation and research-paper review. It is intentionally separate from regenerable `outputs/` run directories.

## Main files

- `experimental_results.md` and `experimental_results.tex`: scientifically scoped results section.
- `gpu_training_report.md`: CUDA benchmark, single-run metrics, multi-seed summary, and failed-seed record.
- `results/`: machine-readable audit, baseline, regression, robustness, calibration, and per-seed outputs.
- `figures/`: current PyTorch training, confusion-matrix, calibration, confidence, and multi-seed figures in PNG/PDF form.

## Headline executed result

The improved CNN achieved 0.988222 test accuracy and 0.988209 macro-F1 on the seed-11 untouched grouped synthetic test set. Four completed seeds (11, 22, 33, 55) achieved mean accuracy 0.989472 (SD 0.003997) and mean macro-F1 0.989460 (SD 0.003998). Seed 44 stalled twice during CUDA training and was excluded without imputation.

The result supports synthetic Doppler-class separability only. It does not support real vehicle-speed classification, deployment readiness, or superiority over conventional methods. The source captures are stationary and the labels are synthetically generated.

## What was not completed

The full five-seed headline was not completed because seed 44 stalled twice. The full spectrogram CNN, close/overlap-band matrix, and newly retrained CNN robustness matrix remain incomplete or blocked. These limitations are preserved in `results/execution_status.md`.
