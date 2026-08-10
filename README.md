# LoRa Doppler Speed Classifier

This repository is a reproducible synthetic feasibility study for classifying six predefined Doppler-shift classes from stationary LoRa I/Q packet captures.

## Scientific scope

The source captures are stationary and do not contain experimentally measured vehicle-speed labels. The target classes are generated synthetically by applying controlled complex phase rotations to the original packets. Therefore, the results demonstrate synthetic Doppler-class separability only; they do not demonstrate real vehicle-speed classification, real-channel robustness, or deployment readiness.

The primary defensible claim is:

> A 1D CNN classified six predefined synthetic Doppler-shift classes applied to stationary LoRa I/Q packets under a frame-disjoint synthetic evaluation protocol.

## Clean repository layout

```text
configs/                 JSON experiment configurations
src/rigorous_study/      reusable data, signal, model, metric, and reporting code
scripts/                 audit, manifest, cache, training, evaluation, baseline, and report entry points
tests/                   automated leakage, signal, metric, and model tests
presentation/            concise paper/presentation artifacts and executed results
DATASET_CARD.md          source-data meaning and limitations
MODEL_CARD.md            model scope, inputs, and limitations
EXPERIMENTS.md           experiment matrix and statistical conventions
REPRODUCIBILITY.md       environment and exact reproduction commands
FUTURE_REAL_DATA_SCHEMA.md  schema for future movement-labeled captures
requirements.txt         pinned/compatible Python dependencies
```

Raw HDF5 data, generated CSVs, NumPy caches, virtual environments, and temporary files are intentionally excluded from the repository. The original implementation and large local artifacts were preserved in a dated sibling archive during cleanup.

## Data format

The expected source file is `Dataset_Original.h5` with the following datasets:

```text
/data   (10000, 16384)  interleaved I0,Q0,I1,Q1,... float values
/CFO    (1, 10000)      source carrier-frequency-offset metadata
/RSS    (1, 10000)      received-signal-strength metadata
/label  (1, 10000)      source/device labels, not speed labels
```

Each row contains 8,192 complex samples. The model input is an 8,192 x 2 tensor containing I and Q channels after per-packet DC removal and RMS normalization. No test-set normalization statistics are fitted.

## Leakage-safe protocol

Unique original frame IDs are split before synthetic class variants are generated:

- 70% train, 15% validation, 15% final test;
- deterministic grouped splitting with configurable seeds;
- all six variants derived from one original frame remain in one split;
- validation selects checkpoints and the final test split is protected from training/model selection;
- manifests are written in CSV and JSON formats with frame, device, split, class, shift, and seed metadata;
- assertions fail if a frame ID crosses split boundaries.

## Main commands

Run these from the repository root. The source HDF5 and generated class data must be supplied locally because they are not committed.

```powershell
python -m pytest -q tests
python scripts/audit_dataset.py --config configs/original_bands.json
python scripts/build_manifests.py --config configs/original_bands.json
python scripts/build_cache.py --config configs/original_bands.json
python scripts/validate_dataset.py --config configs/original_bands.json --manifest outputs/experiments/original_bands/manifests/synthetic_manifest.csv --cache-dir outputs/experiments/original_bands/cache
```

Run the PyTorch/CUDA improved CNN:

```powershell
python scripts/train_pytorch.py --config configs/improved_cnn.json --seed 11 --device auto --run-name improved_cnn_seed_11
python scripts/evaluate_pytorch.py --config configs/improved_cnn.json --checkpoint outputs/gpu_training/improved_cnn_seed_11/best_model.pt --split test --allow-test-evaluation --device auto
python scripts/run_multiseed_pytorch.py --config configs/improved_cnn.json --device auto --seeds 11 22 33 44 55
```

Run the implemented baselines and optional studies:

```powershell
python scripts/run_baselines.py --config configs/original_bands.json --manifest outputs/experiments/original_bands/manifests/synthetic_manifest.csv --cache-dir outputs/experiments/original_bands/cache
python scripts/run_regression.py --config configs/original_bands.json --manifest outputs/experiments/original_bands/manifests/synthetic_manifest.csv --cache-dir outputs/experiments/original_bands/cache --features-dir outputs/experiments/original_bands/baselines_with_deps
python scripts/run_robustness.py --config configs/original_bands.json --run-dir outputs/experiments/original_bands/runs/cnn_improved_seed_11
python scripts/generate_report.py --config configs/original_bands.json
```

Use `--help` on any script for the complete interface. Generated artifacts go under `outputs/` and are intentionally ignored by Git; source code and configurations remain versioned.

## Executed results kept for presentation

See [`presentation/README.md`](presentation/README.md) for the exact completed/blocked status and the compact result bundle. The executed CUDA study reported:

- seed-11 untouched-test accuracy: 0.988222, macro-F1: 0.988209;
- four completed seeds (11, 22, 33, 55): accuracy mean 0.989472, SD 0.003997; macro-F1 mean 0.989460, SD 0.003998;
- seed 44 was attempted twice and stalled during training, so it was excluded rather than imputed;
- the RBF-SVM baseline achieved accuracy 0.670000 on the same grouped test set;
- signal-processing baselines and spectrogram/full robustness studies are documented without overstating incomplete results.

These numbers are synthetic-study results, not real-world speed measurements.

## Research limitations

The source data are stationary. Synthetic Doppler shifts may be easier than real motion and do not reproduce measured geometry, oscillator drift, multipath, fading, timing error, or capture-session variation. Real movement-labeled captures and completed multi-seed/robustness comparisons remain necessary before making real-world speed-classification or deployment claims.
