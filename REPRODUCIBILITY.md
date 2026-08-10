# Reproducibility

## Environment

Install the compatible dependencies with:

```powershell
python -m pip install -r requirements.txt
```

For the executed GPU study, PyTorch 2.12.1+cu130 ran with CUDA 13.0 on an NVIDIA GeForce RTX 5060 Laptop GPU. Exact run metadata, package versions, hardware, configuration, checkpoint, runtime, and metrics are written per run.

## Reproduction order

```powershell
python -m pytest -q tests
python scripts/audit_dataset.py --config configs/original_bands.json
python scripts/build_manifests.py --config configs/original_bands.json
python scripts/build_cache.py --config configs/original_bands.json
python scripts/validate_dataset.py --config configs/original_bands.json --manifest outputs/experiments/original_bands/manifests/synthetic_manifest.csv --cache-dir outputs/experiments/original_bands/cache
python scripts/run_baselines.py --config configs/original_bands.json --manifest outputs/experiments/original_bands/manifests/synthetic_manifest.csv --cache-dir outputs/experiments/original_bands/cache
python scripts/train_pytorch.py --config configs/improved_cnn.json --seed 11 --device auto --run-name improved_cnn_seed_11
python scripts/evaluate_pytorch.py --config configs/improved_cnn.json --checkpoint outputs/gpu_training/improved_cnn_seed_11/best_model.pt --split test --allow-test-evaluation --device auto
python scripts/run_multiseed_pytorch.py --config configs/improved_cnn.json --device auto --seeds 11 22 33 44 55
python scripts/generate_gpu_report.py --root outputs/gpu_training
```

The first four commands establish the source audit, frame-disjoint manifests, normalized caches, and leakage checks. Training and checkpoint selection use only train/validation data. The final test cache is not used until explicit evaluation.

## Reproducibility conventions

- Default grouped split: 70%/15%/15% unique original frames.
- Default seeds: 11, 22, 33, 44, 55.
- Improved CNN maximum epochs: 40; early stopping can terminate earlier.
- Across-seed summaries use mean, sample SD, median, minimum, maximum, and a descriptive normal-approximation 95% interval.
- Fixed-test accuracy also uses a Wilson binomial interval.
- Paired comparisons use the same test rows; baseline comparisons include exact McNemar tests with Holm adjustment.
- Blocked or failed runs are recorded explicitly and are never replaced by fabricated values.

## Data and generated artifacts

`Dataset_Original.h5`, generated class CSVs, NumPy caches, virtual environments, and `outputs/` run directories are not versioned. Supply the source file locally and regenerate them using the commands above. The compact executed results required for review are under `presentation/`.
