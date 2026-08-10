# PyTorch GPU training report

This report contains only executed runs. Missing GPU or multi-seed results are reported as unavailable.

## DataLoader benchmark: completed

- cpu, workers=0: 46.909 samples/s; estimated epoch 895.357s.
- cpu, workers=2: 37.046 samples/s; estimated epoch 1133.731s.
- cpu, workers=4: 31.366 samples/s; estimated epoch 1339.020s.
- cpu, workers=8: 28.571 samples/s; estimated epoch 1470.044s.
- cuda, workers=0: 426.062 samples/s; estimated epoch 98.577s.
- cuda, workers=2: 133.261 samples/s; estimated epoch 315.171s.
- cuda, workers=4: 77.998 samples/s; estimated epoch 538.476s.
- cuda, workers=8: 62.443 samples/s; estimated epoch 672.614s.

## Single runs

| Run | Device | Epochs | Best epoch | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 | Top-2 | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpu_smoke_test | cuda | 3 | 3 | 0.895000 | 0.888070 | nan | nan | nan | nan |
| improved_cnn_seed_11 | cuda | 26 | 20 | 0.986667 | 0.986633 | 0.988222 | 0.988209 | 0.995000 | 0.004826 |

## Multi-seed status

- Status: completed; completed=4; blocked=0.
- accuracy: mean=0.989472, std=0.003997, median=0.990000, range=[0.984444, 0.993444].
- balanced_accuracy: mean=0.989472, std=0.003997, median=0.990000, range=[0.984444, 0.993444].
- macro_f1: mean=0.989460, std=0.003998, median=0.989987, range=[0.984431, 0.993433].
- weighted_f1: mean=0.989460, std=0.003998, median=0.989987, range=[0.984431, 0.993433].
- cross_entropy_loss: mean=0.035836, std=0.019230, median=0.032069, range=[0.019226, 0.059980].
- matthews_correlation_coefficient: mean=0.987402, std=0.004763, median=0.988022, range=[0.981418, 0.992146].
- cohen_kappa: mean=0.987367, std=0.004797, median=0.988000, range=[0.981333, 0.992133].
- training_seconds: mean=1016.662484, std=386.569902, median=1035.511462, range=[525.305177, 1470.321835].
- parameter_count: mean=145222.000000, std=0.000000, median=145222.000000, range=[145222.000000, 145222.000000].

## Excluded seed

- Seed 44: BLOCKED after 2 CUDA attempts; Two clean CUDA attempts stalled in the epoch-17 region after epoch 16. No new training history or checkpoint was written for more than seven minutes during the second attempt; both processes were terminated after bounded monitoring.
