# Experimental results: improved CNN GPU study

## Protocol

The source data consist of stationary LoRa captures. Six Doppler-shift classes were generated synthetically from the existing frame-grouped cache. The cache contains 7,000/1,500/1,500 unique original frames in train/validation/test, producing 42,000/9,000/9,000 synthetic examples. All synthetic variants derived from an original frame remain in one split. The PyTorch improved 1D CNN has 145,222 trainable parameters.

The model was trained from scratch with AdamW, a maximum of 40 epochs, validation macro-F1 checkpoint selection, ReduceLROnPlateau, early stopping patience 6, minimum improvement 0.001, gradient clipping, deterministic seeds, CUDA AMP, and no test access during training.

## GPU verification

The executed environment was PyTorch 2.12.1+cu130 using CUDA 13.0 on an NVIDIA GeForce RTX 5060 Laptop GPU with 7.96 GiB reported memory. CUDA and AMP were active during training. In the identical three-batch benchmark with workers=0, CUDA processed 426.062 samples/s versus 46.909 samples/s on CPU, an observed speedup of 9.083x. The estimated full-epoch times were 98.577 s on CUDA and 895.357 s on CPU. For this memory-mapped cache, workers=0 was faster than 2, 4, or 8 workers in the sampled benchmark.

## Smoke test

The three-epoch smoke run reached validation accuracy 0.895000 and validation macro-F1 0.888070 at epoch 3. This is an execution check, not a final result and was not used for model selection or the multi-seed headline.

## Seed 11 final evaluation

The full seed-11 run stopped after 26 epochs. The selected checkpoint was epoch 20, based only on validation macro-F1 0.986633. On the untouched test split, evaluated once after selection, it achieved:

| Metric | Test value |
|---|---:|
| Accuracy | 0.988222 |
| Balanced accuracy | 0.988222 |
| Macro precision | 0.988372 |
| Macro recall | 0.988222 |
| Macro F1 | 0.988209 |
| Weighted F1 | 0.988209 |
| Cross-entropy | 0.042609 |
| Matthews correlation coefficient | 0.985903 |
| Cohen's kappa | 0.985867 |
| Wilson 95\% interval for accuracy | [0.985776, 0.990252] |

Probability and calibration metrics were also saved. Top-2 accuracy was 0.995000, Brier score was 0.020094, expected calibration error was 0.004826, maximum calibration error was 0.338296, and negative log-likelihood was 0.042609. Temperature scaling was fitted on validation data only, with temperature 1.056344; the post-calibration test accuracy remained 0.988222 and post-calibration negative log-likelihood was 0.042773.

The first three classes were classified perfectly in this test run. The more difficult neighboring classes were not perfect: class 3 recall was 0.995333, class 4 recall was 0.977333, and class 5 recall was 0.956667.

## Multi-seed results

Four seeds completed protected test evaluation: 11, 22, 33, and 55. Seed 44 was attempted twice from clean runs and stalled in the epoch-17 region after epoch 16; it is excluded rather than imputed. Across the four completed seeds:

| Metric | Mean | SD | Median | Min | Max | 95\% CI for mean |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy | 0.989472 | 0.003997 | 0.990000 | 0.984444 | 0.993444 | [0.985555, 0.993390] |
| Macro F1 | 0.989460 | 0.003998 | 0.989987 | 0.984431 | 0.993433 | [0.985542, 0.993378] |

The interval above is the implemented normal approximation over completed seed-level scores. It is not a five-seed confidence interval because seed 44 did not complete.

## Strict paper verdict

This is a defensible synthetic feasibility result and a substantially more credible engineering experiment than the original one-epoch smoke test. It supports the limited claim that the improved 1D CNN can separate the six predefined synthetic Doppler-shift classes under a frame-disjoint evaluation protocol.

It does not support a claim of real vehicle-speed classification, deployment readiness, or superiority over conventional signal-processing methods. The source captures are stationary, the labels are synthetic, the clean bands may remain relatively separable, and the intended five-seed run is incomplete because seed 44 repeatedly failed at runtime. Real movement-labeled captures, stronger impairment/robustness tests, and completed baseline/calibration comparisons remain necessary for a stronger research-paper claim.
