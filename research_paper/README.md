# Research-paper results bundle

This folder collects the executed plots, metric tables, and reports needed for the synthetic LoRa Doppler feasibility paper. PNG files are convenient for slides; PDF files are vector versions for LaTeX or publication layout.

## Figures

The `figures/` folder contains:

- training accuracy, loss, macro-F1, learning-rate, epoch-duration, and GPU-memory curves;
- untouched-test confusion matrix and row-normalized confusion matrix;
- per-class precision, recall, and F1 scores;
- reliability diagram, confidence histogram, and accuracy-versus-coverage curve;
- accuracy and macro-F1 across completed random seeds.

These are executed seed-11 improved-CNN results unless the filename contains `multiseed`.

## Tables and machine-readable metrics

The `tables/` folder contains:

- complete seed-11 test and validation metrics;
- per-class metrics and confusion matrices;
- pre/post temperature-scaling calibration metrics;
- four-seed aggregate statistics and per-seed results;
- signal-processing, handcrafted-feature, and SVM baseline results;
- Doppler regression results and predictions;
- paired baseline-comparison statistics;
- dataset audit, runtime benchmark, and execution-status records.

## Reports

The `reports/` folder contains the results section in Markdown and LaTeX, the GPU training report, the methodology audit, and the exact completion/failure status.

## Scientific interpretation

The source captures are stationary, and the six Doppler classes are synthetically generated. The results support synthetic Doppler-class separability under a frame-disjoint protocol only. They must not be presented as real vehicle-speed accuracy, real-world robustness, deployment readiness, or superiority over conventional methods.

Headline executed result: seed-11 test accuracy = 0.988222 and macro-F1 = 0.988209. Four completed seeds (11, 22, 33, 55) achieved mean accuracy = 0.989472, SD = 0.003997; seed 44 stalled twice and was excluded without imputation.
