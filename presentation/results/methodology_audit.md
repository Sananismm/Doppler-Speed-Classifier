# Methodology audit

## Scope

This audit describes the existing repository and the rigorous-study correction. It does not treat synthetic Doppler labels as measured vehicle speeds.

## Source data

- Source HDF5: `Dataset_Original.h5`.
- Original `/data` rows are interleaved I/Q values: I0,Q0,I1,Q1,...; the expected shape is 10,000 x 16,384, equivalent to 8,192 complex samples per packet.
- Original `/label` values are source/device labels, not speed labels.
- Real movement labels, capture sessions, measured speeds, SNR, and route metadata are unavailable.
- HDF5 audit: `ok`.

## Existing synthetic generation

- The legacy generator applies `iq[n] * exp(j*2*pi*fd*n/fs)` to each complex packet.
- Six class-specific velocity distributions are used; class bands are widely separated and labels are generated from the applied Doppler value.
- Direction signs are balanced for moving classes, but direction is not a target class.
- Existing CSV metadata contains original frame index, source device label, RSS, CFO, sampled velocity, direction, and signed Doppler.

## Existing split and leakage assessment

- The legacy training script uses original frame index ranges 0--6999 for training and 7000--8499 for validation; frames 8500--9999 are reserved but not evaluated by the legacy workflow.
- The new manifest builder groups all six synthetic variants by original frame ID and asserts that no frame ID crosses splits.
- The existing 9,000-row validation cache represents 1,500 unique original frames repeated across six classes, so packet count is not the same as independent source-frame count.
- Original device labels are contiguous by frame in the current metadata; the legacy index boundaries therefore also partition source devices unevenly. A future real-data study must use explicit session/device grouping.

## Preprocessing audit

- Training and legacy inference both split interleaved values into I/Q, remove per-packet I and Q means, and RMS-normalize each packet.
- No dataset-wide normalization statistics are fitted; the current normalization is per-packet and therefore does not use test statistics.
- The new preprocessing module is shared by cache construction and future inference scripts.

## Result interpretation

- The reported 8,999/9,000 result is synthetic validation evidence only.
- The 18-packet mixed CSV run is a functional smoke test, not a generalization test.
- No result in this repository supports a claim about real vehicle speed, deployment readiness, or superiority over conventional Doppler estimation.

## Missing or blocked evidence

- The legacy result package did not contain a final test evaluation; one is now provided separately for the untouched legacy reserved synthetic test.
- The workspace-local dependency environment enabled HDF5 validation, the SVM baseline, calibration, plotting, and a spectrogram smoke test. A clean five-seed CNN matrix was not completed because full CPU retraining exceeded the available execution budget.
- Close/overlap band configurations and the improved-CNN implementation are present, but their full multi-seed neural evaluations remain pending.
- The source dataset provenance and capture protocol are not documented in the legacy repository.

## Correction implemented

- `src/rigorous_study/splitting.py` creates deterministic grouped manifests and fails on leakage.
- `src/rigorous_study/metrics.py` provides complete classification, confidence-interval, calibration, and aggregation metrics.
- `src/rigorous_study/robustness.py` provides controlled simulated impairments, clearly labelled as synthetic.
- New scripts write machine-readable outputs under `outputs/` and record blocked dependencies rather than fabricating results.
