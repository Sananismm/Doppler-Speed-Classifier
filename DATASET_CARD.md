# Dataset card: synthetic LoRa Doppler feasibility data

## Scope

The available source file is a stationary LoRa HDF5 collection. It contains raw interleaved I/Q packet rows and source/device metadata, but it does not contain measured movement or vehicle-speed labels.

The synthetic dataset applies a controlled complex phase rotation to each source packet:

`x_shifted[n] = x[n] * exp(j * 2*pi*fd*n/fs)`

The six target classes are predefined Doppler-shift classes. They are not measurements of real motion.

## Known structure

- `/data`: expected shape `(10000, 16384)`, with interleaved `I0,Q0,I1,Q1,...` values.
- `/label`: source/device labels, not speed labels.
- `/RSS`: received-signal-strength metadata.
- `/CFO`: carrier-frequency-offset metadata; the current artifact audit reports zero values.
- Each packet contains 8,192 complex samples.

## Intended use

This dataset supports a synthetic feasibility study of whether raw I/Q models can discriminate controlled Doppler transformations.

## Prohibited interpretation

Results must not be described as measured vehicle-speed accuracy, real-channel robustness, or deployment readiness. Real movement-labeled captures are required for those claims.

## Validation

Run `python scripts/audit_dataset.py --config configs/original_bands.json`. The audit checks HDF5 structure when `h5py` is installed, generated metadata alignment, missing fields, non-finite values, and zero/near-zero CFO metadata.
