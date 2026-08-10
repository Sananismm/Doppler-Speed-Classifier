from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import class_names, load_config, resolve_path, save_json
from rigorous_study.splitting import read_class_metadata, validate_variant_alignment


def h5_audit(path: Path) -> dict:
    try:
        import h5py
    except ModuleNotFoundError:
        return {"status": "blocked", "reason": "h5py is not installed", "path": str(path)}
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    result = {"status": "ok", "path": str(path), "datasets": {}}
    with h5py.File(path, "r") as handle:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                array = obj[...]
                result["datasets"][name] = {"shape": list(obj.shape), "dtype": str(obj.dtype), "nan_count": int(np.isnan(array).sum()) if np.issubdtype(array.dtype, np.floating) else None, "inf_count": int(np.isinf(array).sum()) if np.issubdtype(array.dtype, np.floating) else None}
        handle.visititems(visitor)
    return result


def audit_generated(config: dict) -> dict:
    metadata = read_class_metadata(config)
    alignment = validate_variant_alignment(metadata)
    reference = metadata[class_names(config)[0]]
    result = {
        "status": "ok",
        "class_names": class_names(config),
        "rows_per_class": int(len(reference)),
        "unique_original_frames": int(reference["original_frame_index"].nunique()),
        "columns": {name: list(df.columns) for name, df in metadata.items()},
        "alignment": alignment,
        "per_class": {},
        "metadata_fields_not_available": [],
    }
    for name, df in metadata.items():
        result["per_class"][name] = {
            "rows": int(len(df)),
            "frame_min": int(df["original_frame_index"].min()),
            "frame_max": int(df["original_frame_index"].max()),
            "device_count": int(df["original_device_label"].nunique()),
            "nan_counts": {column: int(df[column].isna().sum()) for column in df.columns if int(df[column].isna().sum())},
            "infinite_counts": {column: int(np.isinf(pd.to_numeric(df[column], errors="coerce")).sum()) for column in df.columns if pd.api.types.is_numeric_dtype(df[column])},
            "cfo_min": float(df["CFO"].min()) if "CFO" in df else None,
            "cfo_max": float(df["CFO"].max()) if "CFO" in df else None,
            "rss_min": float(df["RSS"].min()) if "RSS" in df else None,
            "rss_max": float(df["RSS"].max()) if "RSS" in df else None,
        }
    required_future_fields = ["source_session_id", "timestamp", "measured_speed_kmh", "snr_db", "carrier_frequency_hz", "bandwidth_hz", "spreading_factor", "route_id"]
    result["metadata_fields_not_available"] = [field for field in required_future_fields if field not in reference.columns]
    return result


def build_report(config: dict, h5: dict, generated: dict, output_path: Path) -> None:
    lines = [
        "# Methodology audit",
        "",
        "## Scope",
        "",
        "This audit describes the existing repository and the rigorous-study correction. It does not treat synthetic Doppler labels as measured vehicle speeds.",
        "",
        "## Source data",
        "",
        f"- Source HDF5: `{config['data']['source_h5']}`.",
        "- Original `/data` rows are interleaved I/Q values: I0,Q0,I1,Q1,...; the expected shape is 10,000 x 16,384, equivalent to 8,192 complex samples per packet.",
        "- Original `/label` values are source/device labels, not speed labels.",
        "- Real movement labels, capture sessions, measured speeds, SNR, and route metadata are unavailable.",
        f"- HDF5 audit: `{h5.get('status')}`. {h5.get('reason', '')}",
        "",
        "## Existing synthetic generation",
        "",
        "- The legacy generator applies `iq[n] * exp(j*2*pi*fd*n/fs)` to each complex packet.",
        "- Six class-specific velocity distributions are used; class bands are widely separated and labels are generated from the applied Doppler value.",
        "- Direction signs are balanced for moving classes, but direction is not a target class.",
        "- Existing CSV metadata contains original frame index, source device label, RSS, CFO, sampled velocity, direction, and signed Doppler.",
        "",
        "## Existing split and leakage assessment",
        "",
        "- The legacy training script uses original frame index ranges 0--6999 for training and 7000--8499 for validation; frames 8500--9999 are reserved but not evaluated by the legacy workflow.",
        "- The new manifest builder groups all six synthetic variants by original frame ID and asserts that no frame ID crosses splits.",
        "- The existing 9,000-row validation cache represents 1,500 unique original frames repeated across six classes, so packet count is not the same as independent source-frame count.",
        "- Original device labels are contiguous by frame in the current metadata; the legacy index boundaries therefore also partition source devices unevenly. A future real-data study must use explicit session/device grouping.",
        "",
        "## Preprocessing audit",
        "",
        "- Training and legacy inference both split interleaved values into I/Q, remove per-packet I and Q means, and RMS-normalize each packet.",
        "- No dataset-wide normalization statistics are fitted; the current normalization is per-packet and therefore does not use test statistics.",
        "- The new preprocessing module is shared by cache construction and future inference scripts.",
        "",
        "## Result interpretation",
        "",
        "- The reported 8,999/9,000 result is synthetic validation evidence only.",
        "- The 18-packet mixed CSV run is a functional smoke test, not a generalization test.",
        "- No result in this repository supports a claim about real vehicle speed, deployment readiness, or superiority over conventional Doppler estimation.",
        "",
        "## Missing or blocked evidence",
        "",
        "- The legacy result package did not contain a final test evaluation; one is now provided separately for the untouched legacy reserved synthetic test.",
        "- The workspace-local dependency environment enabled HDF5 validation, the SVM baseline, calibration, plotting, and a spectrogram smoke test. A clean five-seed CNN matrix was not completed because full CPU retraining exceeded the available execution budget.",
        "- Close/overlap band configurations and the improved-CNN implementation are present, but their full multi-seed neural evaluations remain pending.",
        "- The source dataset provenance and capture protocol are not documented in the legacy repository.",
        "",
        "## Correction implemented",
        "",
        "- `src/rigorous_study/splitting.py` creates deterministic grouped manifests and fails on leakage.",
        "- `src/rigorous_study/metrics.py` provides complete classification, confidence-interval, calibration, and aggregation metrics.",
        "- `src/rigorous_study/robustness.py` provides controlled simulated impairments, clearly labelled as synthetic.",
        "- New scripts write machine-readable outputs under `outputs/` and record blocked dependencies rather than fabricating results.",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit source data, synthetic metadata, preprocessing, and split risks.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "audits" / "methodology_audit.md"))
    args = parser.parse_args()
    config = load_config(args.config)
    h5 = h5_audit(resolve_path(config, config["data"]["source_h5"]))
    generated = audit_generated(config)
    report_path = Path(args.output)
    build_report(config, h5, generated, report_path)
    save_json(report_path.with_suffix(".json"), {"h5": h5, "generated": generated})
    print(json.dumps({"audit_report": str(report_path), "audit_json": str(report_path.with_suffix('.json')), "h5_status": h5["status"], "generated_status": generated["status"]}, indent=2))


if __name__ == "__main__":
    main()
