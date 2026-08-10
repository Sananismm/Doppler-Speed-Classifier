from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import class_names, resolve_path, save_json


METADATA_COLUMNS = [
    "output_row_index",
    "original_frame_index",
    "original_device_label",
    "class_id",
    "class_name",
    "sampled_velocity_kmh",
    "fd_signed_hz",
    "fs_hz",
    "fc_hz",
]


def read_class_metadata(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    dataset_dir = resolve_path(config, config["data"]["dataset_dir"])
    result: dict[str, pd.DataFrame] = {}
    for name in class_names(config):
        path = dataset_dir / name / f"{name}_metadata.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing metadata CSV: {path}")
        df = pd.read_csv(path)
        missing = [column for column in METADATA_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        result[name] = df
    return result


def validate_variant_alignment(metadata: dict[str, pd.DataFrame]) -> dict[str, Any]:
    names = list(metadata)
    reference = metadata[names[0]]
    ref_frames = reference["original_frame_index"].to_numpy(dtype=np.int64)
    ref_rows = reference["output_row_index"].to_numpy(dtype=np.int64)
    if len(np.unique(ref_frames)) != len(ref_frames):
        raise AssertionError(f"Duplicate original frame IDs in {names[0]}")
    report = {"class_count": len(names), "rows_per_class": int(len(reference)), "aligned": True}
    for name in names[1:]:
        current = metadata[name]
        frames = current["original_frame_index"].to_numpy(dtype=np.int64)
        rows = current["output_row_index"].to_numpy(dtype=np.int64)
        if len(frames) != len(ref_frames) or not np.array_equal(frames, ref_frames):
            raise AssertionError(f"Synthetic class {name} is not aligned to the reference frame order")
        if not np.array_equal(rows, ref_rows):
            raise AssertionError(f"Output row indices differ for {name}")
        if len(np.unique(frames)) != len(frames):
            raise AssertionError(f"Duplicate original frame IDs in {name}")
    return report


def grouped_frame_split(
    frame_ids: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[int, str]:
    total = train_fraction + validation_fraction + test_fraction
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to one, got {total}")
    unique = np.unique(np.asarray(frame_ids, dtype=np.int64))
    rng = np.random.default_rng(int(seed))
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    n_train = int(round(len(unique) * train_fraction))
    n_val = int(round(len(unique) * validation_fraction))
    n_train = min(max(n_train, 1), len(unique) - 2)
    n_val = min(max(n_val, 1), len(unique) - n_train - 1)
    assignment: dict[int, str] = {}
    for value in shuffled[:n_train]:
        assignment[int(value)] = "train"
    for value in shuffled[n_train:n_train + n_val]:
        assignment[int(value)] = "validation"
    for value in shuffled[n_train + n_val:]:
        assignment[int(value)] = "test"
    if len(assignment) != len(unique):
        raise AssertionError("Grouped split did not assign every unique frame")
    return assignment


def contiguous_grouped_split(frame_ids: np.ndarray, train_fraction: float, validation_fraction: float, test_fraction: float) -> dict[int, str]:
    total = train_fraction + validation_fraction + test_fraction
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to one, got {total}")
    unique = np.sort(np.unique(np.asarray(frame_ids, dtype=np.int64)))
    n_train = int(round(len(unique) * train_fraction))
    n_val = int(round(len(unique) * validation_fraction))
    assignment: dict[int, str] = {}
    for value in unique[:n_train]:
        assignment[int(value)] = "train"
    for value in unique[n_train:n_train + n_val]:
        assignment[int(value)] = "validation"
    for value in unique[n_train + n_val:]:
        assignment[int(value)] = "test"
    return assignment


def create_manifest(config: dict[str, Any], seed: int | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata = read_class_metadata(config)
    alignment = validate_variant_alignment(metadata)
    reference = metadata[class_names(config)[0]]
    split_cfg = config["split"]
    used_seed = int(split_cfg.get("seed", 42) if seed is None else seed)
    frame_values = reference["original_frame_index"].to_numpy(dtype=np.int64)
    splitter = contiguous_grouped_split if split_cfg.get("method") == "contiguous_grouped" else grouped_frame_split
    assignment = splitter(frame_values, float(split_cfg["train_fraction"]), float(split_cfg["validation_fraction"]), float(split_cfg["test_fraction"])) if splitter is contiguous_grouped_split else splitter(frame_values, float(split_cfg["train_fraction"]), float(split_cfg["validation_fraction"]), float(split_cfg["test_fraction"]), used_seed)
    rows = []
    for name in class_names(config):
        df = metadata[name]
        for row in df.to_dict(orient="records"):
            frame_id = int(row["original_frame_index"])
            rows.append({
                "original_frame_id": frame_id,
                "source_device_id": row.get("original_device_label"),
                "source_session_id": row.get("source_session_id"),
                "split": assignment[frame_id],
                "output_row_index": int(row["output_row_index"]),
                "synthetic_class_id": int(row["class_id"]),
                "synthetic_class": str(row["class_name"]),
                "sampled_velocity_kmh": float(row["sampled_velocity_kmh"]),
                "applied_doppler_shift_hz": float(row["fd_signed_hz"]),
                "sample_rate_hz": float(row.get("fs_hz", config["data"]["sample_rate_hz"])),
                "carrier_frequency_hz": float(row.get("fc_hz", config["data"]["carrier_frequency_hz"])),
                "random_seed": used_seed,
            })
    manifest = pd.DataFrame(rows)
    assert_no_frame_leakage(manifest)
    summary = {
        "split_seed": used_seed,
        "alignment": alignment,
        "unique_original_frames": int(manifest["original_frame_id"].nunique()),
        "rows": int(len(manifest)),
        "unique_frames_by_split": manifest.groupby("split")["original_frame_id"].nunique().to_dict(),
        "rows_by_split": manifest.groupby("split").size().to_dict(),
        "rows_by_split_and_class": {f"{split}/{synthetic_class}": int(count) for (split, synthetic_class), count in manifest.groupby(["split", "synthetic_class"]).size().items()},
        "source_devices_by_split": manifest.groupby("split")["source_device_id"].nunique().to_dict(),
        "source_session_id_available": bool(manifest["source_session_id"].notna().any()),
    }
    return manifest, summary


def assert_no_frame_leakage(manifest: pd.DataFrame) -> None:
    duplicated = manifest.groupby("original_frame_id")["split"].nunique()
    bad = duplicated[duplicated > 1]
    if not bad.empty:
        raise AssertionError(f"Original frame IDs cross splits: {bad.index.tolist()[:10]}")
    for frame_id, group in manifest.groupby("original_frame_id"):
        if group["synthetic_class"].nunique() != len(group):
            raise AssertionError(f"Duplicate synthetic class rows for frame {frame_id}")


def save_manifest(manifest: pd.DataFrame, summary: dict[str, Any], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_dir / "synthetic_manifest.csv", index=False)
    save_json(output_dir / "synthetic_manifest.json", manifest.to_dict(orient="records"))
    save_json(output_dir / "split_summary.json", summary)
