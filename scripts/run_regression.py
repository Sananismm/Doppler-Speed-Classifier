from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.baselines import regression_metrics, classify_abs_frequency
from rigorous_study.config import class_boundaries_hz, load_config
from rigorous_study.metrics import classification_metrics


def fd_lookup(manifest: pd.DataFrame, source: np.ndarray, y: np.ndarray) -> np.ndarray:
    lookup = {(int(row.original_frame_id), int(row.synthetic_class_id)): float(row.applied_doppler_shift_hz) for row in manifest.itertuples()}
    return np.asarray([lookup[(int(frame), int(cls))] for frame, cls in zip(source, y)], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a train-only handcrafted-feature Doppler regression baseline and convert it to classes.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.features_dir).parent / "regression"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    x_train = np.load(Path(args.features_dir) / "train_handcrafted_features.npy")
    x_test = np.load(Path(args.features_dir) / "test_handcrafted_features.npy")
    y_train = np.load(Path(args.cache_dir) / "train_y.npy", mmap_mode="r")
    y_test = np.load(Path(args.cache_dir) / "test_y.npy", mmap_mode="r")
    fd_train = fd_lookup(manifest, np.load(Path(args.cache_dir) / "train_source_frame_id.npy", mmap_mode="r"), y_train)
    fd_test = fd_lookup(manifest, np.load(Path(args.cache_dir) / "test_source_frame_id.npy", mmap_mode="r"), y_test)
    mean = x_train.mean(axis=0)
    scale = np.maximum(x_train.std(axis=0), 1e-8)
    z_train = (x_train - mean) / scale
    z_test = (x_test - mean) / scale
    augmented = np.column_stack([np.ones(len(z_train)), z_train])
    beta = np.linalg.solve(augmented.T @ augmented + 1e-3 * np.eye(augmented.shape[1]), augmented.T @ fd_train)
    pred = np.column_stack([np.ones(len(z_test)), z_test]) @ beta
    metrics = regression_metrics(fd_test, pred)
    residual = pred - fd_test
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((fd_test - fd_test.mean()) ** 2))
    metrics["r2"] = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    boundaries, _ = class_boundaries_hz(config)
    class_metrics = classification_metrics(y_test, classify_abs_frequency(pred, boundaries), len(config["data"]["classes"]))
    metrics["classification_from_regression"] = class_metrics
    metrics["note"] = "Ridge regression uses only train-split handcrafted features; no synthetic target values from the test split are used for fitting."
    (output_dir / "regression_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    pd.DataFrame({"true_fd_hz": fd_test, "predicted_fd_hz": pred, "residual_hz": residual, "true_class_id": y_test, "predicted_class_id": classify_abs_frequency(pred, boundaries)}).to_csv(output_dir / "regression_predictions.csv", index=False)
    print(json.dumps({"output_dir": str(output_dir), "mae_hz": metrics["mae_hz"], "rmse_hz": metrics["rmse_hz"], "r2": metrics["r2"], "class_accuracy": class_metrics["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
