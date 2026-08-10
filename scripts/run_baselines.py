from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.baselines import NearestCentroid, estimate_fft_peak, estimate_phase_slope, handcrafted_features, optional_svm, regression_metrics, classify_abs_frequency
from rigorous_study.cache import build_split_cache, load_split_cache
from rigorous_study.config import class_boundaries_hz, class_names, load_config
from rigorous_study.metrics import classification_metrics


def batch_features(x: np.ndarray, sample_rate_hz: float, batch_size: int = 64) -> np.ndarray:
    output = []
    for start in range(0, len(x), batch_size):
        output.append(handcrafted_features(np.asarray(x[start:start + batch_size]), sample_rate_hz, sample_stride=4))
    return np.vstack(output) if output else np.empty((0, 12), dtype=np.float32)


def true_fd_for_cache(manifest: pd.DataFrame, source_frame: np.ndarray, y: np.ndarray) -> np.ndarray:
    lookup = {(int(row.original_frame_id), int(row.synthetic_class_id)): float(row.applied_doppler_shift_hz) for row in manifest.itertuples()}
    return np.asarray([lookup[(int(frame), int(cls))] for frame, cls in zip(source_frame, y)], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run signal-processing and feature baselines on the same grouped cache splits.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--max-rows-per-class-split", type=int, default=0)
    parser.add_argument("--svm-max-train-rows", type=int, default=10000)
    args = parser.parse_args()
    config = load_config(args.config)
    root = ROOT / config["reporting"]["output_root"]
    manifest_path = Path(args.manifest) if args.manifest else root / "manifests" / "synthetic_manifest.csv"
    cache_dir = Path(args.cache_dir) if args.cache_dir else root / "cache"
    output_dir = Path(args.output_dir) if args.output_dir else root / "baselines"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.build_cache:
        manifest = pd.read_csv(manifest_path)
        build_split_cache(config, manifest, cache_dir, args.max_rows_per_class_split)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    for split in ("train", "test"):
        if not (cache_dir / f"{split}_x.npy").exists():
            raise FileNotFoundError(f"Missing {split} cache: {cache_dir}. Run build_cache.py.")
    x_train, y_train = load_split_cache(cache_dir, "train")
    x_test, y_test = load_split_cache(cache_dir, "test")
    source_test = np.load(cache_dir / "test_source_frame_id.npy", mmap_mode="r")
    true_fd = true_fd_for_cache(manifest, source_test, np.asarray(y_test))
    boundaries, _ = class_boundaries_hz(config)
    n_classes = len(class_names(config))
    outputs: dict[str, object] = {"experiment": config["experiment_name"], "test_count": int(len(y_test)), "class_boundaries_hz": boundaries, "baselines": {}, "blocked": []}
    prediction_artifacts = {"y_true": np.asarray(y_test), "phase_slope": None, "fft_peak": None, "handcrafted_nearest_centroid": None, "svm_rbf": None}

    started = time.perf_counter()
    phase_fd = estimate_phase_slope(np.asarray(x_test)[:, :, 0] + 1j * np.asarray(x_test)[:, :, 1], float(config["data"]["sample_rate_hz"]))
    phase_pred = classify_abs_frequency(phase_fd, boundaries)
    phase_result = classification_metrics(y_test, phase_pred, n_classes)
    phase_result.update(regression_metrics(true_fd, phase_fd))
    phase_result["runtime_seconds"] = time.perf_counter() - started
    outputs["baselines"]["phase_slope"] = phase_result
    prediction_artifacts["phase_slope"] = phase_pred

    started = time.perf_counter()
    fft_fd = estimate_fft_peak(np.asarray(x_test)[:, :, 0] + 1j * np.asarray(x_test)[:, :, 1], float(config["data"]["sample_rate_hz"]))
    fft_pred = classify_abs_frequency(fft_fd, boundaries)
    fft_result = classification_metrics(y_test, fft_pred, n_classes)
    fft_result.update(regression_metrics(true_fd, fft_fd))
    fft_result["runtime_seconds"] = time.perf_counter() - started
    outputs["baselines"]["fft_peak"] = fft_result
    prediction_artifacts["fft_peak"] = fft_pred
    pd.DataFrame({"true_fd_hz": true_fd, "phase_slope_hz": phase_fd, "fft_peak_hz": fft_fd, "true_class_id": np.asarray(y_test), "phase_slope_class_id": phase_pred, "fft_peak_class_id": fft_pred}).to_csv(output_dir / "frequency_estimates.csv", index=False)

    started = time.perf_counter()
    train_features = batch_features(x_train, float(config["data"]["sample_rate_hz"]))
    test_features = batch_features(x_test, float(config["data"]["sample_rate_hz"]))
    centroid = NearestCentroid().fit(train_features, y_train)
    centroid_pred = centroid.predict(test_features)
    centroid_result = classification_metrics(y_test, centroid_pred, n_classes)
    centroid_result["runtime_seconds"] = time.perf_counter() - started
    outputs["baselines"]["handcrafted_nearest_centroid"] = centroid_result
    prediction_artifacts["handcrafted_nearest_centroid"] = centroid_pred
    np.save(output_dir / "train_handcrafted_features.npy", train_features)
    np.save(output_dir / "test_handcrafted_features.npy", test_features)

    try:
        limit = min(int(args.svm_max_train_rows), len(y_train)) if args.svm_max_train_rows > 0 else len(y_train)
        rng = np.random.default_rng(123)
        chosen = np.sort(rng.choice(len(y_train), size=limit, replace=False)) if limit < len(y_train) else np.arange(len(y_train))
        svm_pred = optional_svm(train_features[chosen], np.asarray(y_train)[chosen], test_features)
        outputs["baselines"]["svm_rbf"] = classification_metrics(y_test, svm_pred, n_classes)
        outputs["baselines"]["svm_rbf"]["train_rows"] = int(limit)
        prediction_artifacts["svm_rbf"] = svm_pred
    except RuntimeError as error:
        outputs["blocked"].append({"experiment": "svm_rbf", "reason": str(error)})

    (output_dir / "baseline_metrics.json").write_text(json.dumps(outputs, indent=2, default=str), encoding="utf-8")
    np.savez(output_dir / "baseline_predictions.npz", **{key: value for key, value in prediction_artifacts.items() if value is not None})
    rows = []
    for name, value in outputs["baselines"].items():
        rows.append({"baseline": name, **{key: value[key] for key in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "mae_hz", "rmse_hz"] if key in value}})
    pd.DataFrame(rows).to_csv(output_dir / "baseline_metrics.csv", index=False)
    print(json.dumps({"output_dir": str(output_dir), "completed": list(outputs["baselines"]), "blocked": outputs["blocked"]}, indent=2))


if __name__ == "__main__":
    main()
