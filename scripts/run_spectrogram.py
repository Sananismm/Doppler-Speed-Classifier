from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import class_names, load_config
from rigorous_study.metrics import classification_metrics
from rigorous_study.models import build_spectrogram_cnn, tensorflow_available
from rigorous_study.spectrogram import stft_magnitude


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate an optional compact STFT-magnitude 2D CNN baseline.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-packets", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not tensorflow_available():
        result = {"status": "blocked", "reason": "TensorFlow is not installed; spectrogram CNN cannot run."}
        (output_dir / "spectrogram_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    config = load_config(args.config)
    limit = args.max_packets if args.max_packets > 0 else None
    x_train = np.load(Path(args.cache_dir) / "train_x.npy", mmap_mode="r")
    y_train = np.load(Path(args.cache_dir) / "train_y.npy", mmap_mode="r")
    x_val = np.load(Path(args.cache_dir) / "validation_x.npy", mmap_mode="r")
    y_val = np.load(Path(args.cache_dir) / "validation_y.npy", mmap_mode="r")
    x_test = np.load(Path(args.cache_dir) / "test_x.npy", mmap_mode="r")
    y_test = np.load(Path(args.cache_dir) / "test_y.npy", mmap_mode="r")
    if limit:
        def balanced_subset(x, y):
            classes = np.unique(y)
            per_class = max(1, limit // len(classes))
            idx = np.concatenate([np.flatnonzero(y == cls)[:per_class] for cls in classes])
            return x[idx], y[idx]
        x_train, y_train = balanced_subset(x_train, y_train)
        x_val, y_val = balanced_subset(x_val, y_val)
        x_test, y_test = balanced_subset(x_test, y_test)
    train_spec = stft_magnitude(x_train)
    val_spec = stft_magnitude(x_val)
    test_spec = stft_magnitude(x_test)
    model = build_spectrogram_cnn((train_spec.shape[1], train_spec.shape[2], 1), len(class_names(config)), config)
    history = model.fit(train_spec, y_train, validation_data=(val_spec, y_val), epochs=int(args.epochs if args.epochs is not None else config["training"]["epochs"]), batch_size=int(config["training"]["batch_size"]), verbose=2)
    probabilities = model.predict(test_spec, verbose=0)
    metrics = classification_metrics(y_test, probabilities.argmax(axis=1), len(class_names(config)), probabilities)
    metrics["status"] = "completed"
    metrics["parameter_count"] = int(model.count_params())
    metrics["epochs_ran"] = len(history.history.get("loss", []))
    (output_dir / "spectrogram_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": metrics["status"], "accuracy": metrics["accuracy"], "parameter_count": metrics["parameter_count"]}, indent=2))


if __name__ == "__main__":
    main()
