from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import class_names, load_config
from rigorous_study.metrics import calibration_metrics, classification_metrics, temperature_scale, wilson_interval
from rigorous_study.models import predict_model


def evaluate_one(config_path: str | Path, run_dir: str | Path, checkpoint: str | Path | None = None, validation_cache: str | Path | None = None, test_cache: str | Path | None = None) -> dict:
    config = load_config(config_path)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint) if checkpoint else run_dir / "best_model.keras"
    cache_dir = Path(test_cache) if test_cache else run_dir / "cache"
    x_test = np.load(cache_dir / "test_x.npy", mmap_mode="r")
    y_test = np.load(cache_dir / "test_y.npy", mmap_mode="r")
    probabilities, inference_seconds = predict_model(checkpoint, x_test)
    predicted = probabilities.argmax(axis=1)
    result = classification_metrics(y_test, predicted, len(class_names(config)), probabilities)
    result["accuracy_wilson_95"] = wilson_interval(int(np.sum(predicted == y_test)), int(len(y_test)))
    result["inference_seconds"] = float(inference_seconds)
    result["inference_seconds_per_packet"] = float(inference_seconds / max(len(y_test), 1))
    result["calibration_before"] = calibration_metrics(y_test, probabilities)
    validation_cache = Path(validation_cache) if validation_cache else None
    if validation_cache is not None:
        validation_x = np.load(validation_cache / "validation_x.npy", mmap_mode="r")
        validation_y = np.load(validation_cache / "validation_y.npy", mmap_mode="r")
        validation_probabilities, _ = predict_model(checkpoint, validation_x)
        np.save(run_dir / "validation_probabilities.npy", validation_probabilities)
        np.save(run_dir / "validation_y.npy", validation_y)
    if (run_dir / "validation_probabilities.npy").exists() and (run_dir / "validation_y.npy").exists():
        validation_probabilities = np.load(run_dir / "validation_probabilities.npy")
        validation_y = np.load(run_dir / "validation_y.npy")
        temperature, _ = temperature_scale(validation_probabilities, validation_y)
        logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
        logits -= logits.max(axis=1, keepdims=True)
        calibrated_test = np.exp(logits)
        calibrated_test /= calibrated_test.sum(axis=1, keepdims=True)
        result["temperature"] = temperature
        result["calibration_after"] = calibration_metrics(y_test, calibrated_test)
    else:
        result["calibration_after"] = {"status": "blocked", "reason": "Validation probabilities were not saved for temperature scaling."}
    (run_dir / "test_metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    np.save(run_dir / "test_probabilities.npy", probabilities)
    (run_dir / "test_predictions.csv").write_text("true_class_id,predicted_class_id,confidence\n" + "\n".join(f"{int(t)},{int(p)},{float(c):.9g}" for t, p, c in zip(y_test, predicted, probabilities.max(axis=1))) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a selected CNN checkpoint once on the untouched grouped test set.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--validation-cache", default=None, help="Optional validation cache used only for temperature scaling.")
    parser.add_argument("--test-cache", default=None, help="Optional test cache directory; defaults to run-dir/cache.")
    args = parser.parse_args()
    result = evaluate_one(args.config, args.run_dir, args.checkpoint, args.validation_cache, args.test_cache)
    print(json.dumps({"status": "completed", "run_dir": str(args.run_dir), "accuracy": result["accuracy"], "wilson_95": result["accuracy_wilson_95"]}, indent=2))


if __name__ == "__main__":
    main()
