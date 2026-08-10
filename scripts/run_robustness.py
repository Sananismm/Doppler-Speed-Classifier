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
from rigorous_study.models import predict_model
from rigorous_study.preprocess import preprocess_iq
from rigorous_study.robustness import add_awgn, add_independent_cfo, add_phase_offset, apply_gain, apply_rayleigh, circular_shift


def evaluate_case(checkpoint: Path, iq: np.ndarray, y: np.ndarray, config: dict) -> dict:
    normalized = preprocess_iq(np.stack([iq.real, iq.imag], axis=-1).reshape(len(iq), -1), remove_dc=True, normalize_rms=True)
    probabilities, seconds = predict_model(checkpoint, normalized)
    result = classification_metrics(y, probabilities.argmax(axis=1), len(class_names(config)), probabilities)
    result["inference_seconds"] = seconds
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CNNs under controlled synthetic impairments not used in clean validation metrics.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-packets", type=int, default=512)
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    checkpoint = Path(args.model) if args.model else run_dir / "best_model.keras"
    cache_dir = Path(args.cache_dir) if args.cache_dir else run_dir / "cache"
    all_x = np.load(cache_dir / "test_x.npy", mmap_mode="r")
    all_y = np.load(cache_dir / "test_y.npy", mmap_mode="r")
    classes = np.unique(all_y)
    per_class = max(1, args.max_packets // max(len(classes), 1))
    chosen = np.concatenate([np.flatnonzero(all_y == cls)[:per_class] for cls in classes])
    x = all_x[chosen]
    y = np.asarray(all_y[chosen])
    iq = np.asarray(x[..., 0]) + 1j * np.asarray(x[..., 1])
    result = {"status": "started", "run_dir": str(run_dir), "cases": [], "blocked": []}
    try:
        rng = np.random.default_rng(9001)
        cases = []
        for snr in config["robustness"]["snr_db"]:
            cases.append(("awgn", float(snr), add_awgn(iq, float(snr), rng)))
        for cfo in config["robustness"]["cfo_hz"]:
            cases.append(("independent_cfo", float(cfo), add_independent_cfo(iq, float(cfo), float(config["data"]["sample_rate_hz"]))))
        for shift in config["robustness"]["timing_shift_samples"]:
            cases.append(("circular_shift", float(shift), circular_shift(iq, int(shift))))
        for gain in config["robustness"]["gain_db"]:
            cases.append(("gain_db", float(gain), apply_gain(iq, float(gain))))
        cases.append(("random_phase", 1.0, add_phase_offset(iq, rng)))
        cases.append(("rayleigh", 1.0, apply_rayleigh(iq, rng)))
        for name, severity, modified in cases:
            metrics = evaluate_case(checkpoint, modified, y, config)
            result["cases"].append({"perturbation": name, "severity": severity, "metrics": metrics})
        result["status"] = "completed"
    except RuntimeError as error:
        result["status"] = "blocked"
        result["blocked"].append({"reason": str(error)})
    (run_dir / "robustness_metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]), "blocked": result["blocked"]}, indent=2))


if __name__ == "__main__":
    main()
