from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_baselines import batch_features
from rigorous_study.baselines import estimate_fft_peak, estimate_phase_slope, optional_svm, classify_abs_frequency
from rigorous_study.config import class_boundaries_hz, class_names, load_config
from rigorous_study.metrics import classification_metrics
from rigorous_study.preprocess import preprocess_iq
from rigorous_study.robustness import add_awgn, add_independent_cfo, add_phase_offset, apply_gain, apply_rayleigh, circular_shift


def as_complex(x: np.ndarray) -> np.ndarray:
    return np.asarray(x[..., 0]) + 1j * np.asarray(x[..., 1])


def normalize_complex(iq: np.ndarray) -> np.ndarray:
    interleaved = np.stack([iq.real, iq.imag], axis=-1).reshape(len(iq), -1)
    return preprocess_iq(interleaved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the strongest available classical baseline under synthetic robustness perturbations.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--train-cache-dir", default=None)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-packets", type=int, default=510)
    parser.add_argument("--svm-max-train-rows", type=int, default=5000)
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_x = np.load(Path(args.cache_dir) / "test_x.npy", mmap_mode="r")
    all_y = np.load(Path(args.cache_dir) / "test_y.npy", mmap_mode="r")
    classes = np.unique(all_y)
    per_class = max(1, args.max_packets // len(classes))
    chosen = np.concatenate([np.flatnonzero(all_y == cls)[:per_class] for cls in classes])
    x = np.asarray(all_x[chosen])
    y = np.asarray(all_y[chosen])
    train_features = np.load(Path(args.features_dir) / "train_handcrafted_features.npy")
    train_cache_dir = Path(args.train_cache_dir) if args.train_cache_dir else Path(args.cache_dir)
    train_y = np.load(train_cache_dir / "train_y.npy", mmap_mode="r")
    limit = min(args.svm_max_train_rows, len(train_y))
    rng = np.random.default_rng(123)
    train_idx = np.sort(rng.choice(len(train_y), size=limit, replace=False))
    svm_model_available = True
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", random_state=0))
        model.fit(train_features[train_idx], np.asarray(train_y)[train_idx])
    except ModuleNotFoundError:
        svm_model_available = False
        model = None
    rng = np.random.default_rng(9001)
    cases = []
    for snr in config["robustness"]["snr_db"]:
        cases.append(("awgn", float(snr), add_awgn(as_complex(x), float(snr), rng)))
    for cfo in config["robustness"]["cfo_hz"]:
        cases.append(("independent_cfo", float(cfo), add_independent_cfo(as_complex(x), float(cfo), float(config["data"]["sample_rate_hz"]))))
    for shift in config["robustness"]["timing_shift_samples"]:
        cases.append(("circular_shift", float(shift), circular_shift(as_complex(x), int(shift))))
    for gain in config["robustness"]["gain_db"]:
        cases.append(("gain_db", float(gain), apply_gain(as_complex(x), float(gain))))
    cases.extend([("random_phase", 1.0, add_phase_offset(as_complex(x), rng)), ("rayleigh", 1.0, apply_rayleigh(as_complex(x), rng))])
    output = {"status": "completed" if svm_model_available else "blocked", "cases": [], "blocked": []}
    if not svm_model_available:
        output["blocked"].append({"reason": "scikit-learn is not installed"})
    else:
        for name, severity, modified in cases:
            normalized = normalize_complex(modified)
            features = batch_features(normalized, float(config["data"]["sample_rate_hz"]))
            prediction = model.predict(features).astype(np.int64)
            output["cases"].append({"perturbation": name, "severity": severity, "metrics": classification_metrics(y, prediction, len(class_names(config)))})
    (output_dir / "baseline_robustness_metrics.json").write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": output["status"], "cases": len(output["cases"]), "blocked": output["blocked"]}, indent=2))


if __name__ == "__main__":
    main()
