from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import load_config
from rigorous_study.metrics import aggregate_seed_metrics
from rigorous_study.splitting import create_manifest, save_manifest
from rigorous_study.models import tensorflow_available
from evaluate import evaluate_one
from train import train_one


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grouped multi-seed CNN training and untouched-test evaluation.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--model", choices=["cnn_original_reproduced", "cnn_improved"], default="cnn_improved")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--max-rows-per-class-split", type=int, default=0, help="Optional smoke-test cap; do not use for headline results.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional smoke-test epoch cap; do not use for headline results.")
    args = parser.parse_args()
    config = load_config(args.config)
    seeds = args.seeds or [int(x) for x in config["training"]["seeds"]]
    output_root = Path(args.output_root) if args.output_root else ROOT / config["reporting"]["output_root"]
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    blocked = []
    for seed in seeds:
        try:
            manifest, summary = create_manifest(config, seed=seed)
            manifest_dir = output_root / "manifests" / f"seed_{seed}"
            save_manifest(manifest, summary, manifest_dir)
            run_dir = output_root / "runs" / f"{args.model}_seed_{seed}"
            if not tensorflow_available():
                blocked.append({"seed": seed, "reason": "TensorFlow is not installed; grouped manifests were created but CNN training/evaluation could not run."})
                continue
            result = train_one(args.config, args.model, seed, run_dir, manifest_dir / "synthetic_manifest.csv", run_dir / "cache", args.max_rows_per_class_split, args.epochs)
            test_metrics = evaluate_one(args.config, run_dir, result["checkpoint"], run_dir / "cache", run_dir / "cache")
            rows.append({
                "seed": seed,
                "status": "trained_and_evaluated",
                "parameter_count": result["parameter_count"],
                "training_seconds": result["training_seconds"],
                "epochs_ran": result["epochs_ran"],
                "accuracy": test_metrics["accuracy"],
                "balanced_accuracy": test_metrics["balanced_accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "weighted_f1": test_metrics["weighted_f1"],
                "inference_seconds": test_metrics["inference_seconds"],
                "accuracy_wilson_95": test_metrics["accuracy_wilson_95"],
                "cross_entropy_loss": test_metrics["cross_entropy_loss"],
                "top_2_accuracy": test_metrics["top_2_accuracy"],
                "matthews_correlation_coefficient": test_metrics["matthews_correlation_coefficient"],
                "cohen_kappa": test_metrics["cohen_kappa"],
                "best_validation_accuracy": max(result["history"].get("val_accuracy", [float("nan")])),
                "best_validation_loss": min(result["history"].get("val_loss", [float("nan")])),
            })
        except Exception as error:
            blocked.append({"seed": seed, "reason": str(error), "traceback": traceback.format_exc()})
    summary = {
        "model": args.model,
        "requested_seeds": seeds,
        "completed": rows,
        "blocked": blocked,
        "aggregate": aggregate_seed_metrics(rows, [
            "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "cross_entropy_loss",
            "top_2_accuracy", "matthews_correlation_coefficient", "cohen_kappa", "training_seconds",
            "inference_seconds", "parameter_count",
        ]) if rows and all("accuracy" in row for row in rows) else {"status": "not_available"},
    }
    (output_root / f"{args.model}_multiseed_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
