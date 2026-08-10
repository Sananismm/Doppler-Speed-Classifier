from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import load_config, resolve_path
from rigorous_study.metrics import aggregate_seed_metrics, wilson_interval
from rigorous_study.pytorch_pipeline import evaluate_checkpoint, package_versions, torch_available, train_pytorch


def plot_seed_results(rows: list[dict], output_dir: Path) -> None:
    if not rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return
    seeds = [row["seed"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.plot(seeds, [row["accuracy"] for row in rows], "o-", label="Accuracy")
    ax.plot(seeds, [row["macro_f1"] for row in rows], "s-", label="Macro-F1")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "accuracy_macro_f1_across_seeds.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "accuracy_macro_f1_across_seeds.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible PyTorch improved-CNN training and protected untouched-test evaluation across seeds.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "improved_cnn.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument(
        "--reuse-run",
        action="append",
        default=[],
        metavar="SEED=RUN_DIR",
        help="Reuse an already completed run for a seed (for example 11=outputs/gpu_training/improved_cnn_seed_11) without retraining or reevaluating its protected test set.",
    )
    args = parser.parse_args()
    output_root = Path(args.output_root) if args.output_root else ROOT / "outputs" / "gpu_training" / "multiseed_improved_cnn"
    output_root.mkdir(parents=True, exist_ok=True)
    requested_seeds = args.seeds or [11, 22, 33, 44, 55]
    reuse_runs: dict[int, Path] = {}
    for item in args.reuse_run:
        try:
            seed_text, path_text = item.split("=", 1)
            reuse_runs[int(seed_text)] = Path(path_text).resolve()
        except ValueError as error:
            raise SystemExit(f"Invalid --reuse-run value {item!r}; expected SEED=RUN_DIR") from error
    summary: dict = {"status": "started", "model": "ImprovedCNN1D", "requested_seeds": requested_seeds, "completed": [], "blocked": [], "packages": package_versions()}
    if not torch_available():
        summary["status"] = "blocked"
        summary["blocked"] = [{"seed": seed, "reason": "PyTorch is not installed or importable"} for seed in requested_seeds]
        (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return
    config = load_config(args.config)
    cache_dir = Path(args.cache_dir) if args.cache_dir else resolve_path(config, config.get("pytorch", {}).get("cache_dir", "outputs/experiments/original_bands/cache"))
    for seed in requested_seeds:
        try:
            reused = seed in reuse_runs
            run_dir = reuse_runs[seed] if reused else output_root / f"seed_{seed}"
            if reused:
                required = [run_dir / "training_summary.json", run_dir / "validation_metrics.json", run_dir / "test_metrics.json", run_dir / "test_evaluation_complete.json"]
                missing = [str(path) for path in required if not path.exists()]
                if missing:
                    raise FileNotFoundError(f"Cannot reuse seed {seed}; missing completed-run files: {missing}")
                training = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
                validation = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
                test = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
            else:
                training = train_pytorch(config, run_dir, seed, args.device or config["training"].get("device", "auto"), args.max_epochs, args.num_workers)
                validation = evaluate_checkpoint(config, run_dir / "best_model.pt", cache_dir, "validation", args.device or config["training"].get("device", "auto"), args.num_workers)
                test = evaluate_checkpoint(config, run_dir / "best_model.pt", cache_dir, "test", args.device or config["training"].get("device", "auto"), args.num_workers)
                test["accuracy_wilson_95"] = list(wilson_interval(int(round(test["accuracy"] * test["n"])), test["n"]))
                (run_dir / "validation_metrics.json").write_text(json.dumps(validation, indent=2, default=str), encoding="utf-8")
                (run_dir / "test_metrics.json").write_text(json.dumps(test, indent=2, default=str), encoding="utf-8")
                (run_dir / "test_evaluation_complete.json").write_text(json.dumps({"status": "completed", "seed": seed, "checkpoint": str(run_dir / "best_model.pt")}, indent=2), encoding="utf-8")
            summary["completed"].append({
                "seed": seed,
                "accuracy": test["accuracy"],
                "balanced_accuracy": test["balanced_accuracy"],
                "macro_precision": test["macro_precision"],
                "macro_recall": test["macro_recall"],
                "macro_f1": test["macro_f1"],
                "weighted_f1": test["weighted_f1"],
                "cross_entropy_loss": test["cross_entropy_loss"],
                "matthews_correlation_coefficient": test["matthews_correlation_coefficient"],
                "cohen_kappa": test["cohen_kappa"],
                "training_seconds": training["training_seconds"],
                "inference_seconds": test.get("elapsed_seconds", 0.0),
                "parameter_count": training["parameter_count"],
                "best_epoch": training["best_epoch"],
                "epochs_ran": training["epochs_ran"],
                "stopping_reason": training["stopping_reason"],
                "reused_completed_run": reused,
                "run_dir": str(run_dir),
            })
        except Exception as error:
            summary["blocked"].append({"seed": seed, "reason": str(error), "traceback": traceback.format_exc()})
    rows = summary["completed"]
    summary["status"] = "completed" if len(rows) == len(requested_seeds) else ("partial" if rows else "blocked")
    summary["aggregate"] = aggregate_seed_metrics(rows, ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "cross_entropy_loss", "matthews_correlation_coefficient", "cohen_kappa", "training_seconds", "parameter_count"]) if rows else {"status": "not_available"}
    with (output_root / "per_seed_results.csv").open("w", newline="", encoding="utf-8") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    (output_root / "aggregate_metrics.json").write_text(json.dumps(summary["aggregate"], indent=2, default=str), encoding="utf-8")
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    plot_seed_results(rows, output_root / "figures")
    print(json.dumps({"status": summary["status"], "completed": len(rows), "blocked": len(summary["blocked"]), "output_root": str(output_root)}, indent=2))


if __name__ == "__main__":
    main()
