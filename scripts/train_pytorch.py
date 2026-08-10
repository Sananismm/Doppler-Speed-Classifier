from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.cache import build_split_cache
from rigorous_study.config import load_config, resolve_path
from rigorous_study.metadata import make_run_metadata, write_run_metadata
from rigorous_study.pytorch_pipeline import (
    device_metadata,
    evaluate_checkpoint,
    package_versions,
    select_device,
    torch_available,
    train_pytorch,
)


def plot_history(run_dir: Path) -> list[str]:
    history_path = run_dir / "training_history.json"
    if not history_path.exists():
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return []
    history = json.loads(history_path.read_text(encoding="utf-8"))
    epochs = [row["epoch"] for row in history]
    figures = []
    plots = [
        ("loss", ["train_loss", "val_loss"], ["Train loss", "Validation loss"]),
        ("accuracy", ["train_accuracy", "val_accuracy"], ["Train accuracy", "Validation accuracy"]),
        ("macro_f1", ["train_macro_f1", "val_macro_f1"], ["Train macro-F1", "Validation macro-F1"]),
        ("learning_rate", ["learning_rate"], ["Learning rate"]),
        ("epoch_duration", ["epoch_seconds"], ["Epoch duration (s)"]),
        ("gpu_memory", ["peak_gpu_memory_bytes"], ["Peak GPU memory (GiB)"]),
    ]
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for name, columns, labels in plots:
        fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
        for column, label in zip(columns, labels):
            values = [row.get(column, 0.0) for row in history]
            if column == "peak_gpu_memory_bytes":
                values = [float(value) / (1024**3) for value in values]
            ax.plot(epochs, values, marker="o", linewidth=1.8, markersize=3, label=label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(labels[0])
        ax.grid(alpha=0.25)
        if len(columns) > 1:
            ax.legend()
        fig.savefig(figure_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(figure_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        figures.append(name)
    return figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the improved 1D CNN with PyTorch, CUDA AMP, validation-only checkpoint selection, and protected test evaluation.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "improved_cnn.json"))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--manifest", default=None, help="Manifest used only if the preprocessed cache must be built.")
    args = parser.parse_args()
    if not torch_available():
        raise SystemExit("PyTorch is unavailable. Install a CUDA-enabled PyTorch build before running this script.")
    config = load_config(args.config)
    config = copy.deepcopy(config)
    config["training"]["seed"] = int(args.seed)
    device_request = args.device or config["training"].get("device", "auto")
    device = select_device(device_request)
    output_root = resolve_path(config, config.get("pytorch", {}).get("output_root", "outputs/gpu_training"))
    run_dir = Path(args.run_dir) if args.run_dir else output_root / (args.run_name or f"improved_cnn_seed_{args.seed}")
    cache_dir = Path(args.cache_dir) if args.cache_dir else resolve_path(config, config.get("pytorch", {}).get("cache_dir", "outputs/experiments/original_bands/cache"))
    if not (cache_dir / "train_x.npy").exists():
        manifest_path = Path(args.manifest) if args.manifest else resolve_path(config, "outputs/experiments/original_bands/manifests/synthetic_manifest.csv")
        if not manifest_path.exists():
            raise FileNotFoundError(f"Training cache and fallback manifest are missing: {cache_dir}, {manifest_path}")
        import pandas as pd
        build_split_cache(config, pd.read_csv(manifest_path), cache_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    hardware = device_metadata(device, bool(config["training"].get("mixed_precision", True)))
    (run_dir / "config_snapshot.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": "starting", **hardware, "seed": args.seed, "run_dir": str(run_dir)}, indent=2))
    result = train_pytorch(config, run_dir, args.seed, device_request, args.max_epochs, args.num_workers)
    validation_metrics = evaluate_checkpoint(config, run_dir / "best_model.pt", cache_dir, "validation", device_request, args.num_workers)
    (run_dir / "validation_metrics.json").write_text(json.dumps(validation_metrics, indent=2, default=str), encoding="utf-8")
    figures = plot_history(run_dir)
    result["figures"] = figures
    result["packages"] = package_versions()
    result["validation_metrics"] = validation_metrics
    dataset_path = resolve_path(config, config["data"]["source_h5"])
    metadata = make_run_metadata(config, run_dir, dataset_path, {"seed": args.seed, "model_name": "ImprovedCNN1D", "training": result, "hardware": hardware, "packages": result["packages"]})
    write_run_metadata(run_dir / "run_metadata.json", metadata)
    print(json.dumps({"status": "completed", "run_dir": str(run_dir), "best_epoch": result["best_epoch"], "epochs_ran": result["epochs_ran"], "validation_accuracy": validation_metrics["accuracy"], "validation_macro_f1": validation_metrics["macro_f1"], "device": hardware}, indent=2, default=str))


if __name__ == "__main__":
    main()
