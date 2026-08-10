from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.cache import build_split_cache, load_split_cache
from rigorous_study.config import load_config
from rigorous_study.metadata import make_run_metadata, write_run_metadata
from rigorous_study.models import build_cnn_improved, build_cnn_original_reproduced, train_model


def train_one(config_path: str | Path, model_name: str, seed: int, run_dir: str | Path, manifest_path: str | Path | None = None, cache_dir: str | Path | None = None, max_rows_per_class_split: int = 0, epochs_override: int | None = None) -> dict:
    config = load_config(config_path)
    if epochs_override is not None:
        config["training"]["epochs"] = int(epochs_override)
    run_dir = Path(run_dir)
    cache_dir = Path(cache_dir) if cache_dir else run_dir / "cache"
    manifest_path = Path(manifest_path) if manifest_path else run_dir.parent / "manifests" / "synthetic_manifest.csv"
    if not (cache_dir / "train_x.npy").exists():
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        manifest = pd.read_csv(manifest_path)
        build_split_cache(config, manifest, cache_dir, max_rows_per_class_split=max_rows_per_class_split)
    x_train, y_train = load_split_cache(cache_dir, "train")
    x_val, y_val = load_split_cache(cache_dir, "validation")
    model_builder = build_cnn_improved if model_name == "cnn_improved" else build_cnn_original_reproduced
    model = model_builder((int(x_train.shape[1]), int(x_train.shape[2])), len(config["data"]["classes"]), config)
    result = train_model(model, x_train, y_train, x_val, y_val, run_dir, seed, config)
    metadata = make_run_metadata(config, run_dir, Path(config["project_root"]) / config["data"]["source_h5"], {"seed": seed, "model_name": model_name, "training": result})
    write_run_metadata(run_dir / "run_metadata.json", metadata)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one reproducible CNN run using a grouped train/validation/test cache.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--model", choices=["cnn_original_reproduced", "cnn_improved"], default="cnn_improved")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-rows-per-class-split", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    root = ROOT / config["reporting"]["output_root"]
    run_dir = Path(args.run_dir) if args.run_dir else root / "runs" / f"{args.model}_seed_{args.seed}"
    result = train_one(args.config, args.model, args.seed, run_dir, args.manifest, args.cache_dir, args.max_rows_per_class_split, args.epochs)
    print(json.dumps({"status": "completed", "run_dir": str(run_dir), "result": result}, indent=2, default=str))


if __name__ == "__main__":
    main()
