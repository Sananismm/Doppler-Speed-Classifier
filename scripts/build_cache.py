from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.cache import build_split_cache
from rigorous_study.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build normalized train/validation/test NumPy caches from a grouped manifest.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-rows-per-class-split", type=int, default=0)
    parser.add_argument("--chunksize", type=int, default=128)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else ROOT / config["reporting"]["output_root"] / "manifests" / "synthetic_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run build_manifests.py first.")
    manifest = pd.read_csv(manifest_path)
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / config["reporting"]["output_root"] / "cache"
    result = build_split_cache(config, manifest, output_dir, args.max_rows_per_class_split, args.chunksize)
    print(result)


if __name__ == "__main__":
    main()
