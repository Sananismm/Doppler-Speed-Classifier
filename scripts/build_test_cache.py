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
    parser = argparse.ArgumentParser(description="Build only the untouched test cache from a grouped manifest.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chunksize", type=int, default=256)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = pd.read_csv(args.manifest)
    result = build_split_cache(config, manifest, args.output_dir, chunksize=args.chunksize, requested_splits=("test",))
    print(result)


if __name__ == "__main__":
    main()
