from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import load_config
from rigorous_study.splitting import assert_no_frame_leakage


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated metadata, grouped manifests, and normalized caches.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = pd.read_csv(args.manifest)
    required = {"original_frame_id", "split", "synthetic_class", "synthetic_class_id", "applied_doppler_shift_hz", "random_seed"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise AssertionError(f"Manifest missing required columns: {missing}")
    assert_no_frame_leakage(manifest)
    if manifest["original_frame_id"].duplicated().sum() == len(manifest):
        raise AssertionError("Manifest contains no usable frame structure")
    if not np.isfinite(pd.to_numeric(manifest["applied_doppler_shift_hz"], errors="coerce")).all():
        raise AssertionError("Manifest contains non-finite Doppler values")
    report = {
        "status": "ok",
        "rows": int(len(manifest)),
        "unique_original_frames": int(manifest["original_frame_id"].nunique()),
        "rows_by_split": manifest.groupby("split").size().to_dict(),
        "unique_frames_by_split": manifest.groupby("split")["original_frame_id"].nunique().to_dict(),
        "class_counts": {f"{split}/{name}": int(count) for (split, name), count in manifest.groupby(["split", "synthetic_class"]).size().items()},
        "cfo_metadata_warning": "The current source metadata audit reports CFO values of zero; independent CFO robustness must therefore be simulated.",
        "cache": None,
    }
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache = {}
        for split in ("train", "validation", "test"):
            x_path = cache_dir / f"{split}_x.npy"
            y_path = cache_dir / f"{split}_y.npy"
            source_path = cache_dir / f"{split}_source_frame_id.npy"
            if not (x_path.exists() and y_path.exists() and source_path.exists()):
                raise AssertionError(f"Missing cache artifacts for split {split}")
            x = np.load(x_path, mmap_mode="r")
            y = np.load(y_path, mmap_mode="r")
            source = np.load(source_path, mmap_mode="r")
            if x.shape[0] != y.shape[0] or y.shape[0] != source.shape[0]:
                raise AssertionError(f"Cache length mismatch for split {split}")
            if x.ndim != 3 or x.shape[2] != 2:
                raise AssertionError(f"Unexpected input shape for split {split}: {x.shape}")
            if not np.isfinite(x[: min(256, len(x))]).all():
                raise AssertionError(f"Non-finite values in cache split {split}")
            cache[split] = {"shape": list(x.shape), "unique_source_frames": int(np.unique(source).size), "class_counts": np.bincount(y.astype(int), minlength=len(config["data"]["classes"])).tolist()}
        report["cache"] = cache
    output = Path(args.output) if args.output else Path(args.manifest).with_name("dataset_validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
