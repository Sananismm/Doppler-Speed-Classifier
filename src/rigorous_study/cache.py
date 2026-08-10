from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .preprocess import preprocess_iq


def build_split_cache(config: dict[str, Any], manifest: pd.DataFrame, output_dir: str | Path, max_rows_per_class_split: int = 0, chunksize: int = 128, requested_splits: tuple[str, ...] = ("train", "validation", "test")) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(config["project_root"]) / config["data"]["dataset_dir"]
    class_names = [item["class_name"] for item in config["data"]["classes"]]
    selected: dict[tuple[str, str], np.ndarray] = {}
    split_counts: dict[str, int] = {split: 0 for split in requested_splits}
    for class_name in class_names:
        class_manifest = manifest[manifest["synthetic_class"] == class_name]
        for split in split_counts:
            rows = class_manifest.loc[class_manifest["split"] == split, "output_row_index"].to_numpy(dtype=np.int64)
            if max_rows_per_class_split and len(rows) > max_rows_per_class_split:
                rng = np.random.default_rng(int(config["split"]["seed"]) + class_names.index(class_name))
                rows = np.sort(rng.choice(rows, size=max_rows_per_class_split, replace=False))
            selected[(class_name, split)] = rows
            split_counts[split] += int(len(rows))
    samples = int(config["data"]["input_samples"])
    maps = {}
    for split, count in split_counts.items():
        maps[split] = {
            "x": np.lib.format.open_memmap(output_dir / f"{split}_x.npy", mode="w+", dtype=np.float32, shape=(count, samples, 2)),
            "y": np.lib.format.open_memmap(output_dir / f"{split}_y.npy", mode="w+", dtype=np.int64, shape=(count,)),
            "source_frame_id": np.lib.format.open_memmap(output_dir / f"{split}_source_frame_id.npy", mode="w+", dtype=np.int64, shape=(count,)),
        }
    offsets = {split: 0 for split in split_counts}
    for class_id, class_name in enumerate(class_names):
        csv_path = dataset_dir / class_name / f"{class_name}_iq_interleaved.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        selected_by_row = {int(row): split for split in split_counts for row in selected[(class_name, split)]}
        frame_by_row = {int(row.output_row_index): int(row.original_frame_id) for row in manifest[manifest["synthetic_class"] == class_name].itertuples() if int(row.output_row_index) in selected_by_row}
        processed = 0
        for chunk in pd.read_csv(csv_path, chunksize=chunksize, dtype=np.float32):
            indices = chunk.index.to_numpy(dtype=np.int64)
            wanted = [position for position, row_index in enumerate(indices) if int(row_index) in selected_by_row]
            if wanted:
                values = chunk.to_numpy(dtype=np.float32, copy=False)[wanted]
                batch = preprocess_iq(values, remove_dc=bool(config["preprocessing"]["remove_dc"]), normalize_rms=bool(config["preprocessing"]["normalize_rms"]), epsilon=float(config["preprocessing"].get("epsilon", 1e-12)))
                for local, position in enumerate(wanted):
                    row_index = int(indices[position])
                    split = selected_by_row[row_index]
                    write = offsets[split]
                    maps[split]["x"][write] = batch[local]
                    maps[split]["y"][write] = class_id
                    maps[split]["source_frame_id"][write] = frame_by_row[row_index]
                    offsets[split] += 1
            processed += len(chunk)
        if processed == 0:
            raise RuntimeError(f"No rows were read from {csv_path}")
    for split in split_counts:
        for value in maps[split].values():
            value.flush()
        if offsets[split] != split_counts[split]:
            raise AssertionError(f"Cache count mismatch for {split}: {offsets[split]} != {split_counts[split]}")
    metadata = {"split_counts": split_counts, "input_shape": [samples, 2], "config": config, "source": "generated class CSVs selected by grouped manifest"}
    (output_dir / "cache_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return metadata


def load_split_cache(cache_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    cache_dir = Path(cache_dir)
    return np.load(cache_dir / f"{split}_x.npy", mmap_mode="r"), np.load(cache_dir / f"{split}_y.npy", mmap_mode="r")
