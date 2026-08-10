from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import load_config
from rigorous_study.signal import generate_variant
from rigorous_study.splitting import grouped_frame_split


def load_vector(handle, name: str) -> np.ndarray | None:
    if name not in handle:
        return None
    array = np.asarray(handle[name]).reshape(-1)
    return array


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Doppler CSVs only after assigning grouped source-frame splits.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--packets-per-device", type=int, default=1000)
    parser.add_argument("--direction-mode", choices=["balanced", "mixed", "towards", "away"], default="balanced")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        import h5py
    except ModuleNotFoundError as error:
        raise RuntimeError("Synthetic generation requires h5py; install requirements.txt") from error
    source_h5 = Path(config["project_root"]) / config["data"]["source_h5"]
    if not source_h5.exists():
        raise FileNotFoundError(source_h5)
    seed = int(config["split"].get("seed", 42) if args.seed is None else args.seed)
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / config["reporting"]["output_root"] / "generated_after_split"
    with h5py.File(source_h5, "r") as handle:
        data = handle["data"]
        labels = load_vector(handle, "label")
        if data.ndim != 2 or data.shape[1] % 2:
            raise AssertionError(f"Expected 2D interleaved data, got {data.shape}")
        frame_ids = np.arange(data.shape[0], dtype=np.int64)
        if labels is None:
            labels = np.full(len(frame_ids), -1, dtype=int)
        selected = []
        for device in sorted(np.unique(labels)):
            candidates = frame_ids[labels == device]
            if args.packets_per_device > len(candidates):
                raise ValueError(f"Requested {args.packets_per_device} packets for device {device}, only {len(candidates)} available")
            selected.extend(candidates[: args.packets_per_device].tolist())
        selected = np.asarray(selected, dtype=np.int64)
        assignment = grouped_frame_split(selected, float(config["split"]["train_fraction"]), float(config["split"]["validation_fraction"]), float(config["split"]["test_fraction"]), seed)
        source_manifest = pd.DataFrame({"original_frame_id": selected, "source_device_id": labels[selected], "split": [assignment[int(frame)] for frame in selected], "random_seed": seed})
        output_dir.mkdir(parents=True, exist_ok=True)
        source_manifest.to_csv(output_dir / "source_frame_manifest.csv", index=False)
        if args.dry_run:
            print(json.dumps({"status": "dry_run", "source_frames": int(len(selected)), "split_counts": source_manifest["split"].value_counts().to_dict(), "output_dir": str(output_dir)}, indent=2))
            return
        rows = []
        for class_cfg in config["data"]["classes"]:
            class_name = class_cfg["class_name"]
            class_dir = output_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            iq_path = class_dir / f"{class_name}_iq_interleaved.csv"
            metadata_path = class_dir / f"{class_name}_metadata.csv"
            with iq_path.open("w", newline="", encoding="utf-8") as iq_handle:
                writer = csv.writer(iq_handle)
                writer.writerow([f"iq_{i:05d}" for i in range(data.shape[1])])
                class_rows = []
                for output_index, frame_id in enumerate(selected):
                    row = np.asarray(data[int(frame_id), :], dtype=np.float32)
                    iq = row[0::2] + 1j * row[1::2]
                    rng = np.random.default_rng(seed + int(class_cfg["class_id"]) * 100003 + int(output_index))
                    shifted, details = generate_variant(iq, class_cfg, rng, float(config["data"]["sample_rate_hz"]), float(config["data"]["carrier_frequency_hz"]), args.direction_mode)
                    interleaved = np.empty(data.shape[1], dtype=np.float32)
                    interleaved[0::2] = shifted.real
                    interleaved[1::2] = shifted.imag
                    writer.writerow(interleaved.tolist())
                    class_rows.append({"output_row_index": output_index, "original_frame_index": int(frame_id), "original_device_label": int(labels[frame_id]), "class_id": class_cfg["class_id"], "class_name": class_name, "sampled_velocity_kmh": details["sampled_velocity_kmh"], "direction_sign": details["direction_sign"], "fd_abs_hz": details["fd_abs_hz"], "fd_signed_hz": details["fd_signed_hz"], "split": assignment[int(frame_id)], "random_seed": seed})
                rows.extend(class_rows)
            pd.DataFrame(class_rows).to_csv(metadata_path, index=False)
        pd.DataFrame(rows).to_csv(output_dir / "synthetic_manifest.csv", index=False)
    print(json.dumps({"status": "completed", "output_dir": str(output_dir), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
