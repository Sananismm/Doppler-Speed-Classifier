from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import load_config, resolve_path
from rigorous_study.pytorch_pipeline import ImprovedCNN1D, MemmapSplitDataset, device_metadata, make_loader, model_parameter_count, select_device, set_reproducibility, torch_available, _autocast, _make_scaler, _model_input


def benchmark_one(config: dict, cache_dir: Path, device_name: str, workers: int, batch_size: int, batches: int, seed: int) -> dict:
    import torch
    device = select_device(device_name)
    set_reproducibility(seed, bool(config["training"].get("deterministic", True)))
    dataset = MemmapSplitDataset(cache_dir, "train")
    loader = make_loader(dataset, batch_size, True, workers, seed, device.type == "cuda")
    model = ImprovedCNN1D(2, len(config["data"]["classes"]), float(config["training"].get("dropout_rate", 0.4))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["training"].get("learning_rate", 1e-3)), weight_decay=float(config["training"].get("weight_decay", 1e-4)))
    criterion = torch.nn.CrossEntropyLoss()
    amp_enabled = bool(config["training"].get("mixed_precision", True)) and device.type == "cuda"
    scaler = _make_scaler(device, amp_enabled)
    data_wait = transfer = forward = backward = step = 0.0
    samples = 0
    started = time.perf_counter()
    iterator = iter(loader)
    model.train()
    try:
        for _ in range(int(batches)):
            wait_started = time.perf_counter()
            batch_x, batch_y = next(iterator)
            data_wait += time.perf_counter() - wait_started
            transfer_started = time.perf_counter()
            batch_x = _model_input(batch_x, device)
            batch_y = batch_y.to(device, non_blocking=(device.type == "cuda"))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            transfer += time.perf_counter() - transfer_started
            optimizer.zero_grad(set_to_none=True)
            forward_started = time.perf_counter()
            with _autocast(device, amp_enabled):
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            forward += time.perf_counter() - forward_started
            backward_started = time.perf_counter()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"].get("gradient_clipping", 1.0)))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            backward += time.perf_counter() - backward_started
            step_started = time.perf_counter()
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step += time.perf_counter() - step_started
            samples += int(batch_y.shape[0])
    finally:
        # Explicitly close spawned workers after every case.  Without this,
        # Windows may report truncated pickle data during interpreter exit
        # when the benchmark immediately starts the next worker configuration.
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown) and hasattr(iterator, "_workers_status"):
            shutdown()
    elapsed = time.perf_counter() - started
    return {
        "device_request": device_name,
        "selected_device": str(device),
        "num_workers": int(workers),
        "batch_size": int(batch_size),
        "batches": int(batches),
        "samples": int(samples),
        "seconds": float(elapsed),
        "seconds_per_batch": float(elapsed / max(batches, 1)),
        "samples_per_second": float(samples / max(elapsed, 1e-12)),
        "estimated_full_epoch_seconds": float(len(dataset) / max(samples / max(elapsed, 1e-12), 1e-12)),
        "data_loading_seconds": float(data_wait),
        "host_to_device_seconds": float(transfer),
        "forward_seconds": float(forward),
        "backward_seconds": float(backward),
        "optimizer_seconds": float(step),
        "data_loading_fraction": float(data_wait / max(elapsed, 1e-12)),
        "compute_fraction": float((forward + backward + step) / max(elapsed, 1e-12)),
        "parameter_count": model_parameter_count(model),
        "device_metadata": device_metadata(device, amp_enabled),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark identical PyTorch batches across DataLoader worker counts and CPU/CUDA devices.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "improved_cnn.json"))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--devices", default="cpu,cuda", help="Comma-separated devices; unavailable devices are recorded as blocked.")
    parser.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4, 8])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = Path(args.output) if args.output else ROOT / "outputs" / "gpu_training" / "dataloader_benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not torch_available():
        result = {"status": "blocked", "reason": "PyTorch is not installed or importable", "results": []}
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    config = load_config(args.config)
    cache_dir = Path(args.cache_dir) if args.cache_dir else resolve_path(config, config.get("pytorch", {}).get("cache_dir", "outputs/experiments/original_bands/cache"))
    result = {"status": "completed", "config": str(Path(args.config).resolve()), "results": [], "blocked": []}
    for device in [item.strip() for item in args.devices.split(",") if item.strip()]:
        for workers in args.workers:
            try:
                result["results"].append(benchmark_one(config, cache_dir, device, workers, args.batch_size, args.batches, args.seed))
            except Exception as error:
                result["blocked"].append({"device": device, "num_workers": workers, "reason": str(error)})
    output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (output.with_suffix(".md")).write_text("# DataLoader benchmark\n\n```json\n" + json.dumps(result, indent=2, default=str) + "\n```\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "completed_cases": len(result["results"]), "blocked_cases": len(result["blocked"]), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
