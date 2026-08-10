from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import calibration_metrics, classification_metrics, confidence_analysis

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    _TORCH_IMPORT_ERROR: Exception | None = None
except Exception as error:  # pragma: no cover - exercised only when the optional runtime is unavailable
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]
    _TORCH_IMPORT_ERROR = error


def torch_available() -> bool:
    return torch is not None


def require_torch():
    if torch is None:
        detail = f" ({_TORCH_IMPORT_ERROR})" if _TORCH_IMPORT_ERROR else ""
        raise RuntimeError(f"PyTorch is not installed or could not be imported{detail}. Install the PyTorch requirement before running the GPU pipeline.")
    return torch


def select_device(requested: str = "auto"):
    torch_module = require_torch()
    requested = str(requested).lower()
    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError("device must be one of: auto, cuda, cpu")
    available = bool(torch_module.cuda.is_available())
    if requested == "cuda" and not available:
        raise RuntimeError("CUDA was explicitly requested, but torch.cuda.is_available() is false. Install a CUDA-enabled PyTorch build and verify the NVIDIA driver.")
    if requested == "auto":
        requested = "cuda" if available else "cpu"
    return torch_module.device(requested)


def set_reproducibility(seed: int, deterministic: bool = True) -> None:
    torch_module = require_torch()
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch_module.manual_seed(seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)
    if deterministic:
        torch_module.use_deterministic_algorithms(True, warn_only=True)
        torch_module.backends.cudnn.deterministic = True
        torch_module.backends.cudnn.benchmark = False


def worker_seed(worker_id: int) -> None:
    torch_module = require_torch()
    worker_seed_value = torch_module.initial_seed() % (2**32)
    np.random.seed(worker_seed_value)
    random.seed(worker_seed_value)


class MemmapSplitDataset(Dataset):
    """Read a preprocessed split lazily without copying the full cache into RAM."""

    def __init__(self, cache_dir: str | Path, split: str):
        if torch is None:
            require_torch()
        cache_dir = Path(cache_dir)
        self.x_path = cache_dir / f"{split}_x.npy"
        self.y_path = cache_dir / f"{split}_y.npy"
        self.source_frame_id_path = cache_dir / f"{split}_source_frame_id.npy"
        # Do not pickle the open memmaps when Windows starts DataLoader
        # workers with ``spawn``.  Pickling a multi-gigabyte memmap can fail
        # with truncated-pickle/invalid-argument errors.  Workers reopen the
        # files lazily through ``_open_arrays`` instead.
        self.x = None
        self.y = None
        self.source_frame_id = None
        x = np.load(self.x_path, mmap_mode="r")
        y = np.load(self.y_path, mmap_mode="r")
        self.length = int(len(y))
        self.x_shape = tuple(int(value) for value in x.shape)
        if x.ndim != 3 or x.shape[2] != 2:
            raise ValueError(f"Expected cache shape [N, samples, 2], found {x.shape}")
        if len(x) != len(y):
            raise ValueError(f"Cache length mismatch for {split}: {len(x)} != {len(y)}")

    def _open_arrays(self) -> None:
        if self.x is None:
            self.x = np.load(self.x_path, mmap_mode="r")
            self.y = np.load(self.y_path, mmap_mode="r")
            self.source_frame_id = np.load(self.source_frame_id_path, mmap_mode="r") if self.source_frame_id_path.exists() else None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["x"] = None
        state["y"] = None
        state["source_frame_id"] = None
        return state

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        self._open_arrays()
        # Returning NumPy arrays lets the default collate function create one
        # contiguous batch tensor, which is more efficient than converting each
        # individual sample to a Torch tensor in the worker.
        # ``np.load(..., mmap_mode="r")`` returns a read-only view.  The
        # default PyTorch collate path may otherwise warn when it wraps that
        # view into a tensor.  Make only the individual sample writable; the
        # complete cache remains memory-mapped and is not copied into RAM.
        return np.array(self.x[index], dtype=np.float32, copy=True), np.int64(self.y[index])


def make_loader(dataset: MemmapSplitDataset, batch_size: int, shuffle: bool, num_workers: int, seed: int, pin_memory: bool):
    torch_module = require_torch()
    generator = torch_module.Generator()
    generator.manual_seed(int(seed))
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "drop_last": False,
        "generator": generator,
    }
    if int(num_workers) > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
        kwargs["worker_init_fn"] = worker_seed
        # Be explicit on Windows.  This keeps the benchmark and normal
        # training behavior consistent with the platform's supported worker
        # start method instead of relying on an implicit context.
        kwargs["multiprocessing_context"] = "spawn"
    return DataLoader(**kwargs)


if nn is not None:
    class ResidualBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dropout: float):
            super().__init__()
            padding = kernel_size // 2
            self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
            self.bn1 = nn.BatchNorm1d(out_channels)
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, bias=False)
            self.bn2 = nn.BatchNorm1d(out_channels)
            self.skip = nn.Conv1d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
            self.pool = nn.MaxPool1d(2)
            self.dropout = nn.Dropout1d(float(dropout))
            self.activation = nn.SiLU()

        def forward(self, x):
            residual = self.skip(x)
            x = self.activation(self.bn1(self.conv1(x)))
            x = self.bn2(self.conv2(x))
            x = self.activation(x + residual)
            return self.dropout(self.pool(x))


    class ImprovedCNN1D(nn.Module):
        def __init__(self, input_channels: int = 2, num_classes: int = 6, dropout: float = 0.4):
            super().__init__()
            channels = [32, 64, 96]
            kernels = [9, 7, 5]
            blocks = []
            in_channels = input_channels
            for out_channels, kernel in zip(channels, kernels):
                blocks.append(ResidualBlock(in_channels, out_channels, kernel, 0.15))
                in_channels = out_channels
            self.blocks = nn.Sequential(*blocks)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels, 64),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            if x.ndim != 3:
                raise ValueError(f"Expected [batch, samples, channels] or [batch, channels, samples], found {tuple(x.shape)}")
            if x.shape[-1] == 2:
                x = x.transpose(1, 2)
            x = self.blocks(x)
            return self.classifier(self.pool(x))
else:  # pragma: no cover - placeholder for a missing optional dependency
    class ImprovedCNN1D:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            require_torch()


def model_parameter_count(model: Any) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def device_metadata(device, mixed_precision: bool) -> dict[str, Any]:
    torch_module = require_torch()
    result: dict[str, Any] = {
        "python_torch_version": str(torch_module.__version__),
        "cuda_version_used_by_torch": str(torch_module.version.cuda),
        "cuda_available": bool(torch_module.cuda.is_available()),
        "selected_device": str(device),
        "mixed_precision_enabled": bool(mixed_precision and device.type == "cuda"),
    }
    if device.type == "cuda":
        properties = torch_module.cuda.get_device_properties(device)
        result.update({
            "gpu_name": torch_module.cuda.get_device_name(device),
            "gpu_compute_capability": f"{properties.major}.{properties.minor}",
            "gpu_memory_bytes": int(properties.total_memory),
            "gpu_memory_gib": float(properties.total_memory / (1024**3)),
        })
    else:
        result.update({"gpu_name": None, "gpu_compute_capability": None, "gpu_memory_bytes": None, "gpu_memory_gib": None})
    return result


def _autocast(device, enabled: bool):
    torch_module = require_torch()
    if enabled and device.type == "cuda":
        return torch_module.autocast(device_type="cuda", dtype=torch_module.float16)
    return nullcontext()


def _make_scaler(device, enabled: bool):
    torch_module = require_torch()
    if device.type != "cuda":
        return torch_module.amp.GradScaler("cuda", enabled=False)
    try:
        return torch_module.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # compatibility with older PyTorch releases
        return torch_module.cuda.amp.GradScaler(enabled=enabled)


def _model_input(batch_x, device):
    x = batch_x.to(device, non_blocking=(device.type == "cuda"))
    if x.ndim == 3 and x.shape[-1] == 2:
        x = x.transpose(1, 2).contiguous()
    return x


def run_epoch(model, loader, criterion, device, n_classes: int, optimizer=None, scaler=None, mixed_precision: bool = False, gradient_clipping: float = 0.0, collect_outputs: bool = False) -> dict[str, Any]:
    torch_module = require_torch()
    is_train = optimizer is not None
    model.train(is_train)
    if device.type == "cuda":
        torch_module.cuda.reset_peak_memory_stats(device)
        torch_module.cuda.synchronize(device)
    total_loss = 0.0
    total_count = 0
    true_values: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    probability_values: list[np.ndarray] = []
    data_wait = 0.0
    transfer_time = 0.0
    forward_time = 0.0
    backward_time = 0.0
    optimizer_time = 0.0
    overall_started = time.perf_counter()
    loop_start = overall_started
    context = torch_module.enable_grad() if is_train else torch_module.no_grad()
    with context:
        for batch_x, batch_y in loader:
            batch_ready = time.perf_counter()
            data_wait += batch_ready - loop_start
            transfer_started = time.perf_counter()
            batch_x = _model_input(batch_x, device)
            batch_y = batch_y.to(device, non_blocking=(device.type == "cuda"))
            if device.type == "cuda":
                torch_module.cuda.synchronize(device)
            transfer_time += time.perf_counter() - transfer_started
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            forward_started = time.perf_counter()
            with _autocast(device, mixed_precision):
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
            if device.type == "cuda":
                torch_module.cuda.synchronize(device)
            forward_time += time.perf_counter() - forward_started
            if is_train:
                backward_started = time.perf_counter()
                scaler.scale(loss).backward()
                if gradient_clipping > 0:
                    scaler.unscale_(optimizer)
                    torch_module.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clipping))
                if device.type == "cuda":
                    torch_module.cuda.synchronize(device)
                backward_time += time.perf_counter() - backward_started
                optimizer_started = time.perf_counter()
                scaler.step(optimizer)
                scaler.update()
                if device.type == "cuda":
                    torch_module.cuda.synchronize(device)
                optimizer_time += time.perf_counter() - optimizer_started
            batch_size = int(batch_y.shape[0])
            total_loss += float(loss.detach().float().cpu().item()) * batch_size
            total_count += batch_size
            batch_probabilities = torch_module.softmax(logits.detach().float(), dim=1)
            predictions.append(batch_probabilities.argmax(dim=1).cpu().numpy())
            probability_values.append(batch_probabilities.cpu().numpy())
            true_values.append(batch_y.detach().cpu().numpy())
            loop_start = time.perf_counter()
    y_true = np.concatenate(true_values) if true_values else np.empty(0, dtype=np.int64)
    y_pred = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.int64)
    probabilities = np.concatenate(probability_values) if probability_values else np.empty((0, n_classes), dtype=np.float32)
    metrics = classification_metrics(y_true, y_pred, n_classes, probabilities=probabilities)
    elapsed_seconds = time.perf_counter() - overall_started
    metrics.update({
        "loss": float(total_loss / max(total_count, 1)),
        "cross_entropy_loss": float(total_loss / max(total_count, 1)),
        "data_wait_seconds": float(data_wait),
        "host_to_device_seconds": float(transfer_time),
        "forward_seconds": float(forward_time),
        "backward_seconds": float(backward_time),
        "optimizer_seconds": float(optimizer_time),
        "samples": int(total_count),
        "elapsed_seconds": float(elapsed_seconds),
        "samples_per_second": float(total_count / max(elapsed_seconds, 1e-12)),
        "peak_gpu_memory_bytes": int(torch_module.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
    })
    if collect_outputs:
        metrics["_y_true"] = y_true
        metrics["_y_pred"] = y_pred
        metrics["_probabilities"] = probabilities
    return metrics


def _checkpoint_payload(model, optimizer, scheduler, scaler, epoch: int, best_metric: float, config: dict[str, Any], seed: int, device_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "best_validation_metric": float(best_metric),
        "config": config,
        "seed": int(seed),
        "class_names": config["data"]["class_names"],
        "input_dimensions": {"samples": int(config["data"]["input_samples"]), "channels": 2},
        "model_architecture": "ImprovedCNN1D",
        "device_metadata": device_info,
    }


def save_history(history: list[dict[str, Any]], run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    fieldnames = list(history[0].keys())
    with (run_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    (run_dir / "training_history.json").write_text(json.dumps(history, indent=2, default=str), encoding="utf-8")


def train_pytorch(config: dict[str, Any], run_dir: str | Path, seed: int, device_request: str = "auto", max_epochs: int | None = None, num_workers: int | None = None) -> dict[str, Any]:
    torch_module = require_torch()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    training = config["training"]
    device = select_device(device_request or training.get("device", "auto"))
    deterministic = bool(training.get("deterministic", True))
    set_reproducibility(seed, deterministic)
    mixed_precision = bool(training.get("mixed_precision", True)) and device.type == "cuda"
    device_info = device_metadata(device, mixed_precision)
    cache_dir = Path(config.get("pytorch", {}).get("cache_dir", "outputs/experiments/original_bands/cache"))
    train_dataset = MemmapSplitDataset(cache_dir, "train")
    validation_dataset = MemmapSplitDataset(cache_dir, "validation")
    workers = int(training.get("num_workers", 0) if num_workers is None else num_workers)
    batch_size = int(training.get("batch_size", 128))
    train_loader = make_loader(train_dataset, batch_size, True, workers, seed, device.type == "cuda")
    validation_loader = make_loader(validation_dataset, batch_size, False, workers, seed + 1, device.type == "cuda")
    model = ImprovedCNN1D(2, len(config["data"]["classes"]), float(training.get("dropout_rate", 0.4))).to(device)
    optimizer = torch_module.optim.AdamW(model.parameters(), lr=float(training.get("learning_rate", 1e-3)), weight_decay=float(training.get("weight_decay", 1e-4)))
    monitor_metric = str(training.get("monitor_metric", "val_macro_f1"))
    monitor_mode = str(training.get("monitor_mode", "max"))
    scheduler_config = training.get("scheduler", {})
    scheduler = torch_module.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=monitor_mode,
        factor=float(scheduler_config.get("factor", 0.5)),
        patience=int(scheduler_config.get("patience", 2)),
        min_lr=float(scheduler_config.get("min_lr", 1e-6)),
    )
    scaler = _make_scaler(device, mixed_precision)
    criterion = torch_module.nn.CrossEntropyLoss()
    epochs = int(max_epochs if max_epochs is not None else training.get("max_epochs", 40))
    patience = int(training.get("early_stopping_patience", 6))
    min_delta = float(training.get("early_stopping_min_delta", 0.001))
    gradient_clipping = float(training.get("gradient_clipping", 1.0))
    best_metric = -math.inf if monitor_mode == "max" else math.inf
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        train_metrics = run_epoch(model, train_loader, criterion, device, len(config["data"]["classes"]), optimizer, scaler, mixed_precision, gradient_clipping)
        validation_metrics = run_epoch(model, validation_loader, criterion, device, len(config["data"]["classes"]), None, None, mixed_precision, 0.0)
        monitor_value = float(validation_metrics["macro_f1"] if monitor_metric == "val_macro_f1" else validation_metrics["loss"])
        scheduler.step(monitor_value)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": validation_metrics["loss"],
            "val_accuracy": validation_metrics["accuracy"],
            "val_macro_f1": validation_metrics["macro_f1"],
            "learning_rate": learning_rate,
            "epoch_seconds": float(time.perf_counter() - epoch_started),
            "peak_gpu_memory_bytes": int(max(train_metrics["peak_gpu_memory_bytes"], validation_metrics["peak_gpu_memory_bytes"])),
            "train_data_wait_seconds": train_metrics["data_wait_seconds"],
            "train_host_to_device_seconds": train_metrics["host_to_device_seconds"],
            "train_forward_seconds": train_metrics["forward_seconds"],
            "train_backward_seconds": train_metrics["backward_seconds"],
            "train_optimizer_seconds": train_metrics["optimizer_seconds"],
            "monitor_value": monitor_value,
        }
        history.append(record)
        improved = (monitor_value > best_metric + min_delta) if monitor_mode == "max" else (monitor_value < best_metric - min_delta)
        if improved or epoch == 1:
            best_metric = monitor_value
            best_epoch = epoch
            stale_epochs = 0
            torch_module.save(_checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best_metric, config, seed, device_info), run_dir / "best_model.pt")
        else:
            stale_epochs += 1
        torch_module.save(_checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best_metric, config, seed, device_info), run_dir / "last_model.pt")
        save_history(history, run_dir)
        print(json.dumps({"epoch": epoch, "train_loss": record["train_loss"], "val_loss": record["val_loss"], "val_macro_f1": record["val_macro_f1"], "learning_rate": learning_rate, "peak_gpu_memory_bytes": record["peak_gpu_memory_bytes"]}, separators=(",", ":")))
        if stale_epochs >= patience:
            break
    total_seconds = time.perf_counter() - started
    checkpoint = torch_module.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_final = run_epoch(model, validation_loader, criterion, device, len(config["data"]["classes"]), None, None, mixed_precision, 0.0)
    result = {
        "status": "completed",
        "run_dir": str(run_dir),
        "checkpoint": str(run_dir / "best_model.pt"),
        "best_epoch": int(best_epoch),
        "epochs_ran": len(history),
        "stopping_reason": "early_stopping" if len(history) < epochs else "max_epochs",
        "best_validation_metric": float(best_metric),
        "validation_metrics_from_best_checkpoint": validation_final,
        "training_seconds": float(total_seconds),
        "parameter_count": model_parameter_count(model),
        "device": device_info,
        "seed": int(seed),
        "cache_dir": str(cache_dir),
        "batch_size": batch_size,
        "num_workers": workers,
        "mixed_precision": mixed_precision,
    }
    (run_dir / "training_summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def evaluate_checkpoint(config: dict[str, Any], checkpoint_path: str | Path, cache_dir: str | Path, split: str, device_request: str = "auto", num_workers: int | None = None, return_outputs: bool = False) -> dict[str, Any]:
    torch_module = require_torch()
    device = select_device(device_request or config["training"].get("device", "auto"))
    mixed_precision = bool(config["training"].get("mixed_precision", True)) and device.type == "cuda"
    dataset = MemmapSplitDataset(cache_dir, split)
    workers = int(config["training"].get("num_workers", 0) if num_workers is None else num_workers)
    loader = make_loader(dataset, int(config["training"].get("batch_size", 128)), False, workers, int(config["training"].get("seed", 11)) + 100, device.type == "cuda")
    model = ImprovedCNN1D(2, len(config["data"]["classes"]), float(config["training"].get("dropout_rate", 0.4))).to(device)
    payload = torch_module.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    criterion = torch_module.nn.CrossEntropyLoss()
    metrics = run_epoch(model, loader, criterion, device, len(config["data"]["classes"]), None, None, mixed_precision, 0.0, collect_outputs=return_outputs)
    if return_outputs:
        y_true = metrics["_y_true"]
        probabilities = metrics["_probabilities"]
        metrics.update(calibration_metrics(y_true, probabilities))
        metrics.update(confidence_analysis(y_true, probabilities))
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["split"] = split
    metrics["device"] = device_metadata(device, mixed_precision)
    return metrics


def package_versions() -> dict[str, str]:
    names = ["numpy", "pandas", "torch", "matplotlib", "h5py", "scikit-learn"]
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "missing"
    return result
