"""
Train a raw-IQ 1D CNN Doppler classifier.

The script is intentionally train-only:
    - Prepare leakage-safe train/validation raw-IQ caches.
    - Fit the model with adaptive learning-rate control.
    - Save the best model and training metrics.

Metadata is used only for labels and leakage-safe splitting by
original_frame_index. Metadata values such as sampled velocity, direction,
fd_abs_hz, and fd_signed_hz are never used as model input.
"""

from pathlib import Path
import argparse
import json
import os
import time


PROJECT_DIR = Path(__file__).resolve().parent
MPL_CONFIG_DIR = PROJECT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


DEFAULT_DATASET_DIR = PROJECT_DIR / "doppler_iq_csv_outputs_normal"
DEFAULT_CACHE_DIR = PROJECT_DIR / "raw_iq_1d_cnn_cache"
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "doppler_raw_iq_1d_cnn.keras"
DEFAULT_METADATA_PATH = PROJECT_DIR / "models" / "doppler_raw_iq_1d_cnn_metadata.json"
DEFAULT_METRICS_DIR = PROJECT_DIR / "metrics"

CLASS_NAMES = [
    "stationary",
    "very_low",
    "low",
    "medium",
    "high",
    "very_high",
]

CLASS_LABELS = {
    "stationary": "stationary",
    "very_low": "very low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "very_high": "very high",
}

SPLITS = {
    "train": (0, 7000),
    "validation": (7000, 8500),
}

EPS = 1e-12


def infer_values_per_frame(dataset_dir):
    first_class = CLASS_NAMES[0]
    iq_csv_path = dataset_dir / first_class / f"{first_class}_iq_interleaved.csv"
    if not iq_csv_path.exists():
        raise FileNotFoundError(f"Missing IQ CSV: {iq_csv_path}")

    sample = pd.read_csv(iq_csv_path, nrows=1)
    values_per_frame = int(sample.shape[1])

    if values_per_frame % 2 != 0:
        raise RuntimeError(
            f"IQ row must have an even number of I/Q values. Got {values_per_frame}."
        )

    return values_per_frame


def infer_fs_hz(dataset_dir):
    metadata_path = dataset_dir / CLASS_NAMES[0] / f"{CLASS_NAMES[0]}_metadata.csv"
    if not metadata_path.exists():
        return 1_000_000.0

    first_row = pd.read_csv(metadata_path, nrows=1)
    if "fs_hz" not in first_row.columns:
        return 1_000_000.0

    return float(first_row.loc[0, "fs_hz"])


def cache_config(args, values_per_frame):
    return {
        "dataset_dir": str(args.dataset_dir.resolve()),
        "values_per_frame": int(values_per_frame),
        "complex_samples_per_packet": int(values_per_frame // 2),
        "input_shape": [int(values_per_frame // 2), 2],
        "splits": {
            split_name: [int(start), int(stop)]
            for split_name, (start, stop) in SPLITS.items()
        },
        "class_names": CLASS_NAMES,
        "max_rows_per_class_split": int(args.max_rows_per_class_split),
        "remove_dc": not args.no_remove_dc,
        "normalize_rms": not args.no_normalize,
        "random_seed": int(args.random_seed),
    }


def metadata_path(cache_dir):
    return cache_dir / "cache_metadata.json"


def cache_paths(cache_dir, split_name):
    return {
        "x": cache_dir / f"{split_name}_x.npy",
        "y": cache_dir / f"{split_name}_y.npy",
        "source_frame": cache_dir / f"{split_name}_source_frame.npy",
    }


def cache_is_ready(cache_dir, expected_config):
    path = metadata_path(cache_dir)
    if not path.exists():
        return False

    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False

    if metadata.get("config") != expected_config:
        return False

    for split_name in SPLITS:
        paths = cache_paths(cache_dir, split_name)
        if not all(path.exists() for path in paths.values()):
            return False

    return True


def select_split_rows(metadata_df, split_name, frame_range, max_rows, rng):
    frame_start, frame_stop = frame_range
    mask = (
        (metadata_df["original_frame_index"] >= frame_start)
        & (metadata_df["original_frame_index"] < frame_stop)
    )
    rows = metadata_df.loc[mask, "output_row_index"].to_numpy(dtype=np.int64)

    if max_rows > 0 and rows.size > max_rows:
        rows = rng.choice(rows, size=max_rows, replace=False)

    rows = np.sort(rows)
    print(
        f"  {split_name:<10}: {rows.size} rows from original_frame_index "
        f"[{frame_start}, {frame_stop})"
    )
    return rows


def build_selection_tables(args):
    selection = {}
    split_counts = {split_name: 0 for split_name in SPLITS}

    for class_id, class_name in enumerate(CLASS_NAMES):
        metadata_csv_path = (
            args.dataset_dir / class_name / f"{class_name}_metadata.csv"
        )
        if not metadata_csv_path.exists():
            raise FileNotFoundError(f"Missing metadata CSV: {metadata_csv_path}")

        print("\n====================================================")
        print(f"Selecting rows for class: {class_name}")
        print("====================================================")

        metadata_df = pd.read_csv(
            metadata_csv_path,
            usecols=["output_row_index", "original_frame_index", "class_name"],
        )

        if not np.all(metadata_df["class_name"] == class_name):
            raise RuntimeError(f"Metadata class_name mismatch in {metadata_csv_path}")

        rng = np.random.default_rng(args.random_seed + class_id)
        class_selection = {}

        for split_name, frame_range in SPLITS.items():
            rows = select_split_rows(
                metadata_df=metadata_df,
                split_name=split_name,
                frame_range=frame_range,
                max_rows=args.max_rows_per_class_split,
                rng=rng,
            )
            source_frames = (
                metadata_df.set_index("output_row_index")
                .loc[rows, "original_frame_index"]
                .to_numpy(dtype=np.int64)
            )
            class_selection[split_name] = {
                "row_indices": rows,
                "source_frames": source_frames,
            }
            split_counts[split_name] += int(rows.size)

        selection[class_name] = class_selection

    return selection, split_counts


def interleaved_batch_to_iq_channels(rows, remove_dc=True, normalize_rms=True):
    rows = np.asarray(rows, dtype=np.float32)
    i_samples = rows[:, 0::2].astype(np.float32, copy=True)
    q_samples = rows[:, 1::2].astype(np.float32, copy=True)

    valid_i = np.isfinite(i_samples)
    valid_q = np.isfinite(q_samples)
    invalid = ~(valid_i & valid_q)
    if np.any(invalid):
        i_samples[invalid] = 0.0
        q_samples[invalid] = 0.0

    if remove_dc:
        i_samples -= np.mean(i_samples, axis=1, keepdims=True)
        q_samples -= np.mean(q_samples, axis=1, keepdims=True)

    if normalize_rms:
        rms = np.sqrt(
            np.mean((i_samples ** 2) + (q_samples ** 2), axis=1, keepdims=True)
        )
        rms = np.maximum(rms, EPS)
        i_samples /= rms
        q_samples /= rms

    return np.stack([i_samples, q_samples], axis=-1).astype(np.float32)



def create_memmaps(cache_dir, split_counts, input_shape):
    cache_dir.mkdir(parents=True, exist_ok=True)
    maps = {}

    for split_name, count in split_counts.items():
        paths = cache_paths(cache_dir, split_name)
        maps[split_name] = {
            "x": np.lib.format.open_memmap(
                paths["x"],
                mode="w+",
                dtype=np.float32,
                shape=(count, input_shape[0], input_shape[1]),
            ),
            "y": np.lib.format.open_memmap(
                paths["y"],
                mode="w+",
                dtype=np.int64,
                shape=(count,),
            ),
            "source_frame": np.lib.format.open_memmap(
                paths["source_frame"],
                mode="w+",
                dtype=np.int64,
                shape=(count,),
            ),
        }

    return maps


def fill_cache(args, selection, split_counts, input_shape, config):
    maps = create_memmaps(args.cache_dir, split_counts, input_shape)
    offsets = {split_name: 0 for split_name in SPLITS}

    for class_id, class_name in enumerate(CLASS_NAMES):
        iq_csv_path = args.dataset_dir / class_name / f"{class_name}_iq_interleaved.csv"
        if not iq_csv_path.exists():
            raise FileNotFoundError(f"Missing IQ CSV: {iq_csv_path}")

        print("\n====================================================")
        print(f"Caching raw IQ for class: {class_name}")
        print("====================================================")

        row_to_split = {}
        row_to_source_frame = {}
        for split_name, info in selection[class_name].items():
            for row_index, source_frame in zip(
                info["row_indices"],
                info["source_frames"],
            ):
                row_to_split[int(row_index)] = split_name
                row_to_source_frame[int(row_index)] = int(source_frame)

        selected_rows = np.asarray(sorted(row_to_split), dtype=np.int64)
        processed = 0
        cached = 0
        next_progress = args.progress_every if args.progress_every > 0 else None
        started = time.time()

        for chunk in pd.read_csv(
            iq_csv_path,
            chunksize=args.chunksize,
            dtype=np.float32,
        ):
            row_indices = chunk.index.to_numpy(dtype=np.int64)
            positions = np.flatnonzero(np.isin(row_indices, selected_rows))

            if positions.size > 0:
                values = chunk.to_numpy(dtype=np.float32, copy=False)[positions]
                batch_x = interleaved_batch_to_iq_channels(
                    values,
                    remove_dc=not args.no_remove_dc,
                    normalize_rms=not args.no_normalize,
                )

                for local_index, position in enumerate(positions):
                    row_index = int(row_indices[position])
                    split_name = row_to_split[row_index]
                    write_index = offsets[split_name]
                    maps[split_name]["x"][write_index] = batch_x[local_index]
                    maps[split_name]["y"][write_index] = class_id
                    maps[split_name]["source_frame"][write_index] = (
                        row_to_source_frame[row_index]
                    )
                    offsets[split_name] += 1
                    cached += 1

            processed += len(chunk)
            if next_progress is not None and processed >= next_progress:
                elapsed = time.time() - started
                print(
                    f"  scanned {processed:>6} rows, cached {cached:>6} packets "
                    f"in {elapsed:.1f}s"
                )
                next_progress += args.progress_every

        print(f"Finished {class_name}: cached {cached} packets.")

    for split_name, split_maps in maps.items():
        for mmap_obj in split_maps.values():
            mmap_obj.flush()
        expected = split_counts[split_name]
        actual = offsets[split_name]
        if actual != expected:
            raise RuntimeError(
                f"Cache count mismatch for {split_name}: expected {expected}, got {actual}"
            )

    cache_metadata = {
        "config": config,
        "split_counts": split_counts,
        "class_names": CLASS_NAMES,
        "class_labels": CLASS_LABELS,
        "note": (
            "X arrays contain raw IQ only, shaped as packets x samples x 2. "
            "source_frame arrays are saved only for split audit."
        ),
    }
    metadata_path(args.cache_dir).write_text(
        json.dumps(cache_metadata, indent=2),
        encoding="utf-8",
    )


def prepare_cache(args):
    values_per_frame = infer_values_per_frame(args.dataset_dir)
    input_shape = (values_per_frame // 2, 2)
    config = cache_config(args, values_per_frame)

    if cache_is_ready(args.cache_dir, config) and not args.rebuild_cache:
        print("\nUsing existing raw-IQ cache:")
        print(args.cache_dir)
        return input_shape

    print("\n====================================================")
    print("Preparing Raw IQ Cache")
    print("====================================================")
    print(f"Input shape per packet: {input_shape[0]} samples x {input_shape[1]} channels")

    selection, split_counts = build_selection_tables(args)
    print("\nCache split sizes:")
    for split_name, count in split_counts.items():
        print(f"  {split_name:<10}: {count} packets")

    fill_cache(args, selection, split_counts, input_shape, config)
    print("\nRaw-IQ cache complete:")
    print(args.cache_dir)

    return input_shape


class RawIQSequence(tf.keras.utils.Sequence):
    def __init__(self, x_path, y_path, batch_size, shuffle=False, seed=42):
        super().__init__()
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(self.y.shape[0])
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, batch_index):
        start = batch_index * self.batch_size
        stop = min(start + self.batch_size, len(self.indices))
        batch_indices = self.indices[start:stop]
        return self.x[batch_indices], self.y[batch_indices]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)


class LearningRateLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        learning_rate = self.model.optimizer.learning_rate
        logs["learning_rate"] = float(tf.keras.backend.get_value(learning_rate))


def build_1d_cnn(
    input_shape,
    num_classes,
    learning_rate=1e-3,
    weight_decay=1e-4,
    dropout_rate=0.4,
    input_noise_stddev=0.01,
):
    kernel_regularizer = (
        regularizers.l2(weight_decay) if weight_decay and weight_decay > 0 else None
    )

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.GaussianNoise(input_noise_stddev),

            layers.Conv1D(
                32,
                kernel_size=9,
                padding="same",
                activation="relu",
                kernel_regularizer=kernel_regularizer,
            ),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.SpatialDropout1D(0.10),

            layers.Conv1D(
                64,
                kernel_size=9,
                padding="same",
                activation="relu",
                kernel_regularizer=kernel_regularizer,
            ),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.SpatialDropout1D(0.15),

            layers.Conv1D(
                96,
                kernel_size=7,
                padding="same",
                activation="relu",
                kernel_regularizer=kernel_regularizer,
            ),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.SpatialDropout1D(0.20),

            layers.Conv1D(
                128,
                kernel_size=5,
                padding="same",
                activation="relu",
                kernel_regularizer=kernel_regularizer,
            ),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.SpatialDropout1D(0.25),

            layers.GlobalAveragePooling1D(),
            layers.Dense(
                96,
                activation="relu",
                kernel_regularizer=kernel_regularizer,
            ),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            clipnorm=1.0,
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def save_training_metrics(history, metrics_dir):
    metrics_dir.mkdir(parents=True, exist_ok=True)
    history_df = pd.DataFrame(history.history)
    history_df.index = np.arange(1, len(history_df) + 1)
    history_df.index.name = "epoch"
    history_df.to_csv(metrics_dir / "training_history.csv")

    best_epoch = int(history_df["val_loss"].idxmin())
    best_row = history_df.loc[best_epoch]
    final_row = history_df.iloc[-1]
    summary = {
        "epochs_ran": int(len(history_df)),
        "best_epoch": best_epoch,
        "best_validation_loss": float(best_row["val_loss"]),
        "best_validation_accuracy": float(best_row.get("val_accuracy", np.nan)),
        "final_training_loss": float(final_row["loss"]),
        "final_training_accuracy": float(final_row.get("accuracy", np.nan)),
        "final_validation_loss": float(final_row["val_loss"]),
        "final_validation_accuracy": float(final_row.get("val_accuracy", np.nan)),
    }
    if "learning_rate" in history_df.columns:
        summary["final_learning_rate"] = float(final_row["learning_rate"])

    (metrics_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Raw IQ 1D CNN Accuracy")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(metrics_dir / "training_accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Raw IQ 1D CNN Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(metrics_dir / "training_loss.png", dpi=150)
    plt.close()

    if "learning_rate" in history.history:
        plt.figure(figsize=(8, 5))
        plt.plot(history.history["learning_rate"], label="Learning Rate")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Adaptive Learning Rate")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(metrics_dir / "learning_rate.png", dpi=150)
        plt.close()

    return summary


def train(args):
    args.dataset_dir = args.dataset_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    args.model_path = args.model_path.resolve()
    args.metadata_path = args.metadata_path.resolve()
    args.metrics_dir = args.metrics_dir.resolve()

    if not args.dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {args.dataset_dir}")

    tf.keras.utils.set_random_seed(args.random_seed)

    input_shape = prepare_cache(args)

    train_paths = cache_paths(args.cache_dir, "train")
    val_paths = cache_paths(args.cache_dir, "validation")

    train_seq = RawIQSequence(
        train_paths["x"],
        train_paths["y"],
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.random_seed,
    )
    val_seq = RawIQSequence(
        val_paths["x"],
        val_paths["y"],
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.random_seed,
    )

    print("\n====================================================")
    print("Raw IQ 1D CNN")
    print("====================================================")
    print(f"Dataset folder: {args.dataset_dir}")
    print(f"Cache folder: {args.cache_dir}")
    print(f"Input shape: {input_shape[0]} samples x {input_shape[1]} channels")
    print(f"Classes: {', '.join(CLASS_NAMES)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Initial learning rate: {args.learning_rate}")
    print(f"LR reduction: factor={args.lr_factor}, patience={args.lr_patience}")
    print(f"Early stopping patience: {args.patience}")

    model = build_1d_cnn(
        input_shape=input_shape,
        num_classes=len(CLASS_NAMES),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout_rate=args.dropout_rate,
        input_noise_stddev=args.input_noise_stddev,
    )
    model.summary()

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=args.model_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            min_delta=args.min_delta,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=args.lr_factor,
            patience=args.lr_patience,
            min_lr=args.min_lr,
            mode="min",
            verbose=1,
        ),
        LearningRateLogger(),
        tf.keras.callbacks.CSVLogger(
            str(args.metrics_dir / "epoch_log.csv"),
            append=False,
        )
    ]

    started = time.time()
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    print(f"Training finished in {time.time() - started:.1f}s")

    model.save(args.model_path)
    training_summary = save_training_metrics(history, args.metrics_dir)

    metadata = {
        "model_path": str(args.model_path),
        "dataset_dir": str(args.dataset_dir),
        "cache_dir": str(args.cache_dir),
        "metrics_dir": str(args.metrics_dir),
        "class_names": CLASS_NAMES,
        "class_labels": CLASS_LABELS,
        "input_shape": [int(input_shape[0]), int(input_shape[1])],
        "input_description": (
            f"{input_shape[0]} samples x {input_shape[1]} channels, "
            "channel 1 = I and channel 2 = Q"
        ),
        "splits": SPLITS,
        "preprocessing": {
            "remove_dc": not args.no_remove_dc,
            "normalize_rms": not args.no_normalize,
        },
        "training": {
            "batch_size": int(args.batch_size),
            "epochs_requested": int(args.epochs),
            "epochs_ran": int(training_summary["epochs_ran"]),
            "early_stopping_monitor": "val_loss",
            "early_stopping_patience": int(args.patience),
            "reduce_lr_monitor": "val_loss",
            "initial_learning_rate": float(args.learning_rate),
            "minimum_learning_rate": float(args.min_lr),
            "lr_factor": float(args.lr_factor),
            "lr_patience": int(args.lr_patience),
            "weight_decay": float(args.weight_decay),
            "dropout_rate": float(args.dropout_rate),
            "input_noise_stddev": float(args.input_noise_stddev),
        },
        "model_type": "1D CNN on raw I/Q samples",
        "training_metrics": training_summary,
    }

    args.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n====================================================")
    print("Saved")
    print("====================================================")
    print(f"Model: {args.model_path}")
    print(f"Metadata: {args.metadata_path}")
    print(f"Metrics: {args.metrics_dir}")





def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a raw-IQ 1D CNN using packets shaped as 8192 x 2."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Folder containing class-wise Doppler IQ CSV outputs.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Folder for generated raw-IQ memmap cache files.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output Keras model path.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Output model metadata JSON path.",
    )
    parser.add_argument(
        "--metrics-dir",
        "--report-dir",
        dest="metrics_dir",
        type=Path,
        default=DEFAULT_METRICS_DIR,
        help="Output folder for training metrics, epoch logs, and plots.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=64,
        help="Number of IQ packets to read per CSV chunk while preparing cache.",
    )
    parser.add_argument(
        "--max-rows-per-class-split",
        type=int,
        default=0,
        help="Limit rows per class per split for quick experiments. Use 0 for all rows.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Maximum training epochs.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early-stopping patience on validation loss.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-loss improvement required for early stopping.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Initial Adam learning rate.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-6,
        help="Minimum adaptive learning rate.",
    )
    parser.add_argument(
        "--lr-factor",
        type=float,
        default=0.5,
        help="Factor used by ReduceLROnPlateau when validation loss stalls.",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=3,
        help="Epochs to wait before reducing learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="L2 kernel regularization strength. Use 0 to disable.",
    )
    parser.add_argument(
        "--dropout-rate",
        type=float,
        default=0.4,
        help="Dense-layer dropout rate for overfit control.",
    )
    parser.add_argument(
        "--input-noise-stddev",
        type=float,
        default=0.01,
        help="Training-only Gaussian noise stddev applied after the input layer.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for row sampling and cache shuffling.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print cache progress after this many scanned CSV rows per class.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Rebuild raw-IQ cache even if matching cache metadata exists.",
    )
    parser.add_argument(
        "--no-remove-dc",
        action="store_true",
        help="Disable per-packet DC offset removal.",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable per-packet RMS normalization.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
