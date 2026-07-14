"""
Predict Doppler speed classes from raw interleaved I/Q CSV rows.

This file is inference-only. It loads the trained 1D CNN, applies the same
raw-IQ preprocessing used during training, and writes a prediction plot.
"""

from pathlib import Path
import argparse
import json
import os


PROJECT_DIR = Path(__file__).resolve().parent
MPL_CONFIG_DIR = PROJECT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd


DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "doppler_raw_iq_1d_cnn.keras"
DEFAULT_METADATA_PATH = PROJECT_DIR / "models" / "doppler_raw_iq_1d_cnn_metadata.json"
DEFAULT_METRICS_DIR = PROJECT_DIR / "metrics"
DEFAULT_PLOT_PATH = DEFAULT_METRICS_DIR / "raw_iq_predictions.png"
DEFAULT_INPUT_CSV = (
    PROJECT_DIR
    / "doppler_iq_csv_outputs_normal"
    / "stationary"
    / "stationary_iq_interleaved.csv"
)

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

EPS = 1e-12


def load_tensorflow():
    try:
        import tensorflow as tf
    except (ModuleNotFoundError, ImportError) as exc:
        raise RuntimeError(
            "TensorFlow is required for prediction. Run this script from the same "
            "Python environment you used for training, or install TensorFlow there. "
            f"Original import error: {exc}"
        ) from exc

    return tf


def load_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except (ModuleNotFoundError, ImportError) as exc:
        raise RuntimeError(
            "Matplotlib is required to generate the prediction plot. Install "
            "matplotlib in the same Python environment you use for prediction. "
            f"Original import error: {exc}"
        ) from exc

    return plt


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


def load_metadata(metadata_path):
    if metadata_path is None or not metadata_path.exists():
        return {}

    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid metadata JSON: {metadata_path}") from exc


def resolve_input_shape(model, metadata):
    metadata_shape = metadata.get("input_shape")
    if metadata_shape:
        return tuple(int(value) for value in metadata_shape)

    model_shape = model.input_shape
    if isinstance(model_shape, list):
        model_shape = model_shape[0]

    samples, channels = model_shape[1], model_shape[2]
    if samples is None or channels is None:
        raise RuntimeError(
            "Could not infer fixed input shape from model. Pass a metadata JSON "
            "created by train_raw_iq_1d_cnn.py."
        )

    return int(samples), int(channels)


def resolve_preprocessing(args, metadata):
    preprocessing = metadata.get("preprocessing", {})
    remove_dc = preprocessing.get("remove_dc", True)
    normalize_rms = preprocessing.get("normalize_rms", True)

    if args.remove_dc is not None:
        remove_dc = args.remove_dc
    if args.normalize is not None:
        normalize_rms = args.normalize

    return bool(remove_dc), bool(normalize_rms)


def resolve_class_names(model, metadata):
    output_dim = int(model.output_shape[-1])
    class_names = metadata.get("class_names") or CLASS_NAMES

    if len(class_names) != output_dim:
        class_names = [f"class_{index}" for index in range(output_dim)]

    class_labels = metadata.get("class_labels") or CLASS_LABELS
    return class_names, class_labels


def iter_csv_chunks(input_csv, chunksize, no_header, limit):
    read_kwargs = {
        "chunksize": chunksize,
        "dtype": np.float32,
    }
    if no_header:
        read_kwargs["header"] = None

    rows_read = 0
    for chunk in pd.read_csv(input_csv, **read_kwargs):
        if limit > 0:
            remaining = limit - rows_read
            if remaining <= 0:
                break
            chunk = chunk.iloc[:remaining]

        rows_read += len(chunk)
        yield chunk


def build_prediction_rows(probabilities, row_indices, class_names, class_labels, top_k):
    prediction_rows = []
    top_k = max(1, min(int(top_k), len(class_names)))

    for row_index, row_probs in zip(row_indices, probabilities):
        pred_id = int(np.argmax(row_probs))
        pred_name = class_names[pred_id]
        top_indices = np.argsort(row_probs)[::-1][:top_k]

        output_row = {
            "row_index": int(row_index),
            "predicted_class_id": pred_id,
            "predicted_class_name": pred_name,
            "predicted_label": class_labels.get(pred_name, pred_name),
            "confidence": float(row_probs[pred_id]),
            "top_k": "|".join(
                f"{class_names[index]}:{float(row_probs[index]):.6f}"
                for index in top_indices
            ),
        }

        for class_index, class_name in enumerate(class_names):
            output_row[f"prob_{class_name}"] = float(row_probs[class_index])

        prediction_rows.append(output_row)

    return prediction_rows


def plot_predictions(predictions_df, class_names, class_labels, input_csv, output_plot):
    plt = load_pyplot()
    output_plot.parent.mkdir(parents=True, exist_ok=True)

    if predictions_df.empty:
        raise RuntimeError("No rows were predicted, so no plot can be generated.")

    row_indices = predictions_df["row_index"].to_numpy(dtype=np.int64)
    predicted_ids = predictions_df["predicted_class_id"].to_numpy(dtype=np.int64)
    confidence = predictions_df["confidence"].to_numpy(dtype=np.float32)
    counts = (
        predictions_df["predicted_class_name"]
        .value_counts()
        .reindex(class_names, fill_value=0)
    )
    labels = [class_labels.get(class_name, class_name) for class_name in class_names]

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(12, 10),
        constrained_layout=True,
    )
    fig.suptitle(
        f"Raw I/Q Doppler Speed Predictions\n{input_csv.name}",
        fontsize=14,
        fontweight="bold",
    )

    axes[0].scatter(
        row_indices,
        predicted_ids,
        c=predicted_ids,
        cmap="viridis",
        s=12,
        alpha=0.8,
    )
    axes[0].set_title("Predicted Speed Class Per Packet")
    axes[0].set_xlabel("CSV Row / Packet")
    axes[0].set_ylabel("Predicted Class")
    axes[0].set_yticks(np.arange(len(class_names)))
    axes[0].set_yticklabels(labels)

    rolling_window = min(50, max(1, len(confidence) // 10))
    rolling_confidence = (
        pd.Series(confidence)
        .rolling(window=rolling_window, min_periods=1)
        .mean()
        .to_numpy()
    )
    axes[1].plot(row_indices, confidence, color="#9aa0a6", linewidth=0.8, alpha=0.55)
    axes[1].plot(
        row_indices,
        rolling_confidence,
        color="#0b7285",
        linewidth=2.0,
        label=f"Rolling mean ({rolling_window})",
    )
    axes[1].set_title("Prediction Confidence")
    axes[1].set_xlabel("CSV Row / Packet")
    axes[1].set_ylabel("Confidence")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend(loc="lower right")

    bar_colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(class_names)))
    axes[2].bar(labels, counts.to_numpy(dtype=np.int64), color=bar_colors)
    axes[2].set_title("Predicted Class Distribution")
    axes[2].set_xlabel("Predicted Class")
    axes[2].set_ylabel("Packet Count")
    axes[2].tick_params(axis="x", rotation=20)

    fig.savefig(output_plot, dpi=160)
    plt.close(fig)


def predict(args):
    args.model_path = args.model_path.resolve()
    args.metadata_path = args.metadata_path.resolve() if args.metadata_path else None
    args.input_csv = args.input_csv.resolve()
    args.output_plot = args.output_plot.resolve()
    args.output_csv = args.output_csv.resolve() if args.output_csv else None

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    if not args.input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")

    metadata = load_metadata(args.metadata_path)
    tf = load_tensorflow()
    model = tf.keras.models.load_model(args.model_path, compile=False)

    input_shape = resolve_input_shape(model, metadata)
    if len(input_shape) != 2 or input_shape[1] != 2:
        raise RuntimeError(f"Expected model input shape (samples, 2), got {input_shape}")

    expected_values_per_row = int(input_shape[0] * input_shape[1])
    remove_dc, normalize_rms = resolve_preprocessing(args, metadata)
    class_names, class_labels = resolve_class_names(model, metadata)

    total_rows = 0
    all_prediction_rows = []
    for chunk in iter_csv_chunks(
        input_csv=args.input_csv,
        chunksize=args.chunksize,
        no_header=args.no_header,
        limit=args.limit,
    ):
        if chunk.shape[1] != expected_values_per_row:
            raise RuntimeError(
                f"Input CSV has {chunk.shape[1]} values per row, but model expects "
                f"{expected_values_per_row} interleaved I/Q values."
            )

        batch_x = interleaved_batch_to_iq_channels(
            chunk.to_numpy(dtype=np.float32, copy=False),
            remove_dc=remove_dc,
            normalize_rms=normalize_rms,
        )
        probabilities = model.predict(
            batch_x,
            batch_size=args.batch_size,
            verbose=0,
        )
        prediction_rows = build_prediction_rows(
            probabilities=probabilities,
            row_indices=chunk.index.to_numpy(),
            class_names=class_names,
            class_labels=class_labels,
            top_k=args.top_k,
        )
        all_prediction_rows.extend(prediction_rows)
        total_rows += len(prediction_rows)

    predictions_df = pd.DataFrame(all_prediction_rows)
    plot_predictions(
        predictions_df=predictions_df,
        class_names=class_names,
        class_labels=class_labels,
        input_csv=args.input_csv,
        output_plot=args.output_plot,
    )

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        predictions_df.to_csv(args.output_csv, index=False)

    print("\n====================================================")
    print("Prediction Complete")
    print("====================================================")
    print(f"Model: {args.model_path}")
    print(f"Input: {args.input_csv}")
    print(f"Plot: {args.output_plot}")
    if args.output_csv:
        print(f"CSV: {args.output_csv}")
    print(f"Rows predicted: {total_rows}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict Doppler speed classes from raw interleaved I/Q CSV rows."
    )
    parser.add_argument(
        "input_csv_path",
        nargs="?",
        type=Path,
        help="CSV containing one interleaved I/Q packet per row.",
    )
    parser.add_argument(
        "--input-csv",
        dest="input_csv",
        type=Path,
        help="CSV containing one interleaved I/Q packet per row.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Trained Keras model path.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Model metadata JSON created by the training script.",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=DEFAULT_PLOT_PATH,
        help="PNG path for the prediction plot.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional CSV export path for prediction details.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=256,
        help="CSV rows to preprocess at a time.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Prediction batch size.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of rows to predict. Use 0 for all rows.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top classes to include in the compact top_k column.",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Use this when the input CSV does not have a header row.",
    )
    dc_group = parser.add_mutually_exclusive_group()
    dc_group.add_argument(
        "--remove-dc",
        dest="remove_dc",
        action="store_true",
        default=None,
        help="Override metadata DC-removal preprocessing.",
    )
    dc_group.add_argument(
        "--no-remove-dc",
        dest="remove_dc",
        action="store_false",
        help="Disable DC-removal preprocessing.",
    )

    normalize_group = parser.add_mutually_exclusive_group()
    normalize_group.add_argument(
        "--normalize",
        dest="normalize",
        action="store_true",
        default=None,
        help="Override metadata RMS-normalization preprocessing.",
    )
    normalize_group.add_argument(
        "--no-normalize",
        dest="normalize",
        action="store_false",
        help="Disable RMS-normalization preprocessing.",
    )
    args = parser.parse_args()
    if args.input_csv is None:
        args.input_csv = args.input_csv_path
    if args.input_csv is None:
        if DEFAULT_INPUT_CSV.exists():
            args.input_csv = DEFAULT_INPUT_CSV
            print(f"No input CSV provided. Using default: {args.input_csv}")
        else:
            parser.error(
                "provide an input CSV, for example: "
                "python predict_raw_iq_1d_cnn.py "
                "doppler_iq_csv_outputs_normal\\stationary\\stationary_iq_interleaved.csv"
            )

    del args.input_csv_path
    return args


def main():
    args = parse_args()
    try:
        predict(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
