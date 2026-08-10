from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import load_config, resolve_path
from rigorous_study.metrics import calibration_metrics, classification_metrics, confidence_analysis, temperature_scale, wilson_interval
from rigorous_study.pytorch_pipeline import evaluate_checkpoint, torch_available


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0))
    scaled = logits / float(temperature)
    scaled -= scaled.max(axis=1, keepdims=True)
    probabilities = np.exp(scaled)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def save_matrix_csv(path: Path, matrix: list[list[float | int]], class_names: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *class_names])
        for name, row in zip(class_names, matrix):
            writer.writerow([name, *row])


def save_metric_csv(path: Path, metrics: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "metric", "value"])
        excluded = {"support", "per_class", "confusion_matrix", "normalized_confusion_matrix", "reliability", "confidence_histogram", "accuracy_vs_coverage", "device", "checkpoint", "split", "temperature_scaling", "post_calibration"}
        for key, value in metrics.items():
            if key not in excluded and isinstance(value, (int, float)):
                writer.writerow(["overall", key, value])
        for row in metrics.get("per_class", []):
            class_id = row["class_id"]
            for key in ["support", "precision", "recall", "f1"]:
                writer.writerow([f"class_{class_id}", key, row[key]])
        for key in ["expected_calibration_error", "maximum_calibration_error", "brier_score", "negative_log_likelihood"]:
            if key in metrics:
                writer.writerow(["calibration", key, metrics[key]])
        for key, value in metrics.get("post_calibration", {}).items():
            if isinstance(value, (int, float)):
                writer.writerow(["post_calibration", key, value])


def save_plots(run_dir: Path, metrics: dict, class_names: list[str]) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ModuleNotFoundError:
        return []
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    def save_figure(fig, name: str) -> None:
        fig.savefig(figure_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(figure_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        created.append(name)

    def matrix_plot(matrix, title: str, name: str, normalized: bool) -> None:
        values = np.asarray(matrix, dtype=float)
        fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
        image = ax.imshow(values, cmap="Blues", vmin=0.0 if normalized else None, vmax=1.0 if normalized else None)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(title)
        threshold = float(values.max()) / 2.0 if values.size else 0.0
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                text = f"{values[row, column]:.3f}" if normalized else f"{int(values[row, column])}"
                ax.text(column, row, text, ha="center", va="center", color="white" if values[row, column] > threshold else "black", fontsize=8)
        save_figure(fig, name)

    matrix_plot(metrics["confusion_matrix"], "Confusion matrix", "confusion_matrix", False)
    matrix_plot(metrics["normalized_confusion_matrix"], "Row-normalized confusion matrix", "normalized_confusion_matrix", True)

    per_class = metrics.get("per_class", [])
    if per_class:
        x = np.arange(len(per_class))
        width = 0.24
        fig, ax = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
        ax.bar(x - width, [row["precision"] for row in per_class], width, label="Precision")
        ax.bar(x, [row["recall"] for row in per_class], width, label="Recall")
        ax.bar(x + width, [row["f1"] for row in per_class], width, label="F1")
        ax.set_xticks(x, class_names, rotation=35, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Per-class performance")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        save_figure(fig, "per_class_metrics")

    reliability = metrics.get("reliability", [])
    if reliability:
        fig, ax = plt.subplots(figsize=(5.5, 5.0), constrained_layout=True)
        confidence = [row["confidence"] for row in reliability]
        accuracy = [row["accuracy"] for row in reliability]
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        ax.plot(confidence, accuracy, "o-", label="Model")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title("Reliability diagram")
        ax.grid(alpha=0.25)
        ax.legend()
        save_figure(fig, "reliability_diagram")

    histogram = metrics.get("confidence_histogram", [])
    if histogram:
        fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
        labels = [f"{row['lower']:.1f}-{row['upper']:.1f}" for row in histogram]
        ax.bar(labels, [row["count"] for row in histogram], color="#4472C4")
        ax.set_xlabel("Maximum predicted probability")
        ax.set_ylabel("Number of examples")
        ax.set_title("Prediction confidence distribution")
        ax.tick_params(axis="x", rotation=45)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        save_figure(fig, "confidence_histogram")

    coverage = metrics.get("accuracy_vs_coverage", [])
    if coverage:
        fig, ax = plt.subplots(figsize=(5.8, 4.2), constrained_layout=True)
        ax.plot([row["coverage"] for row in coverage], [row["accuracy"] for row in coverage], "o-")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy versus coverage")
        ax.grid(alpha=0.25)
        save_figure(fig, "accuracy_vs_coverage")
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PyTorch checkpoint on validation or, explicitly, the untouched test split.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "improved_cnn.json"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--allow-test-evaluation", action="store_true", help="Required for test evaluation; prevents accidental test use during training/model selection.")
    parser.add_argument("--force-test-evaluation", action="store_true", help="Override the once-per-run test-evaluation marker. Use only for an explicitly documented repeat.")
    args = parser.parse_args()
    if not torch_available():
        raise SystemExit("PyTorch is unavailable. Install the PyTorch requirement before evaluation.")
    if args.split == "test" and not args.allow_test_evaluation:
        raise SystemExit("Test evaluation is protected. Re-run with --allow-test-evaluation after model selection is complete.")
    config = load_config(args.config)
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    run_dir = checkpoint.parent
    marker = run_dir / "test_evaluation_complete.json"
    if args.split == "test" and marker.exists() and not args.force_test_evaluation:
        raise SystemExit(f"Test evaluation already exists at {marker}; refusing a second evaluation without --force-test-evaluation.")
    cache_dir = Path(args.cache_dir) if args.cache_dir else resolve_path(config, config.get("pytorch", {}).get("cache_dir", "outputs/experiments/original_bands/cache"))
    metrics = evaluate_checkpoint(config, checkpoint, cache_dir, args.split, args.device or config["training"].get("device", "auto"), args.num_workers, return_outputs=True)
    y_true = metrics.pop("_y_true")
    y_pred = metrics.pop("_y_pred")
    probabilities = metrics.pop("_probabilities")
    metrics["accuracy_wilson_95"] = list(wilson_interval(int(round(metrics["accuracy"] * metrics["n"])), int(metrics["n"])))
    class_names = list(config["data"]["class_names"])
    predictions_path = run_dir / f"{args.split}_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "true_class_id", "true_class", "predicted_class_id", "predicted_class", "confidence", "correct"])
        for index, (truth, prediction, probability) in enumerate(zip(y_true, y_pred, probabilities)):
            writer.writerow([index, int(truth), class_names[int(truth)], int(prediction), class_names[int(prediction)], float(probability.max()), bool(truth == prediction)])
    save_matrix_csv(run_dir / f"{args.split}_confusion_matrix.csv", metrics["confusion_matrix"], class_names)
    save_matrix_csv(run_dir / f"{args.split}_normalized_confusion_matrix.csv", metrics["normalized_confusion_matrix"], class_names)
    save_metric_csv(run_dir / f"{args.split}_metrics.csv", metrics)
    metrics["figures"] = save_plots(run_dir, metrics, class_names)

    if args.split == "test":
        validation_metrics = evaluate_checkpoint(config, checkpoint, cache_dir, "validation", args.device or config["training"].get("device", "auto"), args.num_workers, return_outputs=True)
        validation_y_true = validation_metrics.pop("_y_true")
        validation_probabilities = validation_metrics.pop("_probabilities")
        temperature, _ = temperature_scale(validation_probabilities, validation_y_true)
        calibrated_probabilities = apply_temperature(probabilities, temperature)
        calibrated = classification_metrics(y_true, calibrated_probabilities.argmax(axis=1), len(class_names), probabilities=calibrated_probabilities)
        calibrated.update(calibration_metrics(y_true, calibrated_probabilities))
        calibrated.update(confidence_analysis(y_true, calibrated_probabilities))
        calibrated["accuracy_wilson_95"] = list(wilson_interval(int(round(calibrated["accuracy"] * calibrated["n"])), int(calibrated["n"])))
        metrics["temperature_scaling"] = {"temperature": temperature, "fit_split": "validation", "selection_method": "validation negative log-likelihood"}
        metrics["post_calibration"] = calibrated
        (run_dir / "test_calibrated_metrics.json").write_text(json.dumps(calibrated, indent=2, default=str), encoding="utf-8")
    output_path = run_dir / f"{args.split}_metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    with (run_dir / f"{args.split}_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "top_2_accuracy", "cross_entropy_loss", "brier_score", "expected_calibration_error", "maximum_calibration_error", "negative_log_likelihood", "matthews_correlation_coefficient", "cohen_kappa"]:
            if key in metrics:
                writer.writerow([key, metrics[key]])
        writer.writerow(["accuracy_wilson_95_lower", metrics["accuracy_wilson_95"][0]])
        writer.writerow(["accuracy_wilson_95_upper", metrics["accuracy_wilson_95"][1]])
        for key in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "top_2_accuracy", "cross_entropy_loss", "brier_score", "expected_calibration_error", "maximum_calibration_error", "negative_log_likelihood", "matthews_correlation_coefficient", "cohen_kappa"]:
            if key in metrics.get("post_calibration", {}):
                writer.writerow([f"post_calibration_{key}", metrics["post_calibration"][key]])
        for row in metrics.get("per_class", []):
            writer.writerow([f"class_{row['class_id']}_precision", row["precision"]])
            writer.writerow([f"class_{row['class_id']}_recall", row["recall"]])
            writer.writerow([f"class_{row['class_id']}_f1", row["f1"]])
    if args.split == "test":
        marker.write_text(json.dumps({"status": "completed", "checkpoint": str(checkpoint), "metrics": str(output_path)}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "completed", "split": args.split, "metrics_path": str(output_path), "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "top_2_accuracy": metrics.get("top_2_accuracy"), "ece": metrics.get("expected_calibration_error"), "wilson_95": metrics["accuracy_wilson_95"], "figures": metrics.get("figures", [])}, indent=2))


if __name__ == "__main__":
    main()
