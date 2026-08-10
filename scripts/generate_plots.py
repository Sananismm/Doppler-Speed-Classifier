from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_figure(fig, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-style PNG/PDF figures from completed machine-readable results.")
    parser.add_argument("--experiment-root", default=str(ROOT / "outputs" / "experiments" / "original_bands"))
    parser.add_argument("--legacy-root", default=str(ROOT / "outputs" / "experiments" / "legacy_reserved"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "figures"))
    args = parser.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Plot generation blocked: install requirements.txt ({exc})") from exc

    experiment_root = Path(args.experiment_root)
    legacy_root = Path(args.legacy_root)
    output_dir = Path(args.output_dir)
    test_metrics = load_json(legacy_root / "test_metrics.json")
    robustness = load_json(legacy_root / "robustness_metrics.json")
    baseline_robustness = load_json(legacy_root / "baseline_robustness" / "baseline_robustness_metrics.json")
    baseline_metrics = load_json(experiment_root / "baselines_with_deps" / "baseline_metrics.json")
    labels = ["stationary", "very_low", "low", "medium", "high", "very_high"]
    generated = []

    if test_metrics:
        cm = np.asarray(test_metrics["confusion_matrix"])
        ncm = np.asarray(test_metrics["normalized_confusion_matrix"])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for ax, matrix, title, fmt in zip(axes, (cm, ncm), ("Counts", "Row-normalized"), ("d", ".3f")):
            image = ax.imshow(matrix, cmap="Blues", vmin=0 if title == "Counts" else 0, vmax=None if title == "Counts" else 1)
            ax.set_title(title)
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center", fontsize=7)
            fig.colorbar(image, ax=ax, shrink=0.8)
        save_figure(fig, output_dir, "legacy_reserved_confusion_matrices")
        plt.close(fig)
        generated.append("legacy_reserved_confusion_matrices")

        probs = np.load(legacy_root / "test_probabilities.npy") if (legacy_root / "test_probabilities.npy").exists() else None
        if probs is not None:
            import csv
            with (legacy_root / "test_predictions.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            pred = np.asarray([int(row["predicted_class_id"]) for row in rows])
            true = np.asarray([int(row["true_class_id"]) for row in rows])
            confidence = probs.max(axis=1)
            order = np.argsort(-confidence)
            correct = (pred == true)[order]
            coverage = np.arange(1, len(correct) + 1) / len(correct)
            accuracy = np.cumsum(correct) / np.arange(1, len(correct) + 1)
            fig, ax = plt.subplots(figsize=(5.5, 4.0), constrained_layout=True)
            ax.plot(coverage, accuracy, color="#1f77b4", linewidth=2)
            ax.set(xlabel="Coverage", ylabel="Accuracy", title="Accuracy versus confidence coverage")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
            save_figure(fig, output_dir, "legacy_accuracy_vs_coverage")
            plt.close(fig)
            generated.append("legacy_accuracy_vs_coverage")

        for key, title in (("reliability", "Pre-calibration reliability"),):
            reliability = test_metrics.get("calibration_before", {}).get(key, [])
            if reliability:
                fig, ax = plt.subplots(figsize=(5.0, 4.0), constrained_layout=True)
                confidence = [item["confidence"] for item in reliability]
                accuracy = [item["accuracy"] for item in reliability]
                counts = [item["count"] for item in reliability]
                ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
                ax.scatter(confidence, accuracy, s=np.maximum(25, np.asarray(counts) / 20), label="Model")
                ax.set(xlabel="Mean confidence", ylabel="Empirical accuracy", title=title, xlim=(0, 1), ylim=(0, 1.02))
                ax.grid(alpha=0.25); ax.legend()
                save_figure(fig, output_dir, "legacy_reliability_diagram")
                plt.close(fig)
                generated.append("legacy_reliability_diagram")

    if robustness and robustness.get("cases"):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        groups = [("awgn", "SNR (dB)", "Accuracy"), ("independent_cfo", "Independent CFO (Hz)", "Accuracy"),
                  ("circular_shift", "Circular shift (samples)", "Accuracy"), ("gain_db", "Gain (dB)", "Accuracy")]
        for ax, (kind, xlabel, ylabel) in zip(axes.ravel(), groups):
            selected = [case for case in robustness["cases"] if case["perturbation"] == kind]
            if not selected:
                ax.set_visible(False); continue
            selected.sort(key=lambda item: item["severity"])
            ax.plot([item["severity"] for item in selected], [item["metrics"]["accuracy"] for item in selected], "o-", label="Legacy CNN")
            if baseline_robustness and baseline_robustness.get("cases"):
                classical = [case for case in baseline_robustness["cases"] if case["perturbation"] == kind]
                classical.sort(key=lambda item: item["severity"])
                if classical:
                    ax.plot([item["severity"] for item in classical], [item["metrics"]["accuracy"] for item in classical], "s--", label="RBF SVM")
            ax.set(xlabel=xlabel, ylabel=ylabel, title=kind.replace("_", " ").title(), ylim=(0, 1.02))
            ax.grid(alpha=0.25); ax.legend(fontsize=8)
        save_figure(fig, output_dir, "robustness_accuracy_curves")
        plt.close(fig)
        generated.append("robustness_accuracy_curves")

        special = [("random_phase", "Random phase"), ("rayleigh", "Rayleigh fading")]
        rows = []
        for kind, label in special:
            for case in robustness["cases"]:
                if case["perturbation"] == kind:
                    rows.append((label, case["metrics"]["accuracy"]))
        if rows:
            fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
            ax.bar([row[0] for row in rows], [row[1] for row in rows], color=["#d95f02", "#7570b3"])
            ax.set(ylabel="Accuracy", title="Non-AWGN robustness cases", ylim=(0, 1.02)); ax.grid(axis="y", alpha=0.25)
            save_figure(fig, output_dir, "robustness_special_cases")
            plt.close(fig)
            generated.append("robustness_special_cases")

    regression_csv = experiment_root / "regression" / "regression_predictions.csv"
    if regression_csv.exists():
        import pandas as pd
        frame = pd.read_csv(regression_csv)
        fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
        ax.scatter(frame["true_fd_hz"], frame["predicted_fd_hz"], s=4, alpha=0.25, rasterized=True)
        limits = [float(min(frame["true_fd_hz"].min(), frame["predicted_fd_hz"].min())), float(max(frame["true_fd_hz"].max(), frame["predicted_fd_hz"].max()))]
        ax.plot(limits, limits, "--", color="black", linewidth=1)
        ax.set(xlabel="Applied Doppler shift (Hz)", ylabel="Predicted Doppler shift (Hz)", title="Continuous-Doppler regression")
        ax.grid(alpha=0.25)
        save_figure(fig, output_dir, "doppler_regression_true_vs_predicted")
        plt.close(fig)
        generated.append("doppler_regression_true_vs_predicted")

    epoch_log = ROOT / "metrics" / "epoch_log.csv"
    if epoch_log.exists():
        import pandas as pd
        history = pd.read_csv(epoch_log)
        if {"epoch", "accuracy", "val_accuracy"}.issubset(history.columns):
            fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
            ax.plot(history["epoch"], history["accuracy"], label="Train")
            ax.plot(history["epoch"], history["val_accuracy"], label="Validation")
            ax.set(xlabel="Epoch", ylabel="Accuracy", title="Legacy training and validation accuracy")
            ax.grid(alpha=0.25); ax.legend()
            save_figure(fig, output_dir, "legacy_training_validation_curves")
            plt.close(fig)
            generated.append("legacy_training_validation_curves")

    (output_dir / "figure_manifest.json").write_text(json.dumps({"generated": generated}, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
