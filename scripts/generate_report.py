from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import class_names, load_config


def load_optional(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def first_existing(*paths: Path):
    for path in paths:
        value = load_optional(path)
        if value is not None:
            return value, path
    return None, None


def metric_row(name: str, metrics: dict) -> str:
    return (
        f"| {name} | {metrics.get('accuracy', float('nan')):.6f} | "
        f"{metrics.get('balanced_accuracy', float('nan')):.6f} | "
        f"{metrics.get('macro_f1', float('nan')):.6f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an honest Markdown and LaTeX results section from machine-readable outputs.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--experiment-root", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(args.experiment_root) if args.experiment_root else ROOT / config["reporting"]["output_root"]
    audit = load_optional(ROOT / "outputs" / "audits" / "methodology_audit.json")
    baseline, baseline_path = first_existing(
        root / "baselines_with_deps" / "baseline_metrics.json",
        root / "baselines" / "baseline_metrics.json",
    )
    multiseed = load_optional(root / "cnn_improved_multiseed_summary.json")
    validation = load_optional(root / "manifests" / "dataset_validation.json")
    legacy_test = load_optional(ROOT / "outputs" / "experiments" / "legacy_reserved" / "test_metrics.json")
    smoke_test = load_optional(ROOT / "outputs" / "experiments" / "smoke" / "cnn_improved_seed_11" / "test_metrics.json")
    regression = load_optional(root / "regression" / "regression_metrics.json")
    robustness = load_optional(ROOT / "outputs" / "experiments" / "legacy_reserved" / "robustness_metrics.json")
    lines = [
        f"# Synthetic Doppler feasibility study: {config['experiment_name']}",
        "",
        "## Scientific scope",
        "",
        "The source captures are stationary and do not include experimentally measured vehicle speeds. Synthetic labels are created by applying controlled complex phase rotations. Results therefore measure synthetic Doppler-class separability only; they are not real-world speed measurements.",
        "",
        "## Protocol",
        "",
        f"- Classes: {', '.join(class_names(config))}.",
        f"- Split: {config['split']['train_fraction']:.0%}/{config['split']['validation_fraction']:.0%}/{config['split']['test_fraction']:.0%} by unique original frame ID.",
        "- All variants of one original frame are assigned to one split; leakage assertions are mandatory.",
        "- Model selection uses validation data only; final test data is untouched until evaluation.",
        "",
        "## Results status",
        "",
    ]
    if validation:
        split_counts = validation.get("rows_by_split", {})
        lines.append(
            f"- Leakage-safe cache validation passed: {validation.get('unique_original_frames', 'reported')} unique original frames; "
            f"split counts train={split_counts.get('train', '?')}, validation={split_counts.get('validation', '?')}, test={split_counts.get('test', '?')}."
        )
    if multiseed and multiseed.get("completed"):
        lines.append(f"- Multi-seed status: {len(multiseed.get('completed', []))} completed, {len(multiseed.get('blocked', []))} blocked.")
    else:
        lines.append("- Multi-seed CNN headline result: not completed; the runner is implemented, but five full retraining/testing seeds were not completed within the available CPU run budget.")
    if legacy_test:
        lines.append(
            f"- Legacy checkpoint on the untouched legacy reserved synthetic test: accuracy={legacy_test['accuracy']:.6f}, "
            f"macro-F1={legacy_test['macro_f1']:.6f}, n={legacy_test['n']}. "
            "This is a legacy contiguous-split evaluation, not a replacement for new grouped multi-seed retraining."
        )
    if smoke_test:
        lines.append(
            f"- Improved-CNN smoke run (one epoch, seed 11, full grouped cache): accuracy={smoke_test['accuracy']:.6f}, "
            f"Wilson 95% CI=[{smoke_test['accuracy_wilson_95'][0]:.6f}, {smoke_test['accuracy_wilson_95'][1]:.6f}]. "
            "This is not a converged or multi-seed result."
        )
    if baseline and baseline.get("baselines"):
        lines.extend(["", "| Baseline | Accuracy | Balanced accuracy | Macro-F1 |", "|---|---:|---:|---:|"])
        for name, metrics in baseline["baselines"].items():
            lines.append(metric_row(name, metrics))
        lines.append(f"\nBaseline source: `{baseline_path.relative_to(ROOT)}`; the SVM result uses the documented 5,000-row training subset.")
    else:
        lines.append("- Baseline metrics: not available or blocked by missing runtime dependencies.")
    if regression:
        lines.append(
            f"- Ridge Doppler regression: MAE={regression['mae_hz']:.3f} Hz, RMSE={regression['rmse_hz']:.3f} Hz, R2={regression['r2']:.6f}; "
            f"class accuracy after binning={regression['classification_from_regression']['accuracy']:.6f}."
        )
    if robustness and robustness.get("cases"):
        def case_metric(kind: str, severity: float):
            for case in robustness["cases"]:
                if case.get("perturbation") == kind and abs(float(case.get("severity", 0.0)) - severity) < 1e-9:
                    return case["metrics"]
            return None
        awgn_0 = case_metric("awgn", 0.0)
        awgn_5 = case_metric("awgn", 5.0)
        cfo_100 = case_metric("independent_cfo", 100.0)
        phase = case_metric("random_phase", 1.0)
        if awgn_0 and awgn_5 and cfo_100 and phase:
            lines.append(
                "- Robustness (legacy CNN, balanced 510-packet synthetic subset): "
                f"AWGN accuracy was {awgn_0['accuracy']:.4f} at 0 dB and {awgn_5['accuracy']:.4f} at 5 dB; "
                f"independent +100 Hz CFO yielded {cfo_100['accuracy']:.4f}; random phase yielded {phase['accuracy']:.4f}."
            )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "A high score on the original separated bands would show that the pipeline can learn the controlled synthetic transformations. The legacy reserved-test score is consistent with synthetic separability, but the robustness results show shortcut sensitivity to nuisance transformations. It does not establish robustness to real channel effects, real oscillator offsets, motion geometry, or measured speed labels.",
        "",
        "## Blocked and future experiments",
        "",
        "TensorFlow, scikit-learn, SciPy, matplotlib, and h5py are optional dependencies recorded by the runners. If absent, the corresponding neural, SVM, spectrogram, rendering, or HDF5 checks must be reported as blocked rather than replaced with fabricated numbers.",
        "",
        "Real movement-labeled validation remains future work.",
    ])
    out_md = root / "reports" / "synthetic_results.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_rows = []
    if legacy_test:
        summary_rows.append({"model": "legacy_cnn_reserved_test", "accuracy": legacy_test["accuracy"], "balanced_accuracy": legacy_test["balanced_accuracy"], "macro_f1": legacy_test["macro_f1"], "n": legacy_test["n"], "note": "legacy checkpoint; legacy contiguous split"})
    if smoke_test:
        summary_rows.append({"model": "cnn_improved_smoke_seed_11_epoch_1", "accuracy": smoke_test["accuracy"], "balanced_accuracy": smoke_test["balanced_accuracy"], "macro_f1": smoke_test["macro_f1"], "n": smoke_test["n"], "note": "one-epoch smoke run; not a headline result"})
    if baseline:
        for name, metrics in baseline.get("baselines", {}).items():
            summary_rows.append({"model": name, "accuracy": metrics.get("accuracy"), "balanced_accuracy": metrics.get("balanced_accuracy"), "macro_f1": metrics.get("macro_f1"), "n": metrics.get("n"), "note": "new grouped random test; SVM uses documented train subset" if name == "svm_rbf" else "new grouped random test"})
    if regression:
        metrics = regression["classification_from_regression"]
        summary_rows.append({"model": "ridge_regression_binned", "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"], "macro_f1": metrics["macro_f1"], "n": metrics["n"], "note": "new grouped random test"})
    if summary_rows:
        with (root / "reports" / "summary_results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["model", "accuracy", "balanced_accuracy", "macro_f1", "n", "note"])
            writer.writeheader(); writer.writerows(summary_rows)
    tex = "\\section{Synthetic Feasibility Results}\n" + "\\textbf{Scope.} The source captures are stationary and speed labels are synthetically generated; these results do not establish real-world speed classification.\\par\n"
    tex += "\\textbf{Protocol.} Original frame IDs are grouped into deterministic train, validation, and untouched test splits. All synthetic variants of one source frame remain in one split.\\par\n"
    tex += "\\textbf{Interpretation.} Reported metrics demonstrate synthetic Doppler-class separability only. Real movement-labeled captures and session/device-disjoint validation remain necessary.\n"
    (root / "reports" / "synthetic_results.tex").write_text(tex, encoding="utf-8")
    print(json.dumps({"markdown": str(out_md), "latex": str(root / 'reports' / 'synthetic_results.tex')}, indent=2))


if __name__ == "__main__":
    main()
