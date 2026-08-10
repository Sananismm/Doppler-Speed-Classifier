from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a concise Markdown report from PyTorch GPU runs and benchmarks.")
    parser.add_argument("--root", default="outputs/gpu_training")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output) if args.output else root / "gpu_training_report.md"
    lines = ["# PyTorch GPU training report", "", "This report contains only executed runs. Missing GPU or multi-seed results are reported as unavailable.", ""]
    benchmark = load(root / "dataloader_benchmark.json")
    if benchmark:
        lines.append(f"## DataLoader benchmark: {benchmark.get('status')}")
        lines.append("")
        for row in benchmark.get("results", []):
            lines.append(f"- {row['selected_device']}, workers={row['num_workers']}: {row['samples_per_second']:.3f} samples/s; estimated epoch {row['estimated_full_epoch_seconds']:.3f}s.")
        for row in benchmark.get("blocked", []):
            lines.append(f"- BLOCKED: {row.get('device')} workers={row.get('num_workers')}: {row.get('reason')}")
        lines.append("")
    summaries = sorted(root.glob("*/training_summary.json"))
    if summaries:
        lines.extend(["## Single runs", "", "| Run | Device | Epochs | Best epoch | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 | Top-2 | ECE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for path in summaries:
            data = load(path) or {}
            validation = data.get("validation_metrics_from_best_checkpoint", {})
            test = load(path.parent / "test_metrics.json") or {}
            device = data.get("device", {}).get("selected_device", "unknown")
            lines.append(f"| {path.parent.name} | {device} | {data.get('epochs_ran', '')} | {data.get('best_epoch', '')} | {validation.get('accuracy', float('nan')):.6f} | {validation.get('macro_f1', float('nan')):.6f} | {test.get('accuracy', float('nan')):.6f} | {test.get('macro_f1', float('nan')):.6f} | {test.get('top_2_accuracy', float('nan')):.6f} | {test.get('expected_calibration_error', float('nan')):.6f} |")
    else:
        lines.extend(["## Single runs", "", "No completed PyTorch training runs were found."])
    multiseed_path = root / "multiseed_improved_cnn_final" / "summary.json"
    if not multiseed_path.exists():
        multiseed_path = root / "multiseed_improved_cnn" / "summary.json"
    multiseed = load(multiseed_path)
    lines.extend(["", "## Multi-seed status", ""])
    if multiseed:
        lines.append(f"- Status: {multiseed.get('status')}; completed={len(multiseed.get('completed', []))}; blocked={len(multiseed.get('blocked', []))}.")
        aggregate = multiseed.get("aggregate", {})
        for metric, values in aggregate.get("metrics", {}).items():
            lines.append(f"- {metric}: mean={values['mean']:.6f}, std={values['std']:.6f}, median={values['median']:.6f}, range=[{values['min']:.6f}, {values['max']:.6f}].")
    else:
        lines.append("No multi-seed result file was found.")
    failure = load(root / "multiseed_improved_cnn_final" / "seed_44_failure.json")
    if failure:
        lines.extend(["", "## Excluded seed", "", f"- Seed {failure.get('seed')}: BLOCKED after {failure.get('attempts')} CUDA attempts; {failure.get('reason')}"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
