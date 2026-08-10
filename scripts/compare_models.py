from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def binomial_two_sided(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    p = 0.5
    probability = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)) for i in range(0, min(k, n - k) + 1))
    return float(min(1.0, 2.0 * probability))


def mcnemar(y_true: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, float | int]:
    first_correct = first == y_true
    second_correct = second == y_true
    b = int(np.sum(first_correct & ~second_correct))
    c = int(np.sum(~first_correct & second_correct))
    discordant = b + c
    p_value = binomial_two_sided(min(b, c), discordant) if discordant else 1.0
    result = {"first_correct_second_wrong": b, "first_wrong_second_correct": c, "discordant": discordant, "exact_two_sided_p": p_value, "absolute_accuracy_difference": float((c - b) / max(len(y_true), 1))}
    if p_value == 0.0:
        result["p_value_note"] = "Below floating-point resolution; stored as 0.0 rather than interpreted as literally zero."
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare paired baseline predictions on the same untouched test samples.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    data = np.load(args.predictions)
    y_true = data["y_true"]
    names = [name for name in data.files if name != "y_true"]
    comparisons = {}
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            comparisons[f"{first}_vs_{second}"] = mcnemar(y_true, data[first], data[second])
    ordered = sorted(comparisons.items(), key=lambda item: float(item[1]["exact_two_sided_p"]))
    total = len(ordered)
    running = 0.0
    for rank, (name, result) in enumerate(ordered, start=1):
        adjusted = min(1.0, float(result["exact_two_sided_p"]) * (total - rank + 1))
        running = max(running, adjusted)
        comparisons[name]["holm_adjusted_p"] = running
    output = Path(args.output) if args.output else Path(args.predictions).with_name("paired_model_comparisons.json")
    output.write_text(json.dumps({"test_count": int(len(y_true)), "comparisons": comparisons}, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
