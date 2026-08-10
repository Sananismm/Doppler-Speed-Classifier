from __future__ import annotations

import math
from typing import Any

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, pred in zip(np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()):
        if 0 <= int(truth) < n_classes and 0 <= int(pred) < n_classes:
            cm[int(truth), int(pred)] += 1
    return cm


def _safe(value: float, default: float = 0.0) -> float:
    return float(value) if np.isfinite(value) else default


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    probabilities: np.ndarray | None = None,
    top_k: int = 2,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred have different lengths")
    cm = confusion_matrix(y_true, y_pred, n_classes)
    support = cm.sum(axis=1)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)
    accuracy = float(np.mean(y_true == y_pred)) if y_true.size else 0.0
    balanced_accuracy = float(np.mean(recall[support > 0])) if np.any(support > 0) else 0.0
    weighted_f1 = float(np.average(f1, weights=support)) if support.sum() else 0.0
    total = float(cm.sum())
    row_margins = cm.sum(axis=1)
    col_margins = cm.sum(axis=0)
    expected = float(np.dot(row_margins, col_margins) / max(total * total, 1.0))
    kappa = _safe((accuracy - expected) / (1.0 - expected)) if not np.isclose(expected, 1.0) else 1.0
    cov_ytyp = total * np.trace(cm) - float(np.dot(row_margins, col_margins))
    cov_ypred = total * total - float(np.dot(col_margins, col_margins))
    cov_y = total * total - float(np.dot(row_margins, row_margins))
    mcc_den = math.sqrt(max(cov_y * cov_ypred, 0.0))
    mcc = _safe(cov_ytyp / mcc_den) if mcc_den else 0.0
    result: dict[str, Any] = {
        "n": int(y_true.size),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": weighted_f1,
        "matthews_correlation_coefficient": mcc,
        "cohen_kappa": kappa,
        "support": support.astype(int).tolist(),
        "per_class": [
            {"class_id": i, "support": int(support[i]), "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i in range(n_classes)
        ],
        "confusion_matrix": cm.astype(int).tolist(),
        "normalized_confusion_matrix": np.divide(cm, np.maximum(support[:, None], 1), out=np.zeros_like(cm, dtype=float), where=np.ones_like(cm, dtype=bool)).tolist(),
    }
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.shape[0] != y_true.size or probabilities.shape[1] != n_classes:
            raise ValueError("Probability matrix shape does not match labels")
        clipped = np.clip(probabilities, 1e-15, 1.0)
        result["cross_entropy_loss"] = float(-np.mean(np.log(clipped[np.arange(len(y_true)), y_true])))
        result["top_2_accuracy"] = float(np.mean(np.any(np.argsort(probabilities, axis=1)[:, -min(top_k, n_classes):] == y_true[:, None], axis=1)))
        result["brier_score"] = float(np.mean(np.sum((probabilities - np.eye(n_classes)[y_true]) ** 2, axis=1)))
    return result


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    if trials <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054 if np.isclose(confidence, 0.95) else 1.959963984540054
    phat = successes / trials
    denominator = 1.0 + z * z / trials
    center = (phat + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(phat * (1 - phat) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_metric_ci(y_true: np.ndarray, y_pred: np.ndarray, metric_name: str, replicates: int = 2000, seed: int = 42, confidence: float = 0.95) -> tuple[float, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sample = rng.integers(0, len(y_true), size=len(y_true))
        metrics = classification_metrics(y_true[sample], y_pred[sample], int(max(y_true.max(), y_pred.max()) + 1))
        values[index] = float(metrics[metric_name])
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))


def calibration_metrics(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=float)
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    mce = 0.0
    reliability = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (confidence >= left) & (confidence <= right if np.isclose(right, 1.0) else confidence < right)
        if not np.any(mask):
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        gap = abs(accuracy - mean_confidence)
        ece += float(mask.mean()) * gap
        mce = max(mce, gap)
        reliability.append({"lower": float(left), "upper": float(right), "count": int(mask.sum()), "accuracy": accuracy, "confidence": mean_confidence})
    clipped = np.clip(probabilities, 1e-15, 1.0)
    return {
        "expected_calibration_error": float(ece),
        "maximum_calibration_error": float(mce),
        "brier_score": float(np.mean(np.sum((probabilities - np.eye(probabilities.shape[1])[y_true]) ** 2, axis=1))),
        "negative_log_likelihood": float(-np.mean(np.log(clipped[np.arange(len(y_true)), y_true]))),
        "reliability": reliability,
    }


def confidence_analysis(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10, coverage_points: int = 21) -> dict[str, Any]:
    """Return confidence histograms and selective accuracy/coverage data.

    Confidence is the maximum predicted probability.  The coverage curve
    simulates rejecting the least-confident predictions and is descriptive;
    it does not fit a threshold using the test set.
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    probabilities = np.asarray(probabilities, dtype=float)
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    histogram = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (confidence >= left) & (confidence <= right if np.isclose(right, 1.0) else confidence < right)
        histogram.append({
            "lower": float(left),
            "upper": float(right),
            "count": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()) if np.any(mask) else 0.0,
            "accuracy": float(correct[mask].mean()) if np.any(mask) else 0.0,
        })
    order = np.argsort(-confidence)
    sorted_correct = correct[order]
    points = []
    for coverage in np.linspace(1.0 / max(coverage_points, 1), 1.0, int(coverage_points)):
        count = max(1, int(round(float(coverage) * len(y_true))))
        points.append({
            "coverage": float(count / max(len(y_true), 1)),
            "accuracy": float(sorted_correct[:count].mean()) if count else 0.0,
            "accepted": int(count),
            "mean_confidence": float(confidence[order[:count]].mean()) if count else 0.0,
        })
    return {"confidence_histogram": histogram, "accuracy_vs_coverage": points}


def temperature_scale(probabilities: np.ndarray, y_true: np.ndarray, temperatures: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    probabilities = np.asarray(probabilities, dtype=float)
    y_true = np.asarray(y_true, dtype=np.int64)
    if temperatures is None:
        temperatures = np.geomspace(0.05, 10.0, 100)
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    losses = []
    scaled = []
    for temperature in temperatures:
        z = logits / float(temperature)
        z -= z.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(axis=1, keepdims=True)
        losses.append(float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-15, 1.0)))))
        scaled.append(probs)
    index = int(np.argmin(losses))
    return float(temperatures[index]), scaled[index]


def aggregate_seed_metrics(rows: list[dict[str, Any]], metric_names: list[str], confidence: float = 0.95) -> dict[str, Any]:
    output: dict[str, Any] = {"n_seeds": len(rows), "metrics": {}}
    for name in metric_names:
        values = np.asarray([float(row[name]) for row in rows if name in row], dtype=float)
        if values.size == 0:
            continue
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if values.size > 1 else 0.0
        output["metrics"][name] = {
            "mean": mean,
            "std": std,
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
            "ci95_mean_normal_approx": [mean - 1.9599639845 * std / max(math.sqrt(values.size), 1.0), mean + 1.9599639845 * std / max(math.sqrt(values.size), 1.0)],
        }
    return output
