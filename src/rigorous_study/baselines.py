from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import class_boundaries_hz
from .metrics import classification_metrics


def estimate_phase_slope(iq: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    """Generic adjacent-sample phase estimator; no synthetic labels are used."""
    iq = np.asarray(iq, dtype=np.complex64)
    differential = iq[..., 1:] * np.conj(iq[..., :-1])
    phase = np.angle(np.mean(differential, axis=-1))
    return phase * float(sample_rate_hz) / (2.0 * np.pi)


def estimate_fft_peak(iq: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    differential = iq[..., 1:] * np.conj(iq[..., :-1])
    spectrum = np.abs(np.fft.fft(differential, axis=-1))
    peak = np.argmax(spectrum, axis=-1)
    frequencies = np.fft.fftfreq(differential.shape[-1], d=1.0 / float(sample_rate_hz))
    return frequencies[peak]


def classify_abs_frequency(fd_hz: np.ndarray, boundaries_hz: list[float]) -> np.ndarray:
    return np.digitize(np.abs(np.asarray(fd_hz, dtype=float)), np.asarray(boundaries_hz, dtype=float), right=False).astype(np.int64)


def frequency_baseline(iq: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    sample_rate = float(config["data"]["sample_rate_hz"])
    boundaries, _ = class_boundaries_hz(config)
    phase_fd = estimate_phase_slope(iq, sample_rate)
    fft_fd = estimate_fft_peak(iq, sample_rate)
    return {
        "phase_slope_hz": phase_fd,
        "phase_slope_pred": classify_abs_frequency(phase_fd, boundaries),
        "fft_peak_hz": fft_fd,
        "fft_peak_pred": classify_abs_frequency(fft_fd, boundaries),
        "class_boundaries_hz": boundaries,
    }


def handcrafted_features(iq: np.ndarray, sample_rate_hz: float, sample_stride: int = 1) -> np.ndarray:
    iq = np.asarray(iq)
    if iq.ndim == 3 and iq.shape[-1] == 2:
        iq = iq[..., 0] + 1j * iq[..., 1]
    iq = np.asarray(iq, dtype=np.complex64)
    sample_stride = max(1, int(sample_stride))
    if sample_stride > 1:
        iq = iq[..., ::sample_stride]
        sample_rate_hz = float(sample_rate_hz) / sample_stride
    differential = iq[..., 1:] * np.conj(iq[..., :-1])
    phase = np.angle(differential)
    magnitude = np.abs(iq)
    power = magnitude ** 2
    rfft = np.abs(np.fft.fft(iq, axis=-1))
    freqs = np.abs(np.fft.fftfreq(iq.shape[-1], d=1.0 / float(sample_rate_hz)))
    weight = rfft + 1e-12
    centroid = (weight * freqs).sum(axis=-1) / weight.sum(axis=-1)
    spread = np.sqrt((weight * (freqs - centroid[..., None]) ** 2).sum(axis=-1) / weight.sum(axis=-1))
    phase_slope = estimate_phase_slope(iq, sample_rate_hz)
    return np.column_stack([
        magnitude.mean(axis=-1), magnitude.std(axis=-1), power.mean(axis=-1),
        np.mean(np.abs(differential), axis=-1), np.std(phase, axis=-1),
        phase_slope, centroid, spread,
        np.mean(iq.real, axis=-1), np.std(iq.real, axis=-1),
        np.mean(iq.imag, axis=-1), np.std(iq.imag, axis=-1),
    ]).astype(np.float32)


@dataclass
class NearestCentroid:
    centroids: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NearestCentroid":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=np.int64)
        self.centroids = np.vstack([x[y == cls].mean(axis=0) for cls in range(int(y.max()) + 1)])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.centroids is None:
            raise RuntimeError("NearestCentroid must be fitted before predict")
        distances = ((np.asarray(x)[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=-1)
        return np.argmin(distances, axis=1).astype(np.int64)


def optional_svm(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except ModuleNotFoundError as error:
        raise RuntimeError("SVM baseline requires scikit-learn; install requirements.txt") from error
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=0))
    model.fit(x_train, y_train)
    return model.predict(x_test).astype(np.int64)


def regression_metrics(y_true_hz: np.ndarray, y_pred_hz: np.ndarray) -> dict[str, float]:
    error = np.asarray(y_pred_hz, dtype=float) - np.asarray(y_true_hz, dtype=float)
    return {"mae_hz": float(np.mean(np.abs(error))), "rmse_hz": float(np.sqrt(np.mean(error ** 2)))}
