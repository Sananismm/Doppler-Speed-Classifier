from __future__ import annotations

import numpy as np


def kmh_to_doppler_hz(velocity_kmh: np.ndarray | float, carrier_frequency_hz: float) -> np.ndarray:
    return np.asarray(velocity_kmh, dtype=float) * 1000.0 / 3600.0 / 299_792_458.0 * float(carrier_frequency_hz)


def sample_truncated_normal(rng: np.random.Generator, mean: float, std: float, low: float, high: float, size: int) -> np.ndarray:
    if std <= 0 or np.isclose(low, high):
        return np.full(size, mean, dtype=float)
    values: list[float] = []
    while len(values) < size:
        candidates = rng.normal(mean, std, max(1000, 4 * (size - len(values))))
        values.extend(candidates[(candidates >= low) & (candidates <= high)].tolist())
    return np.asarray(values[:size], dtype=float)


def apply_doppler(iq: np.ndarray, fd_hz: float, sample_rate_hz: float, initial_phase_rad: float = 0.0) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    n = np.arange(iq.shape[-1], dtype=float)
    rotation = np.exp(1j * (2.0 * np.pi * float(fd_hz) * n / float(sample_rate_hz) + float(initial_phase_rad)))
    return (iq * rotation).astype(np.complex64)


def generate_variant(iq: np.ndarray, class_config: dict, rng: np.random.Generator, sample_rate_hz: float, carrier_frequency_hz: float, direction_mode: str = "balanced") -> tuple[np.ndarray, dict]:
    velocity = sample_truncated_normal(rng, float(class_config["velocity_mean_kmh"]), float(class_config["velocity_std_kmh"]), float(class_config["velocity_min_kmh"]), float(class_config["velocity_max_kmh"]), 1)[0]
    if class_config["class_name"] == "stationary":
        sign = 0
    elif direction_mode == "towards":
        sign = 1
    elif direction_mode == "away":
        sign = -1
    else:
        sign = int(rng.choice([-1, 1]))
    fd_abs = float(kmh_to_doppler_hz(velocity, carrier_frequency_hz))
    fd_signed = sign * fd_abs
    return apply_doppler(iq, fd_signed, sample_rate_hz), {
        "sampled_velocity_kmh": float(velocity),
        "direction_sign": int(sign),
        "fd_abs_hz": fd_abs,
        "fd_signed_hz": fd_signed,
    }
