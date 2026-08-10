from __future__ import annotations

import numpy as np


def packet_power(iq: np.ndarray) -> np.ndarray:
    iq = np.asarray(iq)
    return np.mean(np.abs(iq) ** 2, axis=-1)


def add_awgn(iq: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    power = packet_power(iq)
    noise_power = power / (10.0 ** (float(snr_db) / 10.0))
    scale = np.sqrt(noise_power / 2.0)[..., None]
    noise = scale * (rng.normal(size=iq.shape) + 1j * rng.normal(size=iq.shape))
    return (iq + noise).astype(np.complex64)


def add_independent_cfo(iq: np.ndarray, cfo_hz: float | np.ndarray, sample_rate_hz: float) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    n = np.arange(iq.shape[-1], dtype=float)
    phase = 2.0 * np.pi * np.asarray(cfo_hz)[..., None] * n / float(sample_rate_hz)
    return (iq * np.exp(1j * phase)).astype(np.complex64)


def add_phase_offset(iq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    phase = rng.uniform(-np.pi, np.pi, size=iq.shape[:-1])
    return (iq * np.exp(1j * phase[..., None])).astype(np.complex64)


def circular_shift(iq: np.ndarray, shift: int | np.ndarray) -> np.ndarray:
    iq = np.asarray(iq)
    shifts = np.broadcast_to(np.asarray(shift), iq.shape[:-1]).ravel()
    result = np.empty_like(iq)
    for index, amount in enumerate(shifts):
        result.reshape((-1, iq.shape[-1]))[index] = np.roll(iq.reshape((-1, iq.shape[-1]))[index], int(amount))
    return result


def apply_gain(iq: np.ndarray, gain_db: float | np.ndarray) -> np.ndarray:
    gain = 10.0 ** (np.asarray(gain_db, dtype=float)[..., None] / 20.0)
    return (np.asarray(iq) * gain).astype(np.complex64)


def apply_rayleigh(iq: np.ndarray, rng: np.random.Generator, time_varying: bool = False) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    if time_varying:
        shape = iq.shape
    else:
        shape = iq.shape[:-1] + (1,)
    fading = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)
    return (iq * fading).astype(np.complex64)


def apply_rician(iq: np.ndarray, rng: np.random.Generator, k_factor: float = 5.0) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    diffuse = (rng.normal(size=iq.shape[:-1] + (1,)) + 1j * rng.normal(size=iq.shape[:-1] + (1,))) / np.sqrt(2.0)
    los = np.ones_like(diffuse)
    fading = np.sqrt(k_factor / (k_factor + 1.0)) * los + np.sqrt(1.0 / (k_factor + 1.0)) * diffuse
    return (iq * fading).astype(np.complex64)


def apply_fractional_shift(iq: np.ndarray, shift_samples: float) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.complex64)
    n = np.arange(iq.shape[-1], dtype=float)
    result = np.empty_like(iq)
    integer = int(np.floor(shift_samples))
    frac = float(shift_samples - integer)
    rolled = np.roll(iq, integer, axis=-1)
    result[..., :-1] = (1.0 - frac) * rolled[..., :-1] + frac * rolled[..., 1:]
    result[..., -1] = rolled[..., -1]
    return result.astype(np.complex64)
