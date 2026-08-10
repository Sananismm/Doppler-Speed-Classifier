from __future__ import annotations

import numpy as np


def interleaved_to_complex(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim == 1:
        rows = rows[None, :]
    if rows.shape[1] % 2:
        raise ValueError("Interleaved I/Q rows must contain an even number of values")
    return rows[:, 0::2].astype(np.float32) + 1j * rows[:, 1::2].astype(np.float32)


def preprocess_iq(rows: np.ndarray, remove_dc: bool = True, normalize_rms: bool = True, epsilon: float = 1e-12) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim == 2 and rows.shape[1] % 2 == 0:
        i = rows[:, 0::2].copy()
        q = rows[:, 1::2].copy()
    elif rows.ndim == 3 and rows.shape[-1] == 2:
        i = rows[..., 0].copy()
        q = rows[..., 1].copy()
    else:
        raise ValueError(f"Expected interleaved rows or (..., samples, 2), got {rows.shape}")
    invalid = ~np.isfinite(i) | ~np.isfinite(q)
    i[invalid] = 0.0
    q[invalid] = 0.0
    if remove_dc:
        i -= np.mean(i, axis=1, keepdims=True)
        q -= np.mean(q, axis=1, keepdims=True)
    if normalize_rms:
        rms = np.sqrt(np.mean(i * i + q * q, axis=1, keepdims=True))
        rms = np.maximum(rms, float(epsilon))
        i /= rms
        q /= rms
    return np.stack([i, q], axis=-1).astype(np.float32)


def to_representation(iq: np.ndarray, representation: str) -> np.ndarray:
    iq = np.asarray(iq, dtype=np.float32)
    if representation == "iq":
        return iq
    i, q = iq[..., 0], iq[..., 1]
    if representation == "amplitude_phase":
        return np.stack([np.sqrt(i * i + q * q), np.arctan2(q, i)], axis=-1).astype(np.float32)
    if representation == "magnitude_only":
        return np.sqrt(i * i + q * q)[..., None].astype(np.float32)
    if representation == "phase_only":
        return np.arctan2(q, i)[..., None].astype(np.float32)
    raise ValueError(f"Unknown representation: {representation}")
