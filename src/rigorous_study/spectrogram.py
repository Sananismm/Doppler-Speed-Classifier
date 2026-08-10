from __future__ import annotations

import numpy as np


def stft_magnitude(iq: np.ndarray, n_fft: int = 256, hop_length: int = 64, max_frames: int | None = 128) -> np.ndarray:
    iq = np.asarray(iq)
    if iq.ndim == 3 and iq.shape[-1] == 2:
        iq = iq[..., 0] + 1j * iq[..., 1]
    window = np.hanning(n_fft).astype(np.float32)
    frame_count = max(1, 1 + (iq.shape[-1] - n_fft) // hop_length)
    if max_frames is not None:
        frame_count = min(frame_count, int(max_frames))
    output = np.empty((iq.shape[0], n_fft // 2 + 1, frame_count, 1), dtype=np.float32)
    for frame in range(frame_count):
        start = frame * hop_length
        segment = iq[..., start:start + n_fft]
        if segment.shape[-1] < n_fft:
            segment = np.pad(segment, [(0, 0), (0, n_fft - segment.shape[-1])])
        spectrum = np.fft.fft(segment * window, axis=-1)[..., : n_fft // 2 + 1]
        output[..., frame, 0] = np.log1p(np.abs(spectrum))
    return output
