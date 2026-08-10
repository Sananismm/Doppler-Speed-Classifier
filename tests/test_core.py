from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.metrics import classification_metrics, wilson_interval
from rigorous_study.preprocess import preprocess_iq
from rigorous_study.robustness import add_awgn, add_independent_cfo, apply_fractional_shift
from rigorous_study.spectrogram import stft_magnitude
from rigorous_study.signal import apply_doppler, kmh_to_doppler_hz
from rigorous_study.splitting import assert_no_frame_leakage, grouped_frame_split


class CoreTests(unittest.TestCase):
    def test_doppler_phase_increment(self):
        fs = 1_000_000.0
        fd = 100.0
        signal = np.ones(1024, dtype=np.complex64)
        shifted = apply_doppler(signal, fd, fs)
        observed = np.angle(shifted[1] * np.conj(shifted[0]))
        self.assertAlmostEqual(float(observed), float(2 * np.pi * fd / fs), places=5)
        self.assertGreater(kmh_to_doppler_hz(230.0, 433e6), 0)

    def test_grouped_split_reproducible_and_disjoint(self):
        frames = np.arange(100)
        first = grouped_frame_split(frames, 0.7, 0.15, 0.15, 11)
        second = grouped_frame_split(frames, 0.7, 0.15, 0.15, 11)
        self.assertEqual(first, second)
        groups = {}
        for frame, split in first.items():
            groups.setdefault(split, set()).add(frame)
        self.assertEqual(sum(len(x) for x in groups.values()), 100)
        self.assertEqual(set().union(*groups.values()), set(frames))

    def test_leakage_assertion(self):
        manifest = np.array([(0, "train"), (0, "validation")], dtype=object)
        import pandas as pd
        frame = pd.DataFrame({"original_frame_id": manifest[:, 0], "split": manifest[:, 1], "synthetic_class": ["a", "b"]})
        with self.assertRaises(AssertionError):
            assert_no_frame_leakage(frame)

    def test_preprocessing_normalizes_each_packet(self):
        rng = np.random.default_rng(1)
        rows = rng.normal(size=(4, 32)).astype(np.float32)
        x = preprocess_iq(rows)
        self.assertEqual(x.shape, (4, 16, 2))
        self.assertTrue(np.allclose(x.mean(axis=1), 0.0, atol=1e-6))
        self.assertTrue(np.allclose(np.sqrt(np.mean(np.sum(x ** 2, axis=2), axis=1)), 1.0, atol=1e-6))

    def test_noise_snr_and_cfo_shapes(self):
        rng = np.random.default_rng(2)
        signal = np.ones((3, 128), dtype=np.complex64)
        noisy = add_awgn(signal, 10.0, rng)
        self.assertEqual(noisy.shape, signal.shape)
        shifted = add_independent_cfo(signal, np.array([0.0, 10.0, -10.0]), 1_000_000.0)
        self.assertEqual(shifted.shape, signal.shape)
        self.assertTrue(np.isfinite(shifted).all())

    def test_fractional_shift_shape(self):
        signal = np.arange(10, dtype=np.float32).astype(np.complex64)[None, :]
        shifted = apply_fractional_shift(signal, 0.5)
        self.assertEqual(shifted.shape, signal.shape)
        self.assertTrue(np.isfinite(shifted).all())

    def test_spectrogram_shape(self):
        rng = np.random.default_rng(3)
        iq = (rng.normal(size=(2, 512)) + 1j * rng.normal(size=(2, 512))).astype(np.complex64)
        spec = stft_magnitude(iq, n_fft=64, hop_length=16, max_frames=8)
        self.assertEqual(spec.shape, (2, 33, 8, 1))
        self.assertTrue(np.isfinite(spec).all())

    def test_metrics_and_wilson_interval(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        probabilities = np.array([[.9, .1, 0], [.8, .2, 0], [.1, .8, .1], [.1, .7, .2], [.1, .2, .7], [.1, .4, .5]])
        result = classification_metrics(y_true, probabilities.argmax(axis=1), 3, probabilities)
        self.assertEqual(result["n"], 6)
        self.assertGreater(result["accuracy"], 0.8)
        self.assertEqual(len(result["confusion_matrix"]), 3)
        low, high = wilson_interval(9, 10)
        self.assertLess(low, 0.9)
        self.assertGreater(high, 0.9)


if __name__ == "__main__":
    unittest.main()
