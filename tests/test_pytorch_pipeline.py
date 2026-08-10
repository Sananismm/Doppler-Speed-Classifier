from __future__ import annotations

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rigorous_study.config import load_config
from rigorous_study.metrics import calibration_metrics, classification_metrics, confidence_analysis
from rigorous_study.pytorch_pipeline import ImprovedCNN1D, model_parameter_count, torch_available


@unittest.skipUnless(torch_available(), "PyTorch is optional and is not installed in this runtime")
class PyTorchPipelineTests(unittest.TestCase):
    def test_model_input_and_parameter_count(self):
        import torch

        model = ImprovedCNN1D(2, 6, 0.4)
        output = model(torch.zeros(2, 8192, 2))
        self.assertEqual(tuple(output.shape), (2, 6))
        self.assertGreater(model_parameter_count(model), 0)

    def test_config_has_gpu_training_controls(self):
        config = load_config("configs/improved_cnn.json")
        training = config["training"]
        self.assertEqual(training["max_epochs"], 40)
        self.assertEqual(training["monitor_metric"], "val_macro_f1")
        self.assertTrue(training["mixed_precision"])

    def test_research_metric_package_contains_probability_metrics(self):
        import numpy as np

        y_true = np.array([0, 1, 2, 0, 1, 2])
        probabilities = np.array([
            [0.90, 0.08, 0.02],
            [0.10, 0.80, 0.10],
            [0.05, 0.15, 0.80],
            [0.60, 0.25, 0.15],
            [0.20, 0.55, 0.25],
            [0.30, 0.25, 0.45],
        ])
        metrics = classification_metrics(y_true, probabilities.argmax(axis=1), 3, probabilities=probabilities)
        metrics.update(calibration_metrics(y_true, probabilities))
        metrics.update(confidence_analysis(y_true, probabilities))
        for key in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "top_2_accuracy", "cross_entropy_loss", "brier_score", "matthews_correlation_coefficient", "cohen_kappa", "expected_calibration_error", "maximum_calibration_error", "negative_log_likelihood", "reliability", "confidence_histogram", "accuracy_vs_coverage"]:
            self.assertIn(key, metrics)
        self.assertEqual(len(metrics["confusion_matrix"]), 3)
        self.assertEqual(len(metrics["per_class"]), 3)


if __name__ == "__main__":
    unittest.main()
