"""Smoke tests for the main pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import main as main_module
from src.data_loader import MnistData


@pytest.fixture
def fake_mnist():
    """Tiny synthetic dataset masquerading as MNIST."""
    rng = np.random.default_rng(0)
    x_train = rng.random(size=(64, 28, 28, 1), dtype=np.float32)
    y_train = rng.integers(0, 10, size=64)
    x_test = rng.random(size=(32, 28, 28, 1), dtype=np.float32)
    y_test = rng.integers(0, 10, size=32)
    from src.data_loader import one_hot_encode

    return MnistData(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        y_train_oh=one_hot_encode(y_train),
        y_test_oh=one_hot_encode(y_test),
    )


class TestRunPipeline:
    def test_quick_run_produces_artifacts(self, tmp_path: Path, fake_mnist):
        figures_dir = tmp_path / "figures"
        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        model_path = models_dir / "cnn.keras"

        with (
            mock.patch.object(main_module, "load_mnist", return_value=fake_mnist),
            mock.patch.object(main_module, "FIGURES_DIR", figures_dir),
            mock.patch.object(main_module, "MODELS_DIR", models_dir),
            mock.patch.object(main_module, "REPORTS_DIR", reports_dir),
            mock.patch.object(main_module, "MODEL_PATH", model_path),
        ):
            args = argparse.Namespace(
                epochs=1,
                batch_size=16,
                seed=42,
                validation_split=0.1,
                patience=3,
                quick=True,
            )
            summary = main_module.run_pipeline(args)

        assert "test_accuracy" in summary
        assert summary["model_path"] == str(model_path)
        assert (figures_dir / "training_history.png").exists()
        assert (figures_dir / "confusion_matrix.png").exists()
        assert (figures_dir / "class_distribution.png").exists()
        assert (reports_dir / "classification_report.txt").exists()
        assert (reports_dir / "metrics.json").exists()
        assert (reports_dir / "summary.json").exists()
        assert model_path.exists()


class TestParseArgs:
    def test_defaults(self):
        with mock.patch("sys.argv", ["main.py"]):
            args = main_module.parse_args()
        assert args.epochs == 10
        assert args.batch_size == 128
        assert args.seed == 42
        assert args.quick is False

    def test_quick_flag(self):
        with mock.patch("sys.argv", ["main.py", "--quick"]):
            args = main_module.parse_args()
        assert args.quick is True

    def test_custom_epochs(self):
        with mock.patch("sys.argv", ["main.py", "--epochs", "3"]):
            args = main_module.parse_args()
        assert args.epochs == 3
