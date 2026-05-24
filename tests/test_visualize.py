"""Tests for src.visualize."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tensorflow import keras

from src.visualize import (
    plot_confusion_matrix,
    plot_dataset_distribution,
    plot_sample_predictions,
    plot_training_history,
)


def _fake_history(epochs: int = 3) -> keras.callbacks.History:
    history = keras.callbacks.History()
    history.history = {
        "loss": [0.5, 0.3, 0.2][:epochs],
        "accuracy": [0.8, 0.9, 0.95][:epochs],
        "val_loss": [0.6, 0.4, 0.3][:epochs],
        "val_accuracy": [0.78, 0.88, 0.93][:epochs],
    }
    return history


class TestPlotTrainingHistory:
    def test_creates_file(self, tmp_path: Path):
        path = plot_training_history(_fake_history(), tmp_path / "hist.png")
        assert path.exists()
        assert path.stat().st_size > 0

    def test_handles_missing_validation_metrics(self, tmp_path: Path):
        history = keras.callbacks.History()
        history.history = {"loss": [0.5, 0.3], "accuracy": [0.8, 0.9]}
        path = plot_training_history(history, tmp_path / "hist.png")
        assert path.exists()

    def test_creates_parent_directory(self, tmp_path: Path):
        nested = tmp_path / "nested" / "deeper" / "hist.png"
        plot_training_history(_fake_history(), nested)
        assert nested.exists()


class TestPlotConfusionMatrix:
    def test_creates_file(self, tmp_path: Path):
        cm = np.eye(10, dtype=int) * 100
        path = plot_confusion_matrix(cm, tmp_path / "cm.png")
        assert path.exists()
        assert path.stat().st_size > 0

    def test_accepts_list_input(self, tmp_path: Path):
        cm_list = [[1 if i == j else 0 for j in range(10)] for i in range(10)]
        path = plot_confusion_matrix(cm_list, tmp_path / "cm.png")
        assert path.exists()

    def test_accepts_custom_class_names(self, tmp_path: Path):
        cm = np.zeros((10, 10), dtype=int)
        names = [f"d{i}" for i in range(10)]
        path = plot_confusion_matrix(cm, tmp_path / "cm.png", class_names=names)
        assert path.exists()


class TestPlotSamplePredictions:
    def test_creates_file(self, tmp_path: Path):
        rng = np.random.default_rng(0)
        images = rng.random(size=(8, 28, 28, 1), dtype=np.float32)
        y_true = rng.integers(0, 10, size=8)
        y_pred = rng.integers(0, 10, size=8)
        path = plot_sample_predictions(
            images, y_true, y_pred, tmp_path / "samples.png"
        )
        assert path.exists()

    def test_caps_at_num_samples(self, tmp_path: Path):
        rng = np.random.default_rng(0)
        images = rng.random(size=(50, 28, 28, 1), dtype=np.float32)
        y_true = rng.integers(0, 10, size=50)
        y_pred = rng.integers(0, 10, size=50)
        path = plot_sample_predictions(
            images, y_true, y_pred, tmp_path / "samples.png", num_samples=4
        )
        assert path.exists()

    def test_with_explicit_indices(self, tmp_path: Path):
        rng = np.random.default_rng(0)
        images = rng.random(size=(50, 28, 28, 1), dtype=np.float32)
        y_true = rng.integers(0, 10, size=50)
        y_pred = rng.integers(0, 10, size=50)
        idx = np.array([0, 5, 10, 15])
        path = plot_sample_predictions(
            images, y_true, y_pred, tmp_path / "samples.png", indices=idx
        )
        assert path.exists()


class TestPlotDatasetDistribution:
    def test_creates_file(self, tmp_path: Path):
        y = np.array([0, 0, 1, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 9])
        path = plot_dataset_distribution(y, tmp_path / "dist.png")
        assert path.exists()

    def test_handles_missing_classes(self, tmp_path: Path):
        y = np.array([0, 0, 0, 1, 1])
        path = plot_dataset_distribution(y, tmp_path / "dist.png")
        assert path.exists()
