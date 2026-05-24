"""Tests for src.baselines."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.baselines import (
    BaselineResult,
    evaluate_classifier,
    save_baseline_results,
    train_knn,
    train_svm,
)


@pytest.fixture
def tiny_split():
    rng = np.random.default_rng(0)
    x_train = rng.random(size=(60, 784), dtype=np.float64)
    y_train = rng.integers(0, 10, size=60)
    x_test = rng.random(size=(30, 784), dtype=np.float64)
    y_test = rng.integers(0, 10, size=30)
    return x_train, y_train, x_test, y_test


class TestTrainKNN:
    def test_returns_fitted_model(self, tiny_split):
        x_train, y_train, _, _ = tiny_split
        model, elapsed = train_knn(x_train, y_train, k=3)
        assert hasattr(model, "predict")
        assert elapsed >= 0

    def test_model_can_predict(self, tiny_split):
        x_train, y_train, x_test, _ = tiny_split
        model, _ = train_knn(x_train, y_train, k=3)
        preds = model.predict(x_test)
        assert preds.shape == (len(x_test),)


class TestTrainSVM:
    def test_returns_fitted_model(self, tiny_split):
        x_train, y_train, _, _ = tiny_split
        model, elapsed = train_svm(x_train, y_train)
        assert hasattr(model, "predict")
        assert elapsed >= 0

    def test_model_can_predict(self, tiny_split):
        x_train, y_train, x_test, _ = tiny_split
        model, _ = train_svm(x_train, y_train)
        preds = model.predict(x_test)
        assert preds.shape == (len(x_test),)


class TestEvaluateClassifier:
    def test_returns_baseline_result(self, tiny_split):
        x_train, y_train, x_test, y_test = tiny_split
        model, train_time = train_knn(x_train, y_train, k=3)
        result = evaluate_classifier(
            model, x_test, y_test, "KNN_test", train_time, len(x_train)
        )
        assert isinstance(result, BaselineResult)
        assert 0.0 <= result.accuracy <= 1.0
        assert result.train_size == len(x_train)
        assert result.test_size == len(x_test)
        assert "precision" in result.classification_report.lower()


class TestSaveBaselineResults:
    def test_writes_json_and_per_classifier_reports(self, tmp_path: Path):
        results = [
            BaselineResult(
                name="KNN_k3",
                accuracy=0.97,
                train_seconds=1.0,
                predict_seconds=2.0,
                classification_report="dummy report",
                train_size=100,
                test_size=20,
            )
        ]
        save_baseline_results(results, tmp_path)
        assert (tmp_path / "baselines.json").exists()
        assert (tmp_path / "baseline_KNN_k3_report.txt").exists()

    def test_json_is_well_formed(self, tmp_path: Path):
        results = [
            BaselineResult(
                name="X",
                accuracy=0.5,
                train_seconds=0.1,
                predict_seconds=0.2,
                classification_report="r",
                train_size=10,
                test_size=5,
            )
        ]
        save_baseline_results(results, tmp_path)
        payload = json.loads((tmp_path / "baselines.json").read_text())
        assert isinstance(payload, list)
        assert payload[0]["name"] == "X"
        assert payload[0]["accuracy"] == 0.5
