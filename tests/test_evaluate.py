"""Tests for src.evaluate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tensorflow import keras

from src.evaluate import (
    EvaluationResult,
    evaluate_model,
    find_misclassified,
    predict_labels,
    save_evaluation,
)
from src.model import build_and_compile_cnn


@pytest.fixture
def small_test_set():
    rng = np.random.default_rng(7)
    x = rng.random(size=(50, 28, 28, 1), dtype=np.float32)
    y = rng.integers(0, 10, size=50)
    y_oh = keras.utils.to_categorical(y, 10)
    return x, y, y_oh


class TestPredictLabels:
    def test_output_shape(self, small_test_set):
        x, y, _ = small_test_set
        model = build_and_compile_cnn()
        preds = predict_labels(model, x)
        assert preds.shape == (len(y),)

    def test_output_values_in_label_range(self, small_test_set):
        x, _, _ = small_test_set
        model = build_and_compile_cnn()
        preds = predict_labels(model, x)
        assert preds.min() >= 0
        assert preds.max() <= 9


class TestEvaluateModel:
    def test_returns_evaluation_result(self, small_test_set):
        x, y, y_oh = small_test_set
        model = build_and_compile_cnn()
        result = evaluate_model(model, x, y, y_oh)
        assert isinstance(result, EvaluationResult)

    def test_metrics_in_valid_range(self, small_test_set):
        x, y, y_oh = small_test_set
        model = build_and_compile_cnn()
        result = evaluate_model(model, x, y, y_oh)
        assert 0.0 <= result.test_accuracy <= 1.0
        assert result.test_loss >= 0.0
        assert result.num_total == len(y)
        assert 0 <= result.num_correct <= result.num_total

    def test_confusion_matrix_shape(self, small_test_set):
        x, y, y_oh = small_test_set
        model = build_and_compile_cnn()
        result = evaluate_model(model, x, y, y_oh)
        cm = np.array(result.confusion_matrix)
        assert cm.shape == (10, 10)

    def test_confusion_matrix_row_sums_match_support(self, small_test_set):
        x, y, y_oh = small_test_set
        model = build_and_compile_cnn()
        result = evaluate_model(model, x, y, y_oh)
        cm = np.array(result.confusion_matrix)
        for class_idx in range(10):
            assert cm[class_idx].sum() == int((y == class_idx).sum())

    def test_per_class_keys_present(self, small_test_set):
        x, y, y_oh = small_test_set
        model = build_and_compile_cnn()
        result = evaluate_model(model, x, y, y_oh)
        for class_idx in range(10):
            entry = result.per_class_metrics[str(class_idx)]
            assert {"precision", "recall", "f1-score", "support"} <= set(entry.keys())


class TestSaveEvaluation:
    def test_writes_files(self, small_test_set, tmp_path: Path):
        x, y, y_oh = small_test_set
        model = build_and_compile_cnn()
        result = evaluate_model(model, x, y, y_oh)
        save_evaluation(result, tmp_path)
        assert (tmp_path / "classification_report.txt").exists()
        assert (tmp_path / "metrics.json").exists()

    def test_metrics_json_is_valid(self, small_test_set, tmp_path: Path):
        x, y, y_oh = small_test_set
        model = build_and_compile_cnn()
        result = evaluate_model(model, x, y, y_oh)
        save_evaluation(result, tmp_path)
        loaded = json.loads((tmp_path / "metrics.json").read_text())
        assert loaded["test_accuracy"] == result.test_accuracy
        assert loaded["num_total"] == result.num_total


class TestFindMisclassified:
    def test_returns_indices_of_mistakes(self):
        y_true = np.array([0, 1, 2, 3, 4])
        y_pred = np.array([0, 9, 2, 8, 4])
        wrong = find_misclassified(y_true, y_pred)
        assert set(wrong.tolist()) == {1, 3}

    def test_caps_to_max_samples(self):
        y_true = np.zeros(20, dtype=np.int64)
        y_pred = np.ones(20, dtype=np.int64)
        wrong = find_misclassified(y_true, y_pred, max_samples=5)
        assert len(wrong) == 5

    def test_empty_when_no_mistakes(self):
        y_true = np.array([0, 1, 2])
        wrong = find_misclassified(y_true, y_true)
        assert len(wrong) == 0
