"""Tests for src.model."""
from __future__ import annotations

import numpy as np
import pytest

from src.model import (
    DENSE_UNITS,
    DROPOUT_RATE,
    EXPECTED_PARAMS,
    build_and_compile_cnn,
    build_cnn,
    compile_cnn,
)


class TestBuildCNN:
    def test_input_shape(self):
        model = build_cnn()
        assert model.input_shape == (None, 28, 28, 1)

    def test_output_shape(self):
        model = build_cnn()
        assert model.output_shape == (None, 10)

    def test_total_parameters_match_report(self):
        model = build_cnn()
        assert model.count_params() == EXPECTED_PARAMS

    def test_layer_sequence(self):
        model = build_cnn()
        layer_names = [layer.name for layer in model.layers]
        assert layer_names == [
            "conv1",
            "pool1",
            "conv2",
            "pool2",
            "flatten",
            "dense1",
            "dropout",
            "output",
        ]

    def test_dense_units(self):
        model = build_cnn()
        dense = model.get_layer("dense1")
        assert dense.units == DENSE_UNITS

    def test_dropout_rate(self):
        model = build_cnn()
        dropout = model.get_layer("dropout")
        assert dropout.rate == DROPOUT_RATE

    def test_output_activation_is_softmax(self):
        model = build_cnn()
        output = model.get_layer("output")
        assert output.activation.__name__ == "softmax"

    def test_supports_custom_dropout(self):
        model = build_cnn(dropout_rate=0.3)
        assert model.get_layer("dropout").rate == 0.3


class TestCompileCNN:
    def test_optimizer_is_adam(self):
        model = build_and_compile_cnn()
        assert "Adam" in type(model.optimizer).__name__

    def test_default_learning_rate(self):
        model = build_and_compile_cnn()
        lr = float(model.optimizer.learning_rate.numpy())
        assert lr == pytest.approx(0.001)

    def test_custom_learning_rate(self):
        model = build_cnn()
        compile_cnn(model, learning_rate=0.005)
        lr = float(model.optimizer.learning_rate.numpy())
        assert lr == pytest.approx(0.005)

    def test_loss_is_categorical_crossentropy(self):
        model = build_and_compile_cnn()
        assert "categorical_crossentropy" in str(model.loss).lower() or model.loss == "categorical_crossentropy"


class TestForwardPass:
    def test_predict_output_shape(self, synthetic_dataset):
        x, _, _ = synthetic_dataset
        model = build_and_compile_cnn()
        preds = model.predict(x, verbose=0)
        assert preds.shape == (x.shape[0], 10)

    def test_predict_outputs_are_probabilities(self, synthetic_dataset):
        x, _, _ = synthetic_dataset
        model = build_and_compile_cnn()
        preds = model.predict(x, verbose=0)
        assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-5)
        assert (preds >= 0).all()
        assert (preds <= 1).all()
