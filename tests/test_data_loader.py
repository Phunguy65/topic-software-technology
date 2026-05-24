"""Tests for src.data_loader."""
from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CHANNELS,
    NUM_CLASSES,
    flatten_for_classical_ml,
    normalize_images,
    one_hot_encode,
    set_global_seed,
)


class TestNormalizeImages:
    def test_output_dtype_is_float32(self, synthetic_images):
        result = normalize_images(synthetic_images)
        assert result.dtype == np.float32

    def test_output_shape_adds_channel_dimension(self, synthetic_images):
        result = normalize_images(synthetic_images)
        assert result.shape == (
            synthetic_images.shape[0],
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            NUM_CHANNELS,
        )

    def test_output_values_in_unit_range(self, synthetic_images):
        result = normalize_images(synthetic_images)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_max_uint8_maps_to_one(self):
        images = np.full((1, 28, 28), 255, dtype=np.uint8)
        result = normalize_images(images)
        assert np.allclose(result, 1.0)

    def test_zero_uint8_maps_to_zero(self):
        images = np.zeros((1, 28, 28), dtype=np.uint8)
        result = normalize_images(images)
        assert np.allclose(result, 0.0)

    def test_rejects_wrong_dimensionality(self):
        bad = np.zeros((28, 28), dtype=np.uint8)
        with pytest.raises(ValueError, match="3D array"):
            normalize_images(bad)

    def test_preserves_relative_intensity(self):
        images = np.zeros((1, 28, 28), dtype=np.uint8)
        images[0, 0, 0] = 0
        images[0, 0, 1] = 128
        images[0, 0, 2] = 255
        result = normalize_images(images)
        assert result[0, 0, 0, 0] < result[0, 0, 1, 0] < result[0, 0, 2, 0]


class TestOneHotEncode:
    def test_shape(self):
        labels = np.array([0, 1, 9])
        encoded = one_hot_encode(labels)
        assert encoded.shape == (3, NUM_CLASSES)

    def test_each_row_sums_to_one(self):
        labels = np.array([3, 7, 0, 9])
        encoded = one_hot_encode(labels)
        assert np.allclose(encoded.sum(axis=1), 1.0)

    def test_correct_position_is_set(self):
        labels = np.array([5])
        encoded = one_hot_encode(labels)
        assert encoded[0, 5] == 1.0
        assert encoded[0, [i for i in range(NUM_CLASSES) if i != 5]].sum() == 0.0

    def test_supports_custom_num_classes(self):
        labels = np.array([0, 1, 2])
        encoded = one_hot_encode(labels, num_classes=3)
        assert encoded.shape == (3, 3)


class TestFlattenForClassicalML:
    def test_flattens_to_2d(self, synthetic_images):
        x = normalize_images(synthetic_images)
        flat = flatten_for_classical_ml(x)
        assert flat.shape == (synthetic_images.shape[0], 28 * 28)

    def test_preserves_total_values(self, synthetic_images):
        x = normalize_images(synthetic_images)
        flat = flatten_for_classical_ml(x)
        assert np.allclose(flat.sum(), x.sum())


class TestSetGlobalSeed:
    def test_numpy_reproducible(self):
        set_global_seed(123)
        a = np.random.rand(5)
        set_global_seed(123)
        b = np.random.rand(5)
        assert np.array_equal(a, b)

    def test_different_seed_yields_different_sequence(self):
        set_global_seed(1)
        a = np.random.rand(5)
        set_global_seed(2)
        b = np.random.rand(5)
        assert not np.array_equal(a, b)


@pytest.mark.slow
class TestLoadMnist:
    """Hits the network the first time; skipped via `-m 'not slow'`."""

    def test_returns_expected_shapes(self):
        from src.data_loader import load_mnist

        data = load_mnist()
        assert data.x_train.shape == (60000, 28, 28, 1)
        assert data.x_test.shape == (10000, 28, 28, 1)
        assert data.y_train.shape == (60000,)
        assert data.y_test.shape == (10000,)
        assert data.y_train_oh.shape == (60000, 10)
        assert data.y_test_oh.shape == (10000, 10)

    def test_normalized_to_unit_range(self):
        from src.data_loader import load_mnist

        data = load_mnist()
        assert data.x_train.min() >= 0.0
        assert data.x_train.max() <= 1.0
