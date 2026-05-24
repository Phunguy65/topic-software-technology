"""Shared pytest fixtures."""
from __future__ import annotations

import os

import numpy as np
import pytest


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


@pytest.fixture(scope="session", autouse=True)
def _suppress_tf_warnings() -> None:
    """Reduce TF logging noise during tests."""
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")


@pytest.fixture
def synthetic_images() -> np.ndarray:
    """Synthetic uint8 image batch shaped like raw MNIST."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(20, 28, 28), dtype=np.uint8)


@pytest.fixture
def synthetic_labels() -> np.ndarray:
    """Integer labels matching `synthetic_images`."""
    rng = np.random.default_rng(1)
    return rng.integers(0, 10, size=20, dtype=np.int64)


@pytest.fixture
def synthetic_dataset(synthetic_images, synthetic_labels):
    """Normalized batch + one-hot labels."""
    from src.data_loader import normalize_images, one_hot_encode

    x = normalize_images(synthetic_images)
    y_oh = one_hot_encode(synthetic_labels)
    return x, synthetic_labels, y_oh
