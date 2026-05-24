"""MNIST data loading and preprocessing."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from tensorflow import keras


RANDOM_SEED = 42
NUM_CLASSES = 10
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
NUM_CHANNELS = 1


@dataclass(frozen=True)
class MnistData:
    """Container for preprocessed MNIST splits.

    Attributes:
        x_train: Training images, shape (60000, 28, 28, 1), float32 in [0, 1].
        y_train: Training labels, shape (60000,), int.
        x_test: Test images, shape (10000, 28, 28, 1), float32 in [0, 1].
        y_test: Test labels, shape (10000,), int.
        y_train_oh: One-hot encoded training labels, shape (60000, 10).
        y_test_oh: One-hot encoded test labels, shape (10000, 10).
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    y_train_oh: np.ndarray
    y_test_oh: np.ndarray


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set seeds for Python, NumPy, and TensorFlow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Normalize uint8 images to float32 in [0, 1] with channel dimension.

    Args:
        images: Array shape (N, 28, 28) with uint8 values in [0, 255].

    Returns:
        Array shape (N, 28, 28, 1) with float32 values in [0, 1].
    """
    if images.ndim != 3:
        raise ValueError(
            f"Expected 3D array (N, H, W), got shape {images.shape}"
        )
    return images.reshape(-1, IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CHANNELS).astype(
        "float32"
    ) / 255.0


def one_hot_encode(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """One-hot encode integer labels.

    Args:
        labels: 1D array of integer labels in [0, num_classes).
        num_classes: Total number of classes.

    Returns:
        2D array of shape (len(labels), num_classes).
    """
    return keras.utils.to_categorical(labels, num_classes)


def load_mnist(seed: int = RANDOM_SEED) -> MnistData:
    """Load and preprocess MNIST.

    Returns a MnistData container with normalized images and both raw + one-hot labels.
    """
    set_global_seed(seed)
    (x_train_raw, y_train), (x_test_raw, y_test) = keras.datasets.mnist.load_data()
    x_train = normalize_images(x_train_raw)
    x_test = normalize_images(x_test_raw)
    y_train_oh = one_hot_encode(y_train)
    y_test_oh = one_hot_encode(y_test)
    return MnistData(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        y_train_oh=y_train_oh,
        y_test_oh=y_test_oh,
    )


def flatten_for_classical_ml(images: np.ndarray) -> np.ndarray:
    """Flatten (N, 28, 28, 1) tensor to (N, 784) matrix for KNN/SVM."""
    return images.reshape(images.shape[0], -1)
