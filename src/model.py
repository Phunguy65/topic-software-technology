"""CNN model architecture per Chapter 5 specification.

Architecture (421,642 trainable parameters):
    Input(28, 28, 1)
    Conv2D(32, 3x3, ReLU, padding=same)        ->  28x28x32
    MaxPooling2D(2x2)                          ->  14x14x32
    Conv2D(64, 3x3, ReLU, padding=same)        ->  14x14x64
    MaxPooling2D(2x2)                          ->   7x7x64
    Flatten                                     ->  3136
    Dense(128, ReLU)
    Dropout(0.5)
    Dense(10, Softmax)
"""
from __future__ import annotations

from tensorflow import keras

from src.data_loader import IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CHANNELS, NUM_CLASSES


CONV1_FILTERS = 32
CONV2_FILTERS = 64
KERNEL_SIZE = (3, 3)
POOL_SIZE = (2, 2)
DENSE_UNITS = 128
DROPOUT_RATE = 0.5
DEFAULT_LEARNING_RATE = 0.001
EXPECTED_PARAMS = 421_642


def build_cnn(
    input_shape: tuple[int, int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CHANNELS),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = DROPOUT_RATE,
) -> keras.Model:
    """Construct the CNN classifier described in Chapter 5.

    Args:
        input_shape: Shape of input images (H, W, C).
        num_classes: Number of output classes.
        dropout_rate: Dropout probability applied after the dense layer.

    Returns:
        An uncompiled `keras.Model`.
    """
    model = keras.Sequential(
        [
            keras.layers.Input(shape=input_shape, name="input"),
            keras.layers.Conv2D(
                CONV1_FILTERS,
                KERNEL_SIZE,
                activation="relu",
                padding="same",
                name="conv1",
            ),
            keras.layers.MaxPooling2D(POOL_SIZE, name="pool1"),
            keras.layers.Conv2D(
                CONV2_FILTERS,
                KERNEL_SIZE,
                activation="relu",
                padding="same",
                name="conv2",
            ),
            keras.layers.MaxPooling2D(POOL_SIZE, name="pool2"),
            keras.layers.Flatten(name="flatten"),
            keras.layers.Dense(DENSE_UNITS, activation="relu", name="dense1"),
            keras.layers.Dropout(dropout_rate, name="dropout"),
            keras.layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="mnist_cnn",
    )
    return model


def compile_cnn(
    model: keras.Model,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> keras.Model:
    """Compile the model with Adam optimizer and categorical cross-entropy loss."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_and_compile_cnn(
    input_shape: tuple[int, int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CHANNELS),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = DROPOUT_RATE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> keras.Model:
    """Convenience: build then compile the CNN."""
    model = build_cnn(input_shape, num_classes, dropout_rate)
    return compile_cnn(model, learning_rate)
