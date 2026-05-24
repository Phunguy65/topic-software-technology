"""Training utilities for the MNIST CNN."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tensorflow import keras


DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 128
DEFAULT_VALIDATION_SPLIT = 0.1
DEFAULT_EARLY_STOPPING_PATIENCE = 3


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and runtime settings for training."""

    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    validation_split: float = DEFAULT_VALIDATION_SPLIT
    early_stopping_patience: int = DEFAULT_EARLY_STOPPING_PATIENCE
    verbose: int = 1
    model_save_path: Path | None = None


def build_callbacks(config: TrainingConfig) -> list[keras.callbacks.Callback]:
    """Construct training callbacks based on the config."""
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.early_stopping_patience,
            restore_best_weights=True,
            verbose=config.verbose,
        )
    ]
    if config.model_save_path is not None:
        config.model_save_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=str(config.model_save_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=config.verbose,
            )
        )
    return callbacks


def train_model(
    model: keras.Model,
    x_train: np.ndarray,
    y_train_oh: np.ndarray,
    config: TrainingConfig | None = None,
) -> keras.callbacks.History:
    """Train a compiled CNN on the given data and return the Keras history."""
    cfg = config or TrainingConfig()
    history = model.fit(
        x_train,
        y_train_oh,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        validation_split=cfg.validation_split,
        callbacks=build_callbacks(cfg),
        verbose=cfg.verbose,
    )
    return history
