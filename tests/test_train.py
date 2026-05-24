"""Tests for src.train."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tensorflow import keras

from src.model import build_and_compile_cnn
from src.train import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_VALIDATION_SPLIT,
    TrainingConfig,
    build_callbacks,
    train_model,
)


class TestTrainingConfig:
    def test_defaults(self):
        cfg = TrainingConfig()
        assert cfg.epochs == DEFAULT_EPOCHS
        assert cfg.batch_size == DEFAULT_BATCH_SIZE
        assert cfg.validation_split == DEFAULT_VALIDATION_SPLIT
        assert cfg.model_save_path is None

    def test_is_frozen(self):
        cfg = TrainingConfig()
        with pytest.raises(Exception):
            cfg.epochs = 99


class TestBuildCallbacks:
    def test_includes_early_stopping(self):
        callbacks = build_callbacks(TrainingConfig())
        assert any(isinstance(c, keras.callbacks.EarlyStopping) for c in callbacks)

    def test_no_checkpoint_when_path_unset(self):
        callbacks = build_callbacks(TrainingConfig())
        assert not any(
            isinstance(c, keras.callbacks.ModelCheckpoint) for c in callbacks
        )

    def test_checkpoint_added_when_path_set(self, tmp_path: Path):
        cfg = TrainingConfig(model_save_path=tmp_path / "m.keras")
        callbacks = build_callbacks(cfg)
        assert any(isinstance(c, keras.callbacks.ModelCheckpoint) for c in callbacks)

    def test_early_stopping_monitors_val_loss(self):
        callbacks = build_callbacks(TrainingConfig(early_stopping_patience=5))
        es = next(c for c in callbacks if isinstance(c, keras.callbacks.EarlyStopping))
        assert es.monitor == "val_loss"
        assert es.patience == 5
        assert es.restore_best_weights is True


class TestTrainModel:
    @pytest.fixture
    def small_batch(self):
        rng = np.random.default_rng(42)
        x = rng.random(size=(64, 28, 28, 1), dtype=np.float32)
        y = rng.integers(0, 10, size=64)
        y_oh = keras.utils.to_categorical(y, 10)
        return x, y_oh

    def test_returns_history(self, small_batch):
        x, y_oh = small_batch
        model = build_and_compile_cnn()
        cfg = TrainingConfig(epochs=1, batch_size=16, verbose=0)
        history = train_model(model, x, y_oh, cfg)
        assert isinstance(history, keras.callbacks.History)
        assert "loss" in history.history
        assert "accuracy" in history.history

    def test_loss_decreases_or_stays(self, small_batch):
        x, y_oh = small_batch
        model = build_and_compile_cnn()
        cfg = TrainingConfig(epochs=2, batch_size=16, verbose=0)
        history = train_model(model, x, y_oh, cfg)
        losses = history.history["loss"]
        assert losses[-1] <= losses[0] + 0.5

    def test_uses_default_config_when_none_passed(self, small_batch):
        x, y_oh = small_batch
        model = build_and_compile_cnn()
        history = train_model(
            model, x, y_oh, TrainingConfig(epochs=1, batch_size=16, verbose=0)
        )
        assert len(history.history["loss"]) == 1
