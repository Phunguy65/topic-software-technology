"""Plot training history, confusion matrix, and sample predictions."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tensorflow import keras

from src.data_loader import NUM_CLASSES


def plot_training_history(
    history: keras.callbacks.History,
    output_path: Path,
) -> Path:
    """Plot accuracy and loss curves from a Keras History object."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = history.history
    epochs_range = range(1, len(metrics["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs_range, metrics["accuracy"], label="Train")
    if "val_accuracy" in metrics:
        axes[0].plot(epochs_range, metrics["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy theo epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, metrics["loss"], label="Train")
    if "val_loss" in metrics:
        axes[1].plot(epochs_range, metrics["val_loss"], label="Validation")
    axes[1].set_title("Loss theo epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    output_path: Path,
    class_names: list[str] | None = None,
) -> Path:
    """Plot a heatmap of the confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_array = np.asarray(cm)
    labels = class_names or [str(i) for i in range(NUM_CLASSES)]

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix - MNIST Test Set")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sample_predictions(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    indices: np.ndarray | None = None,
    num_samples: int = 16,
) -> Path:
    """Plot a grid of sample predictions, marking errors in red."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if indices is None:
        indices = np.arange(min(num_samples, len(images)))
    else:
        indices = indices[:num_samples]

    cols = 4
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, idx in zip(axes_flat, indices):
        img = images[idx].reshape(28, 28)
        ax.imshow(img, cmap="gray")
        true_label = int(y_true[idx])
        pred_label = int(y_pred[idx])
        is_correct = true_label == pred_label
        color = "green" if is_correct else "red"
        ax.set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(indices):]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_dataset_distribution(
    y: np.ndarray,
    output_path: Path,
    title: str = "Phân phối lớp - Training set",
) -> Path:
    """Plot a bar chart of class distribution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(y, minlength=NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(NUM_CLASSES), counts, color="steelblue")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xlabel("Chữ số")
    ax.set_ylabel("Số lượng mẫu")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
