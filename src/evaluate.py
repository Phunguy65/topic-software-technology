"""Evaluation utilities: test set scoring, classification report, confusion matrix."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)
from tensorflow import keras

from src.data_loader import NUM_CLASSES


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregate metrics produced by evaluating a classifier on the test set."""

    test_loss: float
    test_accuracy: float
    num_correct: int
    num_total: int
    confusion_matrix: list[list[int]]
    classification_report: str
    per_class_metrics: dict[str, dict[str, float]]


def predict_labels(model: keras.Model, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Return predicted integer labels for inputs `x`."""
    probabilities = model.predict(x, batch_size=batch_size, verbose=0)
    return np.argmax(probabilities, axis=1)


def evaluate_model(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_test_oh: np.ndarray,
) -> EvaluationResult:
    """Evaluate a trained model and return aggregate metrics."""
    test_loss, test_accuracy = model.evaluate(x_test, y_test_oh, verbose=0)
    y_pred = predict_labels(model, x_test)
    num_correct = int(np.sum(y_pred == y_test))
    num_total = int(len(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=list(range(NUM_CLASSES)))
    target_names = [str(i) for i in range(NUM_CLASSES)]
    report_str = classification_report(
        y_test, y_pred, target_names=target_names, digits=4
    )
    report_dict = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True
    )
    per_class = {
        name: {
            "precision": float(report_dict[name]["precision"]),
            "recall": float(report_dict[name]["recall"]),
            "f1-score": float(report_dict[name]["f1-score"]),
            "support": float(report_dict[name]["support"]),
        }
        for name in target_names
    }
    return EvaluationResult(
        test_loss=float(test_loss),
        test_accuracy=float(test_accuracy),
        num_correct=num_correct,
        num_total=num_total,
        confusion_matrix=cm.tolist(),
        classification_report=report_str,
        per_class_metrics=per_class,
    )


def save_evaluation(result: EvaluationResult, reports_dir: Path) -> None:
    """Persist evaluation artifacts to `reports_dir`."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "classification_report.txt").write_text(
        result.classification_report, encoding="utf-8"
    )
    metrics_payload = asdict(result)
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def find_misclassified(
    y_true: np.ndarray, y_pred: np.ndarray, max_samples: int = 25
) -> np.ndarray:
    """Return indices of misclassified samples, capped at `max_samples`."""
    wrong = np.where(y_true != y_pred)[0]
    return wrong[:max_samples]
