"""Classical ML baselines from Chapter 2: KNN (k=3) and SVM (RBF).

Run as a script:
    python -m src.baselines [--subset SIZE]

Args:
    --subset: Optional integer to subsample the training set (default: full 60000).
              SVM with full MNIST is slow; subsetting to 10000 is recommended for demos.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.data_loader import (
    NUM_CLASSES,
    flatten_for_classical_ml,
    load_mnist,
    set_global_seed,
)


DEFAULT_KNN_K = 3
DEFAULT_SVM_C = 1.0
DEFAULT_SVM_GAMMA = "scale"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class BaselineResult:
    """Metrics produced by evaluating a single baseline classifier."""

    name: str
    accuracy: float
    train_seconds: float
    predict_seconds: float
    classification_report: str
    train_size: int
    test_size: int


def train_knn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    k: int = DEFAULT_KNN_K,
) -> tuple[KNeighborsClassifier, float]:
    """Train a KNN classifier and return the model + train time."""
    model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    start = time.perf_counter()
    model.fit(x_train, y_train)
    elapsed = time.perf_counter() - start
    return model, elapsed


def train_svm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    c: float = DEFAULT_SVM_C,
    gamma: str | float = DEFAULT_SVM_GAMMA,
) -> tuple[SVC, float]:
    """Train an SVM with RBF kernel and return the model + train time."""
    model = SVC(C=c, kernel="rbf", gamma=gamma, cache_size=1000)
    start = time.perf_counter()
    model.fit(x_train, y_train)
    elapsed = time.perf_counter() - start
    return model, elapsed


def evaluate_classifier(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    name: str,
    train_seconds: float,
    train_size: int,
) -> BaselineResult:
    """Evaluate a fitted classifier and return a `BaselineResult`."""
    start = time.perf_counter()
    y_pred = model.predict(x_test)
    predict_seconds = time.perf_counter() - start
    accuracy = float(accuracy_score(y_test, y_pred))
    target_names = [str(i) for i in range(NUM_CLASSES)]
    report = classification_report(y_test, y_pred, target_names=target_names, digits=4)
    return BaselineResult(
        name=name,
        accuracy=accuracy,
        train_seconds=train_seconds,
        predict_seconds=predict_seconds,
        classification_report=report,
        train_size=train_size,
        test_size=int(len(y_test)),
    )


def run_baselines(
    subset_size: int | None = None,
    seed: int = 42,
) -> list[BaselineResult]:
    """Train and evaluate KNN + SVM baselines on (a subset of) MNIST."""
    set_global_seed(seed)
    data = load_mnist(seed=seed)
    x_train_flat = flatten_for_classical_ml(data.x_train)
    x_test_flat = flatten_for_classical_ml(data.x_test)

    if subset_size is not None and subset_size < len(x_train_flat):
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(x_train_flat), size=subset_size, replace=False)
        x_train_flat = x_train_flat[indices]
        y_train = data.y_train[indices]
    else:
        y_train = data.y_train

    train_size = int(len(x_train_flat))
    results: list[BaselineResult] = []

    print(f"[Baselines] Training KNN (k={DEFAULT_KNN_K}) on {train_size} samples...")
    knn, knn_train_time = train_knn(x_train_flat, y_train)
    results.append(
        evaluate_classifier(
            knn, x_test_flat, data.y_test, "KNN_k3", knn_train_time, train_size
        )
    )
    print(
        f"[Baselines] KNN done: accuracy={results[-1].accuracy:.4f} "
        f"(train {results[-1].train_seconds:.1f}s, "
        f"predict {results[-1].predict_seconds:.1f}s)"
    )

    print(f"[Baselines] Training SVM (RBF, C=1.0) on {train_size} samples...")
    svm, svm_train_time = train_svm(x_train_flat, y_train)
    results.append(
        evaluate_classifier(
            svm, x_test_flat, data.y_test, "SVM_RBF", svm_train_time, train_size
        )
    )
    print(
        f"[Baselines] SVM done: accuracy={results[-1].accuracy:.4f} "
        f"(train {results[-1].train_seconds:.1f}s, "
        f"predict {results[-1].predict_seconds:.1f}s)"
    )

    return results


def save_baseline_results(results: list[BaselineResult], reports_dir: Path) -> None:
    """Persist baseline metrics as JSON and per-classifier text reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "name": r.name,
            "accuracy": r.accuracy,
            "train_seconds": r.train_seconds,
            "predict_seconds": r.predict_seconds,
            "train_size": r.train_size,
            "test_size": r.test_size,
        }
        for r in results
    ]
    (reports_dir / "baselines.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    for r in results:
        (reports_dir / f"baseline_{r.name}_report.txt").write_text(
            r.classification_report, encoding="utf-8"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KNN + SVM baselines on MNIST.")
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Subsample training set to this size (default: full 60000).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_baselines(subset_size=args.subset, seed=args.seed)
    save_baseline_results(results, REPORTS_DIR)
    print(f"\n[Baselines] Saved to {REPORTS_DIR}")
    for r in results:
        print(f"  {r.name}: accuracy={r.accuracy:.4f}")


if __name__ == "__main__":
    main()
