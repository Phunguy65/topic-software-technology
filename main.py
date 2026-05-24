"""Entry point: train, evaluate, and visualize the MNIST CNN."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data_loader import load_mnist, set_global_seed
from src.evaluate import (
    evaluate_model,
    find_misclassified,
    predict_labels,
    save_evaluation,
)
from src.model import EXPECTED_PARAMS, build_and_compile_cnn
from src.train import TrainingConfig, train_model
from src.visualize import (
    plot_confusion_matrix,
    plot_dataset_distribution,
    plot_sample_predictions,
    plot_training_history,
)


PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "cnn_mnist.keras"
TARGET_ACCURACY = 0.98


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the MNIST CNN.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience (epochs).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick run: 1 epoch on 5000 samples (smoke check).",
    )
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> dict:
    set_global_seed(args.seed)
    print("[Pipeline] Loading MNIST...")
    data = load_mnist(seed=args.seed)
    print(
        f"[Pipeline] Train: {data.x_train.shape}, "
        f"Test: {data.x_test.shape}"
    )

    plot_dataset_distribution(
        data.y_train,
        FIGURES_DIR / "class_distribution.png",
        title="Phân phối lớp - Training set (60.000 mẫu)",
    )

    if args.quick:
        x_train = data.x_train[:5000]
        y_train_oh = data.y_train_oh[:5000]
        epochs = 1
    else:
        x_train = data.x_train
        y_train_oh = data.y_train_oh
        epochs = args.epochs

    print("[Pipeline] Building CNN...")
    model = build_and_compile_cnn()
    model.summary()
    actual_params = model.count_params()
    if not args.quick and actual_params != EXPECTED_PARAMS:
        print(
            f"[Pipeline] WARNING: parameter count {actual_params} "
            f"!= expected {EXPECTED_PARAMS}"
        )

    config = TrainingConfig(
        epochs=epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        early_stopping_patience=args.patience,
        verbose=1,
        model_save_path=MODEL_PATH,
    )

    print(f"[Pipeline] Training for up to {epochs} epochs...")
    history = train_model(model, x_train, y_train_oh, config)
    plot_training_history(history, FIGURES_DIR / "training_history.png")

    print("[Pipeline] Saving final model...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    print("[Pipeline] Evaluating on test set...")
    result = evaluate_model(model, data.x_test, data.y_test, data.y_test_oh)
    save_evaluation(result, REPORTS_DIR)
    plot_confusion_matrix(
        np.array(result.confusion_matrix),
        FIGURES_DIR / "confusion_matrix.png",
    )

    y_pred = predict_labels(model, data.x_test)
    plot_sample_predictions(
        data.x_test,
        data.y_test,
        y_pred,
        FIGURES_DIR / "sample_predictions.png",
        indices=np.arange(16),
    )
    misclassified_idx = find_misclassified(data.y_test, y_pred, max_samples=16)
    if len(misclassified_idx) > 0:
        plot_sample_predictions(
            data.x_test,
            data.y_test,
            y_pred,
            FIGURES_DIR / "misclassified_samples.png",
            indices=misclassified_idx,
        )

    summary = {
        "test_accuracy": result.test_accuracy,
        "test_loss": result.test_loss,
        "num_correct": result.num_correct,
        "num_total": result.num_total,
        "epochs_run": len(history.history["loss"]),
        "model_params": int(actual_params),
        "model_path": str(MODEL_PATH),
        "target_accuracy": TARGET_ACCURACY,
        "target_met": result.test_accuracy >= TARGET_ACCURACY,
    }
    (REPORTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print(f"  Test Accuracy : {result.test_accuracy:.4f}")
    print(f"  Test Loss     : {result.test_loss:.4f}")
    print(f"  Correct       : {result.num_correct}/{result.num_total}")
    print(f"  Target >= {TARGET_ACCURACY:.0%}  : {'YES' if summary['target_met'] else 'NO'}")
    print("=" * 60)
    print("\nClassification Report:")
    print(result.classification_report)

    return summary


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
