
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from gru_model import run_gru_experiments


# 1. File Paths

PROJECT_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    PROJECT_DIR
    / "results"
    / "feature_engineering"
    / "engineered_data.joblib"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "gru_prediction"
)

NUMBER_OF_CLASSES = 14


# 2. Run GRU Prediction Experiments


def to_dense_array(matrix):
    if hasattr(matrix, "toarray"):
        return matrix.toarray().astype(np.float32)
    return np.asarray(matrix, dtype=np.float32)

def run_gru_pipeline(
    feature_file=FEATURE_FILE,
    output_dir=OUTPUT_DIR
):

    feature_file = Path(feature_file)
    output_dir = Path(output_dir)

    print("=" * 60)
    print("EVENTFLOW - GRU PREDICTION")
    print("=" * 60)

    if not feature_file.is_file():
        raise FileNotFoundError(
            f"Feature engineering file not found: {feature_file}"
        )

    print("Loading feature engineering data...")

    data = joblib.load(feature_file)

    required_keys = [
        "X_train_baseline",
        "X_validation_baseline",
        "y_train",
        "y_validation",
        "train_sequence_ids",
        "validation_sequence_ids"
    ]

    for key in required_keys:
        if key not in data:
            raise KeyError(f"Missing feature data: {key}")

    X_train = to_dense_array(data["X_train_baseline"])
    X_valid = to_dense_array(data["X_validation_baseline"])

    y_train = np.asarray(
        data["y_train"]
    ).reshape(-1).astype(int)

    y_valid = np.asarray(
        data["y_validation"]
    ).reshape(-1).astype(int)

    train_ids = np.asarray(
        data["train_sequence_ids"]
    ).reshape(-1)

    valid_ids = np.asarray(
        data["validation_sequence_ids"]
    ).reshape(-1)

    if X_train.ndim != 2 or X_valid.ndim != 2:
        raise ValueError("Feature matrices must be 2D.")

    if X_train.shape[1] != X_valid.shape[1]:
        raise ValueError(
            "Training and validation feature counts differ."
        )

    if not (
        len(X_train) == len(y_train) == len(train_ids)
    ):
        raise ValueError("Training data lengths do not match.")

    if not (
        len(X_valid) == len(y_valid) == len(valid_ids)
    ):
        raise ValueError("Validation data lengths do not match.")

    if (
        np.any(y_train < 0)
        or np.any(y_train >= NUMBER_OF_CLASSES)
        or np.any(y_valid < 0)
        or np.any(y_valid >= NUMBER_OF_CLASSES)
    ):
        raise ValueError("Labels must be integers from 0 to 13.")

    if not (
        np.isfinite(X_train).all()
        and np.isfinite(X_valid).all()
    ):
        raise ValueError("Features contain NaN or infinity.")

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_valid))
    print("Feature count:", X_train.shape[1])

    print("\nTraining GRU configurations...")

    best_model, best_result, results = run_gru_experiments(
        X_train,
        X_valid,
        y_train,
        y_valid,
        train_ids,
        valid_ids,
        NUMBER_OF_CLASSES
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save comparison results
    comparison_rows = [
        {key: value for key, value in result.items()
         if key != "history"}
        for result in results
    ]

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_file = output_dir / "gru_comparison.csv"
    comparison_df.to_csv(comparison_file, index=False)

    # Save epoch-by-epoch training history
    history_rows = []

    for result in results:
        for epoch_record in result["history"]:
            history_rows.append({
                "experiment": result["experiment"],
                **epoch_record
            })

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(
        output_dir / "gru_training_history.csv",
        index=False
    )

    # Save the best model weights
    torch.save(
        best_model.state_dict(),
        output_dir / "best_gru_weights.pt"
    )

    # Save the best model's configuration and metrics
    joblib.dump(
        {
            "best_result": {
                key: value
                for key, value in best_result.items()
                if key != "history"
            },
            "input_size": X_train.shape[1],
            "number_of_classes": NUMBER_OF_CLASSES
        },
        output_dir / "best_gru_info.joblib"
    )

    print("\n" + "=" * 60)
    print("GRU PREDICTION COMPLETED")
    print("=" * 60)

    print("Best experiment:", best_result["experiment"])
    print("Validation log loss:", best_result["log_loss"])
    print("Validation accuracy:", best_result["accuracy"])
    print("Validation macro F1:", best_result["macro_f1"])
    print("Results saved to:", output_dir)

    return best_model, best_result, results


# 3. Execute Pipeline

if __name__ == "__main__":
    run_gru_pipeline()
