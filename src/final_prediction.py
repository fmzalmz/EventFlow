from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from prepare_features import (
    SEQUENCE,
    ORDER,
    EVENT,
    TARGET,
    engineer_features,
    create_preprocessor,
    transform_data,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = PROJECT_DIR / "data" / "eventflow_train.csv"
TEST_FILE = PROJECT_DIR / "data" / "eventflow_test.csv"
TEST_LABELS_FILE = PROJECT_DIR / "data" / "eventflow_test_labels.csv"

ENGINEERED_FILE = PROJECT_DIR / "results" / "feature_engineering" / "engineered_data.joblib"
MODEL_FILE = PROJECT_DIR / "results" / "mlp_engineered" / "mlp_engineered_model.joblib"

OUTPUT_DIR = PROJECT_DIR / "results" / "final_prediction"


def main():
    engineered_data = joblib.load(ENGINEERED_FILE)

    numeric_columns = engineered_data["engineered_numeric_columns"]
    categorical_columns = engineered_data["engineered_categorical_columns"]
    feature_columns = numeric_columns + categorical_columns
    class_names = engineered_data["class_names"]
    class_to_index = engineered_data["class_to_index"]

    print("Loading data...")

    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    test = pd.read_csv(TEST_FILE, low_memory=False)

    train = train.sort_values([SEQUENCE, ORDER], kind="mergesort").reset_index(drop=True)
    train[TARGET] = train.groupby(SEQUENCE, sort=False)[EVENT].shift(-1)

    print("\nCreating features...")

    full_train = engineer_features(train, "Training").dropna(subset=[TARGET])
    test_engineered = engineer_features(test, "Test")

    test_last = (
        test_engineered.groupby(SEQUENCE, sort=False)
        .tail(1)
        .sort_values(SEQUENCE, kind="mergesort")
        .reset_index(drop=True)
    )

    y_train = full_train[TARGET].astype(str).map(class_to_index).to_numpy(dtype=np.int32)

    print("\nRefitting preprocessing on all training data...")

    preprocessor = create_preprocessor(numeric_columns, categorical_columns)
    preprocessor.fit(full_train[feature_columns])

    X_train = transform_data(preprocessor, full_train[feature_columns])
    X_test = transform_data(preprocessor, test_last[feature_columns])

    print("Training examples:", X_train.shape[0])
    print("Test sequences:", X_test.shape[0])

    model = clone(joblib.load(MODEL_FILE))

    print("\nTraining final MLP with hidden layers", model.hidden_layer_sizes)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)
    assert np.allclose(probabilities.sum(axis=1), 1)

    test_labels = pd.read_csv(TEST_LABELS_FILE, dtype={SEQUENCE: str}).set_index(SEQUENCE)
    test_ids = test_last[SEQUENCE].astype(str)
    y_test = test_labels.loc[test_ids, TARGET].astype(str).map(class_to_index).to_numpy(dtype=np.int32)

    predictions = probabilities.argmax(axis=1)
    all_labels = list(range(len(class_names)))

    test_log_loss = log_loss(y_test, probabilities, labels=all_labels)
    test_accuracy = accuracy_score(y_test, predictions)
    test_macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

    print("\nFinal test Log Loss:", round(test_log_loss, 4))
    print("Final test accuracy:", round(test_accuracy, 4))
    print("Final test macro F1:", round(test_macro_f1, 4))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_table = pd.DataFrame(probabilities, columns=class_names)
    prediction_table.insert(0, SEQUENCE, test_ids.to_numpy())
    prediction_table.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    pd.DataFrame([{
        "model": f"MLP {model.hidden_layer_sizes}",
        "training_examples": X_train.shape[0],
        "test_examples": X_test.shape[0],
        "accuracy": test_accuracy,
        "macro_f1": test_macro_f1,
        "log_loss": test_log_loss,
    }]).to_csv(OUTPUT_DIR / "test_results.csv", index=False)

    report = classification_report(
        y_test,
        predictions,
        labels=all_labels,
        target_names=class_names,
        zero_division=0,
    )
    (OUTPUT_DIR / "test_classification_report.txt").write_text(report)

    matrix = confusion_matrix(y_test, predictions, labels=all_labels)
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        OUTPUT_DIR / "test_confusion_matrix.csv"
    )

    print("\n" + report)
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()