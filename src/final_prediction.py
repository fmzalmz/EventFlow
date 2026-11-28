from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, log_loss

from prepare_features import (
    engineer_features,
    create_preprocessor,
    transform_data,
    SEQUENCE,
    ORDER,
    EVENT,
    TARGET
)

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = PROJECT_DIR / "data/eventflow_train.csv"
TEST_FILE = PROJECT_DIR / "data/eventflow_test.csv"
TEST_LABELS_FILE = PROJECT_DIR / "data/eventflow_test_labels.csv"

ENGINEERED_FILE = (
    PROJECT_DIR / "results/feature_engineering/engineered_data.joblib"
)

MODEL_FILE = (
    PROJECT_DIR / "results/mlp_engineered/mlp_engineered_model.joblib"
)

OUTPUT_DIR = PROJECT_DIR / "results/final_prediction"

def main():
    print("Loading data...")

    train_raw = pd.read_csv(TRAIN_FILE, low_memory=False)
    test_raw = pd.read_csv(TEST_FILE, low_memory=False)

    engineered_data = joblib.load(ENGINEERED_FILE)
    selected_model = joblib.load(MODEL_FILE)

    numeric_columns = engineered_data["engineered_numeric_columns"]
    categorical_columns = engineered_data["engineered_categorical_columns"]

    feature_columns = numeric_columns + categorical_columns

    class_names = engineered_data["class_names"]
    class_to_index = engineered_data["class_to_index"]

    model = clone(selected_model)

    print("Training rows:", len(train_raw))
    print("Test sequences:", test_raw[SEQUENCE].nunique())
    print("Target classes:", len(class_names))

    train_raw[ORDER] = pd.to_numeric(train_raw[ORDER], errors="raise")
    test_raw[ORDER] = pd.to_numeric(test_raw[ORDER], errors="raise")

    train_raw = train_raw.sort_values(
        [SEQUENCE, ORDER], kind="mergesort"
    ).reset_index(drop=True)

    test_raw = test_raw.sort_values(
        [SEQUENCE, ORDER], kind="mergesort"
    ).reset_index(drop=True)

    assert not train_raw.duplicated([SEQUENCE, ORDER]).any()
    assert not test_raw.duplicated([SEQUENCE, ORDER]).any()
    assert not set(train_raw[SEQUENCE]).intersection(test_raw[SEQUENCE])

    train_raw[TARGET] = (
        train_raw.groupby(SEQUENCE, sort=False)[EVENT].shift(-1)
    )

    train_engineered = engineer_features(train_raw, "Training")
    test_engineered = engineer_features(test_raw, "Test")

    full_train = train_engineered.dropna(subset=[TARGET]).copy()

    test_last = (
        test_engineered.groupby(SEQUENCE, sort=False)
        .tail(1)
        .sort_values(SEQUENCE, kind="mergesort")
        .reset_index(drop=True)
    )

    print("Final supervised training examples:", len(full_train))
    print("Final test examples:", len(test_last))

    assert len(full_train) == 1197463
    assert len(test_last) == 900

    for name, dataframe in [
        ("Training", full_train),
        ("Test", test_last)
    ]:
        missing = set(feature_columns) - set(dataframe.columns)

        if missing:
            raise ValueError(f"{name} missing features: {missing}")

    y_train = full_train[TARGET].astype(str).map(class_to_index)

    assert not y_train.isna().any()

    y_train = y_train.to_numpy(dtype=np.int32)

    assert np.array_equal(
        np.unique(y_train), np.arange(len(class_names))
    )

    print("Fitting final preprocessor...")

    preprocessor = create_preprocessor(
        numeric_columns, categorical_columns
    )

    preprocessor.fit(full_train[feature_columns])

    X_train = transform_data(
        preprocessor, full_train[feature_columns]
    )

    X_test = transform_data(
        preprocessor, test_last[feature_columns]
    )

    assert X_train.shape[1] == X_test.shape[1]

    print("Final training matrix:", X_train.shape)
    print("Final test matrix:", X_test.shape)

    print("Training final engineered MLP...")

    model.fit(X_train, y_train)

    print("Training completed.")
    print("Training iterations:", model.n_iter_)

    probabilities = model.predict_proba(X_test)

    assert np.array_equal(
        model.classes_, np.arange(len(class_names))
    )

    assert probabilities.shape == (900, 14)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
    assert np.allclose(probabilities.sum(axis=1), 1)

    print("Test probability matrix:", probabilities.shape)
    print("All probability checks passed.")

    test_labels = pd.read_csv(
        TEST_LABELS_FILE,
        dtype={SEQUENCE: str}
    )

    test_sequence_ids = test_last[SEQUENCE].astype(str).to_numpy()

    assert len(test_labels) == 900
    assert test_labels[SEQUENCE].is_unique
    assert len(set(test_sequence_ids)) == 900

    assert set(test_sequence_ids) == set(test_labels[SEQUENCE])

    aligned_labels = (
        test_labels.set_index(SEQUENCE)
        .loc[test_sequence_ids, TARGET]
    )

    y_test = aligned_labels.astype(str).map(class_to_index)

    assert not y_test.isna().any()

    y_test = y_test.to_numpy(dtype=np.int32)

    predictions = model.classes_[probabilities.argmax(axis=1)]

    test_log_loss = log_loss(
        y_test, probabilities, labels=model.classes_
    )

    test_accuracy = accuracy_score(y_test, predictions)

    test_macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    print("Final test Log Loss:", round(test_log_loss, 4))
    print("Final test accuracy:", round(test_accuracy, 4))
    print("Final test macro F1:", round(test_macro_f1, 4))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    probability_columns = [
        class_names[int(index)] for index in model.classes_
    ]

    prediction_table = pd.DataFrame(
        probabilities, columns=probability_columns
    )

    prediction_table.insert(0, SEQUENCE, test_sequence_ids)

    prediction_table.to_csv(
        OUTPUT_DIR / "test_predictions.csv", index=False
    )

    results = pd.DataFrame([{
        "model": "Engineered MLP",
        "training_examples": len(full_train),
        "test_examples": len(test_last),
        "number_of_features": X_train.shape[1],
        "training_iterations": model.n_iter_,
        "accuracy": test_accuracy,
        "macro_f1": test_macro_f1,
        "log_loss": test_log_loss
    }])

    results.to_csv(
        OUTPUT_DIR / "test_results.csv", index=False
    )

    joblib.dump({
        "model": model,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "class_names": class_names,
        "class_to_index": class_to_index
    }, OUTPUT_DIR / "final_model.joblib", compress=3)

    print("Final results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
