import os

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_FILE = os.path.join(PROJECT_DIR, "data", "eventflow_train.csv")
PREPROCESSING_FILE = os.path.join(PROJECT_DIR, "results", "preprocessing", "preprocessed_data.joblib")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "results", "feature_engineering")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "engineered_data.joblib")

SEQUENCE = "sequence_id"
ORDER = "event_index"
EVENT = "event_type"
TARGET = "next_event"

ROLLING_SENSORS = [
    "load_reading",
    "temperature_reading",
    "vibration_reading",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "efficiency_estimate",
    "acoustic_level",
]

ROLLING_WINDOWS = [5, 10]


def create_preprocessor(numeric_columns, categorical_columns):
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, numeric_columns),
            ("categorical", categorical_steps, categorical_columns),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def transform_data(preprocessor, dataframe):
    return preprocessor.transform(dataframe).tocsr().astype(np.float32)


def engineer_features(dataframe, dataset_name):
    result = dataframe.sort_values([SEQUENCE, ORDER], kind="mergesort").reset_index(drop=True)
    grouped = result.groupby(SEQUENCE, sort=False)

    result["time_since_previous"] = grouped["timestamp"].diff().clip(lower=0)
    result["log_time_since_previous"] = np.log1p(result["time_since_previous"])
    result["log_event_index"] = np.log1p(result[ORDER].clip(lower=0))
    result["log_elapsed_time"] = np.log1p(pd.to_numeric(result["timestamp"], errors="coerce").clip(lower=0))

    for lag in [1, 2, 3]:
        result[f"previous_event_{lag}"] = grouped[EVENT].shift(lag)

    result["temperature_probe_difference"] = result["temperature_reading"] - result["temp_probe_b"]
    result["vibration_probe_difference"] = result["vibration_reading"] - result["vibration_probe_b"]

    for sensor in ROLLING_SENSORS:
        sensor_group = result.groupby(SEQUENCE, sort=False)[sensor]
        for window in ROLLING_WINDOWS:
            result[f"{sensor}_rolling_mean_{window}"] = sensor_group.transform(
                lambda series, w=window: series.rolling(window=w, min_periods=1).mean()
            )
            result[f"{sensor}_rolling_std_{window}"] = sensor_group.transform(
                lambda series, w=window: series.rolling(window=w, min_periods=2).std()
            )

    event_values = result[EVENT].astype(str)
    for event_name in sorted(event_values.unique()):
        is_event = (event_values == event_name).astype(np.int8)
        result[f"recent_count_{event_name.lower()}_5"] = is_event.groupby(result[SEQUENCE], sort=False).transform(
            lambda series: series.rolling(window=5, min_periods=1).sum()
        )

    result = result.replace([np.inf, -np.inf], np.nan)

    print(f"{dataset_name}: {result[SEQUENCE].nunique():,} sequences processed.")
    return result


def main():
    print("Loading data...")

    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    preprocessing = joblib.load(PREPROCESSING_FILE)

    train = train.sort_values([SEQUENCE, ORDER], kind="mergesort").reset_index(drop=True)
    train[TARGET] = train.groupby(SEQUENCE, sort=False)[EVENT].shift(-1)

    print("\nCreating features...")

    engineered = engineer_features(train, "Training")
    engineered = engineered.dropna(subset=[TARGET])

    train_part = engineered[engineered[SEQUENCE].isin(preprocessing["train_split_sequence_ids"])].copy()
    validation_part = engineered[engineered[SEQUENCE].isin(preprocessing["validation_split_sequence_ids"])].copy()

    class_to_index = preprocessing["class_to_index"]
    y_train = train_part[TARGET].astype(str).map(class_to_index).to_numpy(dtype=np.int32)
    y_validation = validation_part[TARGET].astype(str).map(class_to_index).to_numpy(dtype=np.int32)

    assert np.array_equal(y_train, preprocessing["y_train"])
    assert np.array_equal(y_validation, preprocessing["y_validation"])

    base_numeric = list(preprocessing["numeric_columns"])
    base_categorical = list(preprocessing["categorical_columns"])

    new_numeric = [
        column for column in train_part.columns
        if column not in base_numeric + base_categorical + [SEQUENCE, TARGET]
        and pd.api.types.is_numeric_dtype(train_part[column])
    ]
    new_categorical = ["previous_event_1", "previous_event_2", "previous_event_3"]

    numeric_columns = base_numeric + new_numeric
    categorical_columns = base_categorical + new_categorical
    feature_columns = numeric_columns + categorical_columns

    print("New numeric features:", len(new_numeric))
    print("New categorical features:", len(new_categorical))

    print("\nFitting preprocessing on the training split only...")

    preprocessor = create_preprocessor(numeric_columns, categorical_columns)
    preprocessor.fit(train_part[feature_columns])

    X_train_engineered = transform_data(preprocessor, train_part[feature_columns])
    X_validation_engineered = transform_data(preprocessor, validation_part[feature_columns])

    print("Baseline training matrix:", preprocessing["X_train"].shape)
    print("Engineered training matrix:", X_train_engineered.shape)
    print("Engineered validation matrix:", X_validation_engineered.shape)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    joblib.dump({
        "X_train_baseline": preprocessing["X_train"],
        "X_validation_baseline": preprocessing["X_validation"],
        "X_train_engineered": X_train_engineered,
        "X_validation_engineered": X_validation_engineered,
        "y_train": y_train,
        "y_validation": y_validation,
        "class_names": preprocessing["class_names"],
        "class_to_index": class_to_index,
        "engineered_numeric_columns": numeric_columns,
        "engineered_categorical_columns": categorical_columns,
        "engineered_feature_names": preprocessor.get_feature_names_out().tolist(),
        "train_sequence_ids": train_part[SEQUENCE].astype(str).to_numpy(),
        "validation_sequence_ids": validation_part[SEQUENCE].astype(str).to_numpy(),
    }, OUTPUT_FILE, compress=3)

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()