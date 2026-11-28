import os

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_FILE = os.path.join(PROJECT_DIR, "data", "eventflow_train.csv")
TEST_FILE = os.path.join(PROJECT_DIR, "data", "eventflow_test.csv")
LABELS_FILE = os.path.join(PROJECT_DIR, "data", "eventflow_test_labels.csv")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "results", "preprocessing")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "preprocessed_data.joblib")

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

SEQUENCE = "sequence_id"
ORDER = "event_index"
EVENT = "event_type"
TARGET = "next_event"

NUMERIC_COLUMNS = [
    "event_index",
    "timestamp",
    "severity",
    "shift_code",
    "load_reading",
    "temperature_reading",
    "temp_probe_b",
    "vibration_reading",
    "vibration_probe_b",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "ambient_index",
    "efficiency_estimate",
    "acoustic_level",
    "telemetry_ch_1",
    "telemetry_ch_3",
    "telemetry_ch_4",
    "telemetry_ch_2",
]

CATEGORICAL_COLUMNS = [
    "event_type",
    "subsystem",
    "operator_group",
    "device_family",
    "firmware_channel",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def make_preprocessor():
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, NUMERIC_COLUMNS),
            ("categorical", categorical_steps, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def transform(preprocessor, dataframe):
    matrix = preprocessor.transform(dataframe[FEATURE_COLUMNS])
    return matrix.tocsr().astype(np.float32)


print("Loading data...")

train = pd.read_csv(TRAIN_FILE, low_memory=False)
test = pd.read_csv(TEST_FILE, low_memory=False)
label_ids = pd.read_csv(LABELS_FILE, usecols=[SEQUENCE])

train = train.sort_values([SEQUENCE, ORDER], kind="mergesort").reset_index(drop=True)
test = test.sort_values([SEQUENCE, ORDER], kind="mergesort").reset_index(drop=True)

assert not train.duplicated([SEQUENCE, ORDER]).any()
assert not test.duplicated([SEQUENCE, ORDER]).any()
assert not set(train[SEQUENCE]) & set(test[SEQUENCE])
assert set(label_ids[SEQUENCE]) == set(test[SEQUENCE])

print("Training sequences:", train[SEQUENCE].nunique())
print("Test sequences:", test[SEQUENCE].nunique())


print("\nCreating next-event targets...")

train[TARGET] = train.groupby(SEQUENCE, sort=False)[EVENT].shift(-1)
examples = train.dropna(subset=[TARGET]).copy()
examples[TARGET] = examples[TARGET].astype(str)

class_names = sorted(examples[TARGET].unique().tolist())
class_to_index = {name: index for index, name in enumerate(class_names)}
examples["target_id"] = examples[TARGET].map(class_to_index).astype(np.int32)

print("Training examples:", len(examples))
print("Number of classes:", len(class_names))


print("\nSplitting by sequence...")

last_target = examples.groupby(SEQUENCE, sort=False).tail(1).set_index(SEQUENCE)[TARGET]

train_ids, validation_ids = train_test_split(
    last_target.index.to_numpy(),
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=last_target.to_numpy(),
)

train_ids = set(train_ids)
validation_ids = set(validation_ids)
assert not train_ids & validation_ids

train_part = examples[examples[SEQUENCE].isin(train_ids)].copy()
validation_part = examples[examples[SEQUENCE].isin(validation_ids)].copy()

print("Training sequences:", len(train_ids))
print("Validation sequences:", len(validation_ids))


print("\nFitting preprocessing on the training split only...")

preprocessor = make_preprocessor()
preprocessor.fit(train_part[FEATURE_COLUMNS])

X_train = transform(preprocessor, train_part)
X_validation = transform(preprocessor, validation_part)

test_last = (
    test.groupby(SEQUENCE, sort=False)
    .tail(1)
    .sort_values(SEQUENCE, kind="mergesort")
    .reset_index(drop=True)
)
X_test = transform(preprocessor, test_last)

print("Training matrix:", X_train.shape)
print("Validation matrix:", X_validation.shape)
print("Test matrix:", X_test.shape)


os.makedirs(OUTPUT_DIR, exist_ok=True)

joblib.dump({
    "X_train": X_train,
    "X_validation": X_validation,
    "X_test": X_test,
    "y_train": train_part["target_id"].to_numpy(dtype=np.int32),
    "y_validation": validation_part["target_id"].to_numpy(dtype=np.int32),
    "class_names": class_names,
    "class_to_index": class_to_index,
    "numeric_columns": NUMERIC_COLUMNS,
    "categorical_columns": CATEGORICAL_COLUMNS,
    "feature_names": preprocessor.get_feature_names_out().tolist(),
    "train_split_sequence_ids": sorted(train_ids),
    "validation_split_sequence_ids": sorted(validation_ids),
}, OUTPUT_FILE, compress=3)

print("\nSaved:", OUTPUT_FILE)