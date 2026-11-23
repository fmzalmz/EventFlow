import pandas as pd
from pathlib import Path

data_dir = Path("data")


train = pd.read_csv(data_dir / "eventflow_train_clean.csv")
train = train.sort_values(["sequence_id", "event_index"])

train_labels = train.groupby("sequence_id")["event_type"].last()

train = train.groupby("sequence_id", group_keys=False).head(-1)

sensor_columns = [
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
    "telemetry_ch_2"
]

features = train.groupby("sequence_id")[sensor_columns].mean()
features["event_count"] = train.groupby("sequence_id").size()
last_events = train.groupby("sequence_id")["event_type"].last()

event_features = pd.get_dummies(last_events, prefix="last_event", dtype=int)

features = features.join(event_features)
event_counts = pd.crosstab(train["sequence_id"], train["event_type"])

event_counts = event_counts.add_prefix("count_")

features = features.join(event_counts)
test = pd.read_csv(data_dir / "eventflow_test_clean.csv")

test_features = test.groupby("sequence_id")[sensor_columns].mean()
test_features["event_count"] = test.groupby("sequence_id").size()

test_last_events = test.groupby("sequence_id")["event_type"].last()

test_event_features = pd.get_dummies(
    test_last_events, prefix="last_event", dtype=int
)

test_features = test_features.join(test_event_features)

test_event_counts = pd.crosstab(
    test["sequence_id"], test["event_type"]
)

test_event_counts = test_event_counts.add_prefix("count_")

test_features = test_features.join(test_event_counts)

test_features = test_features.reindex(
    columns=features.columns, fill_value=0
)
print("Number of sequences:", len(features))
print("Number of features:", len(features.columns))
print(features.head())
print("Test sequences:", len(test_features))
print("Test features:", len(test_features.columns))
features.to_csv(data_dir / "train_features.csv")
test_features.to_csv(data_dir / "test_features.csv")

print("Feature files saved.")

print("Training labels:", len(train_labels))
print(train_labels.head())
print("\nLast training events:")
print(train.groupby("sequence_id")[["event_index", "event_type"]].last().head())

print("\nTest label columns:")
test_labels = pd.read_csv(data_dir / "eventflow_test_labels.csv")
print(test_labels.columns.tolist())
print(test_labels.head())
train_labels.name = "next_event"
train_labels.to_csv(data_dir / "train_labels.csv")