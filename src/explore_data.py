
from pathlib import Path

import pandas as pd

data_dir = Path(__file__).resolve().parent.parent / "data"

files = [
    "eventflow_train.csv",
    "eventflow_test.csv",
    "eventflow_test_labels.csv",
]


for filename in files:
    df = pd.read_csv(data_dir / filename, nrows=5)

    print(f"\nFile: {filename}")
    print(f"Columns: {df.columns.tolist()}")
    print(df.head())

for filename in files:
    path = data_dir / filename
    row_count = 0
    sequence_ids = set()

    for chunk in pd.read_csv(path, usecols=["sequence_id"], chunksize=100000):
        row_count += len(chunk)
        sequence_ids.update(chunk["sequence_id"].unique())

    print(f"\nFile: {filename}")
    print(f"Rows: {row_count}")
    print(f"Unique sequences: {len(sequence_ids)}")

sequence_lengths = []

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["sequence_id"],
    chunksize=100000,
):
    counts = chunk["sequence_id"].value_counts()
    sequence_lengths.append(counts)

lengths = pd.concat(sequence_lengths).groupby(level=0).sum()

print("\nTraining sequence lengths")
print(lengths.describe())

event_counts = pd.Series(dtype="int64")

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["event_type"],
    chunksize=100000,
):
    counts = chunk["event_type"].value_counts()
    event_counts = event_counts.add(counts, fill_value=0)

event_counts = event_counts.astype("int64").sort_values(ascending=False)

print("\nTraining event types")
print(event_counts)
print(f"Number of event types: {len(event_counts)}")


missing_counts = None

for chunk in pd.read_csv(data_dir / "eventflow_train.csv", chunksize=100000):
    counts = chunk.isna().sum()

    if missing_counts is None:
        missing_counts = counts
    else:
        missing_counts += counts

print("\nMissing values in training data")
print(missing_counts)


train_ids = set()
test_ids = set()

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["sequence_id"],
    chunksize=100000,
):
    train_ids.update(chunk["sequence_id"].unique())

for chunk in pd.read_csv(
    data_dir / "eventflow_test.csv",
    usecols=["sequence_id"],
    chunksize=100000,
):
    test_ids.update(chunk["sequence_id"].unique())

overlap = train_ids.intersection(test_ids)

print("\nTrain-test sequence overlap")
print(f"Overlapping sequences: {len(overlap)}")


labels = pd.read_csv(data_dir / "eventflow_test_labels.csv")

label_ids = set(labels["sequence_id"])

missing_labels = test_ids - label_ids
extra_labels = label_ids - test_ids
duplicate_labels = labels["sequence_id"].duplicated().sum()

print("\nTest label verification")
print(f"Test sequences: {len(test_ids)}")
print(f"Label rows: {len(labels)}")
print(f"Missing labels: {len(missing_labels)}")
print(f"Extra labels: {len(extra_labels)}")
print(f"Duplicate labels: {duplicate_labels}")
print(f"Missing next-event values: {labels['next_event'].isna().sum()}")


label_counts = labels["next_event"].value_counts()

print("\nTest next-event distribution")
print(label_counts)
print(f"Number of next-event types: {len(label_counts)}")


train_event_types = set(event_counts.index)
test_event_types = set(label_counts.index)

unseen_test_types = test_event_types - train_event_types

print("\nTraining and test event categories")
print(f"Training event types: {len(train_event_types)}")
print(f"Test label event types: {len(test_event_types)}")
print(f"Unseen test event types: {len(unseen_test_types)}")
print(f"Unseen categories: {sorted(unseen_test_types)}")


seen_events = set()
duplicate_events = 0

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["sequence_id", "event_index"],
    chunksize=100000,
):
    event_keys = list(zip(chunk["sequence_id"], chunk["event_index"]))
    duplicate_events += len(event_keys) - len(set(event_keys))
    duplicate_events += len(set(event_keys).intersection(seen_events))
    seen_events.update(event_keys)

print("\nTraining duplicate event positions")
print(f"Duplicate event positions: {duplicate_events}")

ordering_issues = 0
last_index = {}

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["sequence_id", "event_index"],
    chunksize=100000,
):
    for sequence_id, event_index in chunk.itertuples(index=False, name=None):
        if sequence_id in last_index and event_index <= last_index[sequence_id]:
            ordering_issues += 1

        last_index[sequence_id] = event_index

print("\nTraining event ordering")
print(f"Out-of-order event positions: {ordering_issues}")

timestamp_issues = 0
last_timestamp = {}

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["sequence_id", "timestamp"],
    chunksize=100000,
):
    for sequence_id, timestamp in chunk.itertuples(index=False, name=None):
        if sequence_id in last_timestamp and timestamp < last_timestamp[sequence_id]:
            timestamp_issues += 1

        last_timestamp[sequence_id] = timestamp

print("\nTraining timestamp ordering")
print(f"Decreasing timestamps: {timestamp_issues}")

index_gaps = 0
previous_index = {}

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["sequence_id", "event_index"],
    chunksize=100000,
):
    for sequence_id, event_index in chunk.itertuples(index=False, name=None):
        if sequence_id in previous_index:
            if event_index != previous_index[sequence_id] + 1:
                index_gaps += 1

        previous_index[sequence_id] = event_index

print("\nTraining event-index continuity")
print(f"Event-index gaps: {index_gaps}")





