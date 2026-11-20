from pathlib import Path

import pandas as pd

data_dir = Path("data")

train = pd.read_csv(data_dir / "eventflow_train.csv", nrows=5)

print(train.head())

print(train.isna().sum())

numeric_columns = train.select_dtypes(include="number").columns

print("\nNumerical columns:")
print(numeric_columns.tolist())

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
    "telemetry_ch_2",
]

print("\nSensor columns:")
print(sensor_columns)

missing_counts = {column: 0 for column in sensor_columns}

for chunk in pd.read_csv(data_dir / "eventflow_train.csv", chunksize=100000):
    counts = chunk[sensor_columns].isna().sum()

    for column in sensor_columns:
        missing_counts[column] += counts[column]

print("\nMissing sensor values in training data:")
for column, count in missing_counts.items():
    print(f"{column}: {count}")

    power_draw_values = []

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["power_draw"],
    chunksize=100000
):
    power_draw_values.extend(chunk["power_draw"].dropna().tolist())

power_draw_median = pd.Series(power_draw_values).median()

print("\nPower draw median:")
print(power_draw_median)

sample = pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=["power_draw"],
    nrows=1000
)

print("\nMissing power_draw values before filling:")
print(sample["power_draw"].isna().sum())

sample["power_draw"] = sample["power_draw"].fillna(power_draw_median)

print("\nMissing power_draw values after filling:")
print(sample["power_draw"].isna().sum())

sensor_values = {column: [] for column in sensor_columns}

for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=sensor_columns,
    chunksize=100000
):
    for column in sensor_columns:
        sensor_values[column].extend(chunk[column].dropna().tolist())

        sensor_medians = {}

for column in sensor_columns:
    sensor_medians[column] = pd.Series(sensor_values[column]).median()

print("\nSensor medians:")
for column, median in sensor_medians.items():
    print(f"{column}: {median}")

    sample = pd.read_csv(
    data_dir / "eventflow_train.csv",
    usecols=sensor_columns,
    nrows=1000
)

print("\nMissing sensor values before filling:")
print(sample.isna().sum())

sample = sample.fillna(sensor_medians)

print("\nMissing sensor values after filling:")
print(sample.isna().sum())