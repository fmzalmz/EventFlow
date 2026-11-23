from pathlib import Path

import pandas as pd
import json

data_dir = Path("data")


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

sensor_values: dict[str, list[float]] = {
    column: [] for column in sensor_columns
}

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
with open(data_dir / "sensor_medians.json", "w") as file:
    json.dump(sensor_medians, file, indent=4)

print("Sensor medians saved.")
for chunk in pd.read_csv(
    data_dir / "eventflow_train.csv",
    chunksize=100000
):
    chunk[sensor_columns] = chunk[sensor_columns].fillna(sensor_medians)
    chunk.to_csv(
        data_dir / "eventflow_train_clean.csv",
        mode="a" if chunk.index[0] > 0 else "w",
        header=chunk.index[0] == 0,
        index=False
    )

for chunk in pd.read_csv(
    data_dir / "eventflow_test.csv",
    chunksize=100000
):
    chunk[sensor_columns] = chunk[sensor_columns].fillna(sensor_medians)
    chunk.to_csv(
        data_dir / "eventflow_test_clean.csv",
        mode="a" if chunk.index[0] > 0 else "w",
        header=chunk.index[0] == 0,
        index=False
    )