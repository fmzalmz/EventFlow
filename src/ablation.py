
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data_dir = Path("data")

features = pd.read_csv(data_dir / "train_features.csv", index_col="sequence_id")
labels = pd.read_csv(data_dir / "train_labels.csv", index_col="sequence_id")

print("Number of sequences:", len(features))
print("Number of features:", len(features.columns))


sensor_features = [
    col for col in features.columns
    if not col.startswith(("last_event_", "count_"))
    and col != "event_count"
]

last_event_features = [
    col for col in features.columns
    if col.startswith("last_event_")
]

count_features = [
    col for col in features.columns
    if col.startswith("count_") or col == "event_count"
]

print("Sensor features:", len(sensor_features))
print("Last-event features:", len(last_event_features))
print("Count features:", len(count_features))


X = features
y = labels.loc[features.index, "next_event"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training sequences:", len(X_train))
print("Validation sequences:", len(X_val))


experiments = {
    "All features": list(features.columns),
    "No sensors": last_event_features + count_features,
    "No last event": sensor_features + count_features,
    "No counts": sensor_features + last_event_features
}

results = []

for name, columns in experiments.items():
    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(X_train[columns])
    val_scaled = scaler.transform(X_val[columns])

    model = LogisticRegression(max_iter=1000)
    model.fit(train_scaled, y_train)

    predictions = model.predict(val_scaled)
    accuracy = accuracy_score(y_val, predictions)

    print(name, ":", round(accuracy * 100, 2), "%")

    results.append({
        "experiment": name,
        "features": len(columns),
        "accuracy": round(accuracy * 100, 2)
    })


results_df = pd.DataFrame(results)
results_df.to_csv(data_dir / "ablation_results.csv", index=False)

print("Ablation results saved.")

