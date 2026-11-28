from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

root = Path(__file__).resolve().parents[1]
output_dir = root / "results/final_prediction"

predictions = pd.read_csv(
    output_dir / "test_predictions.csv",
    dtype={"sequence_id": str}
)

labels = pd.read_csv(
    root / "data/eventflow_test_labels.csv",
    dtype={"sequence_id": str}
)

assert predictions["sequence_id"].is_unique
assert labels["sequence_id"].is_unique
assert set(predictions["sequence_id"]) == set(labels["sequence_id"])

labels = labels.set_index("sequence_id").loc[
    predictions["sequence_id"]
]

probabilities = predictions.drop(columns="sequence_id")
class_names = list(probabilities.columns)

actual = labels["next_event"]
predicted = probabilities.idxmax(axis=1)

report = classification_report(
    actual,
    predicted,
    labels=class_names,
    zero_division=0
)

matrix = confusion_matrix(
    actual,
    predicted,
    labels=class_names
)

(output_dir / "test_classification_report.txt").write_text(report)

pd.DataFrame(
    matrix,
    index=class_names,
    columns=class_names
).to_csv(output_dir / "test_confusion_matrix.csv")

print(report)
print("Final error analysis saved successfully.")
