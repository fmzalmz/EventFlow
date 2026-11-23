import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data_dir = Path("data")

features = pd.read_csv(data_dir / "train_features.csv", index_col="sequence_id")
labels = pd.read_csv(data_dir / "train_labels.csv", index_col="sequence_id")

X = features
y = labels["next_event"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_val)

print("Validation accuracy:", accuracy_score(y_val, predictions))
print("Validation accuracy (%):", round(accuracy_score(y_val, predictions) * 100, 2))