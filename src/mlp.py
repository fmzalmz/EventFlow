
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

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

model = MLPClassifier(
    hidden_layer_sizes=(64,),
    max_iter=300,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_val)

print("MLP validation accuracy (%):", round(accuracy_score(y_val, predictions) * 100, 2))
