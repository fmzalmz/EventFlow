import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

data_dir = Path("data")

features = pd.read_csv(data_dir / "train_features.csv", index_col="sequence_id")
labels = pd.read_csv(data_dir / "train_labels.csv", index_col="sequence_id")

X = features
y = labels.loc[features.index, "next_event"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training sequences:", len(X_train))
print("Validation sequences:", len(X_val))

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print("Feature scaling complete.")

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

lr_predictions = lr_model.predict(X_val_scaled)

lr_accuracy = accuracy_score(y_val, lr_predictions)
lr_f1 = f1_score(y_val, lr_predictions, average="macro", zero_division=0)

print("Logistic Regression accuracy:", round(lr_accuracy * 100, 2), "%")
print("Logistic Regression Macro F1:", round(lr_f1, 4))

mlp_model = MLPClassifier(
    hidden_layer_sizes=(64,),
    max_iter=300,
    random_state=42
)

mlp_model.fit(X_train_scaled, y_train)

mlp_predictions = mlp_model.predict(X_val_scaled)

mlp_accuracy = accuracy_score(y_val, mlp_predictions)
mlp_f1 = f1_score(y_val, mlp_predictions, average="macro", zero_division=0)

print("MLP accuracy:", round(mlp_accuracy * 100, 2), "%")
print("MLP Macro F1:", round(mlp_f1, 4))

print("\nLogistic Regression classification report:")
print(classification_report(y_val, lr_predictions, zero_division=0))

print("\nMLP classification report:")
print(classification_report(y_val, mlp_predictions, zero_division=0))

lr_matrix = confusion_matrix(y_val, lr_predictions)
mlp_matrix = confusion_matrix(y_val, mlp_predictions)

print("\nLogistic Regression confusion matrix:")
print(lr_matrix)

print("\nMLP confusion matrix:")
print(mlp_matrix)

results = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "accuracy": lr_accuracy,
        "macro_f1": lr_f1
    },
    {
        "model": "MLP",
        "accuracy": mlp_accuracy,
        "macro_f1": mlp_f1
    }
])

results.to_csv(data_dir / "model_evaluation_results.csv", index=False)

print("\nModel evaluation results saved.")

lr_report = classification_report(
    y_val, lr_predictions, zero_division=0
)

mlp_report = classification_report(
    y_val, mlp_predictions, zero_division=0
)

(data_dir / "logistic_regression_report.txt").write_text(lr_report)
(data_dir / "mlp_report.txt").write_text(mlp_report)

print("Classification reports saved.")

class_names = sorted(y.unique())

lr_matrix_df = pd.DataFrame(
    lr_matrix, index=class_names, columns=class_names
)

mlp_matrix_df = pd.DataFrame(
    mlp_matrix, index=class_names, columns=class_names
)

lr_matrix_df.to_csv(data_dir / "logistic_regression_confusion_matrix.csv")
mlp_matrix_df.to_csv(data_dir / "mlp_confusion_matrix.csv")

print("Confusion matrices saved.")