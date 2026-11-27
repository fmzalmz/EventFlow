
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier


data = joblib.load("results/feature_engineering/engineered_data.joblib")

X_train = data["X_train_engineered"]
X_val = data["X_validation_engineered"]
y_train = data["y_train"]
y_val = data["y_validation"]

print("Training examples:", X_train.shape[0])
print("Validation examples:", X_val.shape[0])
print("Number of features:", X_train.shape[1])

model = MLPClassifier(
    hidden_layer_sizes=(64, 64),
    max_iter=100,
    early_stopping=False,
    random_state=42
)

print("Training tuned deep MLP...")
model.fit(X_train, y_train)

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)

accuracy = accuracy_score(y_val, predictions)
macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
validation_log_loss = log_loss(y_val, probabilities, labels=model.classes_)

print("Validation accuracy:", round(accuracy, 4))
print("Validation macro F1:", round(macro_f1, 4))
print("Validation log loss:", round(validation_log_loss, 4))

output_dir = Path("results/mlp_deep_tuned")
output_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(model, output_dir / "mlp_deep_tuned_model.joblib")

results = pd.DataFrame([{
    "model": "Deep MLP Tuned",
    "features": "engineered",
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "log_loss": validation_log_loss
}])

results.to_csv(output_dir / "mlp_deep_tuned_results.csv", index=False)

print("Results saved to:", output_dir)
