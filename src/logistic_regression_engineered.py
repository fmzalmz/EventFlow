from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss


data = joblib.load("results/feature_engineering/engineered_data.joblib")

X_train = data["X_train_engineered"]
X_val = data["X_validation_engineered"]
y_train = data["y_train"]
y_val = data["y_validation"]

print("Training examples:", X_train.shape[0])
print("Validation examples:", X_val.shape[0])
print("Number of features:", X_train.shape[1])

output_dir = Path("results/logistic_regression_engineered")
output_dir.mkdir(parents=True, exist_ok=True)

results = []
best_loss = None

for c_value in [0.1, 1.0, 10.0]:
    print("\nTraining Logistic Regression with C =", c_value)

    model = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=300,
        random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
    validation_log_loss = log_loss(y_val, probabilities, labels=model.classes_)

    print("Validation log loss:", round(validation_log_loss, 4))

    results.append({
        "model": "Logistic Regression",
        "features": "engineered",
        "C": c_value,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "log_loss": validation_log_loss
    })

    if best_loss is None or validation_log_loss < best_loss:
        best_loss = validation_log_loss
        joblib.dump(model, output_dir / "logistic_regression_engineered_model.joblib")

results = pd.DataFrame(results).sort_values("log_loss")
results.to_csv(output_dir / "logistic_regression_engineered_results.csv", index=False)

print("\nTuning results (best first):")
print(results.to_string(index=False))
print("\nResults saved to:", output_dir)