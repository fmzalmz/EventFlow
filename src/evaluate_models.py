
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss
)


data = joblib.load("results/feature_engineering/engineered_data.joblib")

y_val = data["y_validation"]
class_names = list(data["class_names"])
class_labels = list(range(len(class_names)))

models = {
    "Logistic Regression Baseline": {
        "path": "results/logistic_regression/logistic_regression_model.joblib",
        "features": "X_validation_baseline",
        "filename": "logistic_regression_baseline"
    },
    "MLP Baseline": {
        "path": "results/mlp/mlp_model.joblib",
        "features": "X_validation_baseline",
        "filename": "mlp_baseline"
    },
    "Logistic Regression Engineered": {
        "path": "results/logistic_regression_engineered/logistic_regression_engineered_model.joblib",
        "features": "X_validation_engineered",
        "filename": "logistic_regression_engineered"
    },
    "MLP Engineered": {
        "path": "results/mlp_engineered/mlp_engineered_model.joblib",
        "features": "X_validation_engineered",
        "filename": "mlp_engineered"
    }
}

output_dir = Path("results/evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

results = []

print("Validation examples:", len(y_val))
print("Number of event types:", len(class_names))

for model_name, settings in models.items():
    print("\nEvaluating:", model_name)

    model = joblib.load(settings["path"])
    X_val = data[settings["features"]]

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )
    validation_log_loss = log_loss(
        y_val,
        probabilities,
        labels=model.classes_
    )

    print("Validation accuracy:", round(accuracy, 4))
    print("Validation macro F1:", round(macro_f1, 4))
    print("Validation log loss:", round(validation_log_loss, 4))

    report = classification_report(
        y_val,
        predictions,
        labels=class_labels,
        target_names=class_names,
        zero_division=0
    )

    report_path = output_dir / f"{settings['filename']}_report.txt"
    report_path.write_text(report)

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=class_labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    )

    matrix_path = output_dir / f"{settings['filename']}_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "log_loss": validation_log_loss
    })

results_df = pd.DataFrame(results)
results_df.to_csv(
    output_dir / "model_evaluation_results.csv",
    index=False
)

print("\nAll model evaluation results saved to:", output_dir)
