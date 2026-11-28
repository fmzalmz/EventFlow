
from pathlib import Path

import joblib
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss


data = joblib.load("results/feature_engineering/engineered_data.joblib")

X_train = data["X_train_engineered"]
X_val = data["X_validation_engineered"]
y_train = data["y_train"]
y_val = data["y_validation"]

feature_names = list(data["engineered_feature_names"])

rolling_features = [
    name for name in feature_names
    if "_rolling_mean_" in name or "_rolling_std_" in name
]

count_features = [
    name for name in feature_names
    if name.startswith("numeric__recent_count_")
]

history_features = [
    name for name in feature_names
    if name.startswith("categorical__previous_event_")
]

time_features = [
    "numeric__time_since_previous",
    "numeric__log_time_since_previous",
    "numeric__log_event_index",
    "numeric__log_elapsed_time"
]

experiments = {
    "All features": [],
    "No rolling statistics": rolling_features,
    "No recent event counts": count_features,
    "No previous-event history": history_features,
    "No additional time features": time_features
}

print("Training examples:", X_train.shape[0])
print("Validation examples:", X_val.shape[0])
print("Total engineered features:", len(feature_names))

results = []

for experiment_name, removed_features in experiments.items():
    selected_columns = [
        index for index, name in enumerate(feature_names)
        if name not in removed_features
    ]

    train_subset = X_train[:, selected_columns]
    val_subset = X_val[:, selected_columns]

    print("\nExperiment:", experiment_name)
    print("Features used:", len(selected_columns))

    model = MLPClassifier(
        hidden_layer_sizes=(64,),
        max_iter=100,
        early_stopping=False,
        random_state=42
    )

    model.fit(train_subset, y_train)

    predictions = model.predict(val_subset)
    probabilities = model.predict_proba(val_subset)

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

    results.append({
        "experiment": experiment_name,
        "features_used": len(selected_columns),
        "features_removed": len(removed_features),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "log_loss": validation_log_loss
    })

output_dir = Path("results/ablation_mlp")
output_dir.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv(output_dir / "ablation_mlp_results.csv", index=False)

print("\nAblation results saved to:", output_dir)
