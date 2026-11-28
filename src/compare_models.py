from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"

experiments = [
    ("logistic_regression", "Baseline Logistic Regression"),
    ("logistic_regression_engineered", "Engineered Logistic Regression"),
    ("mlp", "Baseline MLP"),
    ("mlp_engineered", "Engineered MLP"),
    ("mlp_deep", "Deep MLP"),
    ("mlp_deep_tuned", "Tuned Deep MLP")
]

records = []

for folder, name in experiments:
    path = RESULTS_DIR / folder / f"{folder}_results.csv"
    result = pd.read_csv(path).iloc[0]

    records.append({
        "model": name,
        "features": result["features"],
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "log_loss": result["log_loss"]
    })

gru_results = pd.read_csv(
    RESULTS_DIR / "gru_prediction/gru_comparison.csv"
)

for _, result in gru_results.iterrows():
    records.append({
        "model": result["experiment"],
        "features": "sequential",
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "log_loss": result["log_loss"]
    })

comparison = pd.DataFrame(records)
comparison = comparison.sort_values(
    "log_loss"
).reset_index(drop=True)

comparison.insert(0, "rank", range(1, len(comparison) + 1))

output_dir = RESULTS_DIR / "comparison"
output_dir.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    output_dir / "validation_comparison.csv",
    index=False
)

print(comparison.to_string(index=False))
print("\nBest model:", comparison.iloc[0]["model"])
print("Results saved to: results/comparison/validation_comparison.csv")
