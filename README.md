
# EventFlow: Temporal Event Prediction

Team: Deep_Minds

AI2210 – Deep Learning & Neural Networks

## Overview

EventFlow predicts the next event in a sequence using historical events and sensor measurements. We compare Logistic Regression, MLP and GRU models, study the effect of feature engineering and generate new event sequences.

## Installation

Python 3.12 is required.

```bash
git clone https://github.com/fmzalmz/EventFlow.git
cd EventFlow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Download the EventFlow dataset provided for the course and place these files in the `data/` folder:

- `eventflow_train.csv`
- `eventflow_test.csv`
- `eventflow_test_labels.csv`

The dataset is not included in this repository. The test labels are reserved for final evaluation and must not be used for training or model selection.

## Running the Project

Run the following commands in order from the project directory.

### Exploratory Data Analysis (Optional)

```bash
python src/explore_data.py
```

This script examines dataset dimensions, sequence lengths, event frequencies, missing values and data quality without accessing test labels.

### Data Preparation

```bash
python prepare_data.py
python prepare_features.py
```

### Baseline Models

```bash
python src/logistic_regression.py
python src/mlp.py
```

Our baseline adapts the provided course template. It includes event index and timestamp as numerical features and treats shift code as numerical rather than categorical. All model comparisons use the same sequence-level validation split.

### Models with Engineered Features

```bash
python src/logistic_regression_engineered.py
python src/mlp_engineered.py
```

### Additional MLP Experiments

```bash
python src/mlp_deep.py
python src/mlp_deep_tuned.py
```

These experiments evaluate deeper MLP architectures and hyperparameter tuning using engineered features.

### Ablation and Evaluation

```bash
python src/ablation.py
python src/ablation_mlp.py
python src/evaluate_models.py
```

### GRU

```bash
python run_gru.py
```

### Sequence Generation

```bash
python run_generation.py
```

### Consolidated Model Comparison

```bash
python src/compare_models.py
```

This script combines all eight validation experiments and ranks them by Log Loss. The consolidated results are saved in `results/comparison/validation_comparison.csv`.

### Final Training and Test Evaluation

```bash
python -m src.final_prediction
python src/evaluate_final.py
```

The engineered MLP is selected based on validation Log Loss. The preprocessor and model are refitted on all 1,197,463 supervised training examples using the selected hyperparameters.

The final model predicts a probability distribution over 14 event classes for each of the 900 test sequences. During preprocessing, only test sequence IDs are loaded to verify alignment. Actual test target values are loaded only during final evaluation.

## Model Evaluation

Log Loss is the main evaluation metric. Accuracy and Macro F1-score are also used to compare the models.

Ablation experiments measure how different feature groups affect prediction performance.

## Sequence Generation

Generated event sequences are compared with real sequences using unigram, bigram and trigram distributions, Jensen-Shannon divergence and sequence uniqueness.

## Results

Model results, confusion matrices, ablation results and generated sequences are saved in the `results/` folder.

### Final Test Results

| Metric | Result |
|---|---:|
| Log Loss | 1.5909 |
| Accuracy | 52.78% |
| Macro F1-score | 0.2286 |

The final evaluation outputs are saved in `results/final_prediction/`:

- `test_predictions.csv`: Predicted probabilities for all 900 test sequences across 14 event classes.
- `test_results.csv`: Final test evaluation metrics.
- `test_classification_report.txt`: Per-class test performance.
- `test_confusion_matrix.csv`: Final test prediction errors.
- `final_model.joblib`: Trained model, fitted preprocessor and class mappings.

The saved model file is generated locally when the final prediction script is executed.
