# EventFlow: Temporal Event Prediction

Team: Deep_Minds

AI2210 – Deep Learning & Neural Networks

## Overview

EventFlow predicts the next event in a sequence using historical events and sensor measurements. We compare Logistic Regression, MLP and GRU models, study the effect of feature engineering, and generate new event sequences.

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

The dataset is not included in this repository. The test labels are used only for the final evaluation in `src/final_prediction.py`, never for training or model selection.

## Running the Project

Run the following commands in order from the project folder.

### 1. Data Exploration (optional)

```bash
python src/explore_data.py
```

### 2. Data Preparation

```bash
python prepare_data.py
python prepare_features.py
```

`prepare_data.py` creates next-event targets, splits the training data by sequence (80% training, 20% validation) and fits preprocessing on the training split only.

`prepare_features.py` adds history, timing and sensor features calculated only from current and earlier events, and reuses the same split.

### 3. Baseline Models

```bash
python src/logistic_regression.py
python src/mlp.py
```

These use only the current event row. The baseline follows the course template, except that it includes event index and timestamp as numerical features and treats shift code as numerical.

### 4. Models with Engineered Features and Tuning

```bash
python src/logistic_regression_engineered.py
python src/mlp_engineered.py
```

Logistic Regression is tuned over `C = 0.1, 1.0, 10.0`. The MLP is tuned over hidden layers `(64,), (64, 64), (128, 64)`. The best setting is selected by validation Log Loss.

### 5. GRU

```bash
python run_gru.py
```

The GRU reads windows of recent events and learns patterns from the event history directly.

### 6. Ablation Study

```bash
python src/ablation_mlp.py
```

Removes one engineered feature group at a time from the MLP and measures the change in validation Log Loss.

### 7. Results Table

```bash
python src/compare_models.py
```

Combines the best validation result of each model, ranked by Log Loss, in `results/comparison/validation_comparison.csv`.

### 8. Final Training and Test Evaluation

```bash
python -m src.final_prediction
```

Retrains the validation-selected MLP on all training data, predicts a probability distribution over the 14 event classes for each of the 900 test sequences, and evaluates it with the test labels.

### 9. Sequence Generation

```bash
python run_generation.py
```

Trains an event-only GRU and generates several continuations from held-out validation prefixes by sampling from the predicted probabilities. Generated and real continuations are compared using event-frequency, bigram and trigram Jensen-Shannon divergence and sequence uniqueness.

## Evaluation

Log Loss is the main evaluation metric. Accuracy and Macro F1-score are also reported.

## Results

All results are saved in the `results/` folder. Each tuning script saves every setting it tried, sorted by validation Log Loss.

### Final Test Results

| Metric | Result |
|---|---:|
| Log Loss | 1.5909 |
| Accuracy | 52.78% |
| Macro F1-score | 0.2286 |

The final outputs are saved in `results/final_prediction/`:

- `test_predictions.csv`: predicted probabilities for all 900 test sequences.
- `test_results.csv`: final test metrics.
- `test_classification_report.txt`: per-class test performance.
- `test_confusion_matrix.csv`: final test prediction errors.


## AI Use

**Tools used:** ChatGPT and Claude.

### Code Development and Learning

ChatGPT and Claude were used to review code, suggest alternative implementations, provide code snippets, fix errors, and simplify code where appropriate. They also provided step-by-step explanations to help us understand the code, algorithms, and implementation choices.

Relevant files:

- `prepare_data.py`
- `prepare_features.py`
- `gru_model.py`
- `run_gru.py`
- `sequence_generation.py`
- `run_generation.py`
- `src/explore_data.py`
- `src/logistic_regression.py`
- `src/logistic_regression_engineered.py`
- `src/mlp.py`
- `src/mlp_engineered.py`
- `src/compare_models.py`
- `src/ablation_mlp.py`
- `src/final_prediction.py`

### GitHub Workflow

AI assisted with creating files, Git commands, committing changes, pushing updates, and organizing the repository.

### Report Structure and Formatting

Claude was used to create a report template, which both team members completed using their own explanations, experimental results, analysis, and conclusions. Claude was then used to format the completed content into the final PDF.

Both team members take full responsibility for the submitted code, experiments, results, and report.