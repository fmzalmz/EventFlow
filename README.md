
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

### Models with Engineered Features

```bash
python src/logistic_regression_engineered.py
python src/mlp_engineered.py
```

### Ablation and Evaluation

```bash
python src/ablation.py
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

## Model Evaluation

Log Loss is the main evaluation metric. Accuracy and Macro F1-score are also used to compare the models.

Ablation experiments measure how different feature groups affect prediction performance.

## Sequence Generation

Generated event sequences are compared with real sequences using unigram, bigram and trigram distributions, Jensen-Shannon divergence and sequence uniqueness.

## Results

Model results, confusion matrices, ablation results and generated sequences are saved in the `results/` folder.
