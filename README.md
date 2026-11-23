# EventFlow: Temporal Event Prediction

**Team:** Deep_Minds

## Project Overview

EventFlow is a deep learning project that focuses on predicting the next operational event from historical event sequences.

The project uses timestamped event data, sensor measurements and historical patterns to predict the probability of the next event.

The project explores different machine learning and deep learning approaches, including Logistic Regression, Multi-Layer Perceptron (MLP) and Gated Recurrent Unit (GRU) models.

It also includes feature engineering, model evaluation and generative event sequence analysis.

## Project Structure

The repository is organized into the following main directories and files:

```text
EventFlow/
│
├── data/                   # Project datasets
│
├── results/                # Generated outputs and experiment results
│
├── src/                    # Source code modules
│
├── gru_model.py             # GRU model implementation
├── prepare_data.py          # Data preprocessing pipeline
├── prepare_features.py      # Feature engineering pipeline
├── run_gru.py               # GRU training and evaluation
├── run_generation.py        # Sequence generation pipeline
├── sequence_generation.py  # Sequence generation functions
│
├── requirements.txt         # Project dependencies
├── README.md                # Project documentation
└── .gitignore               # Git ignored files

```

## Installation and Setup

### Requirements

- Python 3.12
- NumPy
- Pandas
- SciPy
- Scikit-learn
- PyTorch
- Joblib
- Matplotlib
- OpenPyXL

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/deepminds2026/EventFlow.git
   ```

2. Navigate to the project directory:

   ```bash
   cd EventFlow
   ```

3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```
## Running the Project

The project pipeline consists of the following stages:

1. Data preprocessing
2. Feature engineering
3. GRU model training and evaluation
4. Event sequence generation

To execute the pipeline, run the following commands from the project directory:

```bash
python prepare_data.py
python prepare_features.py
python run_gru.py
python run_generation.py
```

The generated outputs and experiment results are saved in the `results/` directory.

## Generated Outputs

The project saves its generated files and experiment results in the `results/` directory.

The main output folders are:

- `preprocessing/` – Preprocessed data and preprocessing summary.
- `feature_engineering/` – Engineered features and feature engineering summary.
- `gru_prediction/` – Trained GRU model, model weights, comparison results, and training history.
- `sequence_generation/` – Generated event sequences, figures, and generation summary.

These outputs allow the experiments and results to be reviewed and analyzed after running the project pipeline.

## Models and Evaluation

EventFlow compares three machine learning approaches for predicting the next event.

### Logistic Regression

Logistic Regression is used as a baseline model. It provides a simple reference for evaluating whether more advanced models improve prediction performance.

### Multi-Layer Perceptron (MLP)

The MLP is a neural network that learns nonlinear relationships between input features and the next event. The project evaluates MLP models using baseline and engineered features.

### Gated Recurrent Unit (GRU)

The GRU is a recurrent neural network designed to process sequential information. It uses chronological windows of previous event records to predict the next event.

### Evaluation Metrics

The models are evaluated using three metrics:

- **Log Loss:** Measures the quality of predicted probabilities. Lower values indicate better performance.
- **Accuracy:** Measures the proportion of correctly predicted events. Higher values indicate better performance.
- **Macro F1-Score:** Measures classification performance across all event classes, giving each class equal importance.

Validation results are used to compare the models and assess the effect of feature engineering.

## Event Sequence Generation

EventFlow also includes a generative component that produces synthetic event sequences.

The generation process uses patterns learned from the training data to create new sequences of operational events.

The generated sequences are evaluated by comparing them with real event sequences using:

- **Unigram Distribution:** Compares the frequencies of individual event types.
- **Bigram Distribution:** Compares the frequencies of consecutive event pairs.
- **Trigram Distribution:** Compares the frequencies of consecutive groups of three events.
- **Jensen-Shannon Divergence:** Measures the difference between real and generated event distributions. Lower values indicate greater similarity.
- **Sequence Uniqueness:** Measures the proportion of generated sequences that are distinct.

These evaluations help assess whether the generated sequences reproduce realistic event patterns while maintaining diversity.
