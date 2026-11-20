
# EventFlow - GRU Model
# AI2210 - Deep Learning & Neural Networks

import numpy as np
import torch
import torch.nn as nn
import joblib

from sklearn.metrics import accuracy_score, f1_score, log_loss


# 1. Configuration

RANDOM_STATE = 42
MAX_EPOCHS = 6
PATIENCE = 2
GRU_BATCH_SIZE = 512

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 2. GRU Architecture

class GRUModel(nn.Module):

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.25)

        self.output = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        output, _ = self.gru(x)

        final_state = output[:, -1, :]

        final_state = self.dropout(final_state)

        return self.output(final_state)



# 3. Build sequence windows

def build_windows(sequence_ids, context_length):

    windows = np.zeros(
        (len(sequence_ids), context_length),
        dtype=np.int32
    )

    start = 0

    while start < len(sequence_ids):

        end = start + 1

        while (
            end < len(sequence_ids)
            and sequence_ids[end] == sequence_ids[start]
        ):
            end += 1

        for position in range(start, end):

            history_start = max(
                start,
                position - context_length + 1
            )

            indices = np.arange(
                history_start,
                position + 1
            ) + 1

            windows[position, -len(indices):] = indices

        start = end

    return windows

# 4. Prepare input batches

from scipy import sparse


def prepare_padded_matrix(matrix):

    zero_row = sparse.csr_matrix(
        (1, matrix.shape[1]),
        dtype=np.float32
    )

    return sparse.vstack(
        [zero_row, matrix],
        format="csr"
    )


def gru_batch(padded_matrix, windows, indices):

    selected = windows[indices]

    flattened = selected.reshape(-1)

    batch = padded_matrix[flattened]

    if sparse.issparse(batch):
        batch = batch.toarray()

    batch = np.asarray(batch, dtype=np.float32)

    return torch.from_numpy(
        batch.reshape(
            len(indices),
            selected.shape[1],
            padded_matrix.shape[1]
        )
    ).to(DEVICE)


# 5. Evaluate GRU predictions

def evaluate_gru(model, padded_matrix, windows):

    model.eval()

    outputs = []

    with torch.no_grad():

        for start in range(0, len(windows), GRU_BATCH_SIZE):

            indices = np.arange(
                start,
                min(start + GRU_BATCH_SIZE, len(windows))
            )

            inputs = gru_batch(
                padded_matrix,
                windows,
                indices
            )

            probabilities = torch.softmax(
                model(inputs),
                dim=1
            )

            outputs.append(
                probabilities.cpu().numpy()
            )

    return np.vstack(outputs)



# 6. GRU Training

import copy
import time


def train_gru(
    X_train,
    X_valid,
    y_train,
    y_valid,
    train_sequence_ids,
    valid_sequence_ids,
    number_of_classes,
    hidden_size,
    context_length,
    learning_rate,
    experiment_name
):

    start = time.time()

    train_windows = build_windows(
        train_sequence_ids, context_length
    )

    valid_windows = build_windows(
        valid_sequence_ids, context_length
    )

    train_padded = prepare_padded_matrix(X_train)
    valid_padded = prepare_padded_matrix(X_valid)

    model = GRUModel(
        input_size=X_train.shape[1],
        hidden_size=hidden_size,
        output_size=number_of_classes
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0001
    )

    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    waiting = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        permutation = np.random.permutation(len(y_train))

        total_loss = 0.0
        total_count = 0

        for start_index in range(
            0, len(permutation), GRU_BATCH_SIZE
        ):

            indices = permutation[
                start_index:start_index + GRU_BATCH_SIZE
            ]

            inputs = gru_batch(
                train_padded, train_windows, indices
            )

            targets = torch.from_numpy(
                y_train[indices]
            ).long().to(DEVICE)

            optimizer.zero_grad()

            logits = model(inputs)

            loss = criterion(logits, targets)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item() * len(indices)
            total_count += len(indices)

        training_loss = total_loss / max(total_count, 1)

        probabilities = evaluate_gru(
            model, valid_padded, valid_windows
        )

        validation_loss = log_loss(
            y_valid,
            probabilities,
            labels=np.arange(number_of_classes)
        )

        history.append({
            "epoch": epoch,
            "training_loss": float(training_loss),
            "validation_log_loss": float(validation_loss)
        })

        print(
            f"{experiment_name} | "
            f"Epoch {epoch}/{MAX_EPOCHS} | "
            f"Train loss {training_loss:.5f} | "
            f"Validation loss {validation_loss:.5f}"
        )

        if validation_loss < best_loss:

            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            waiting = 0

        else:

            waiting += 1

        if waiting >= PATIENCE:

            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError("GRU did not produce a valid model.")

    model.load_state_dict(best_state)

    probabilities = evaluate_gru(
        model, valid_padded, valid_windows
    )

    predictions = np.argmax(probabilities, axis=1)

    result = {
        "experiment": experiment_name,
        "log_loss": best_loss,
        "accuracy": accuracy_score(y_valid, predictions),
        "macro_f1": f1_score(
            y_valid, predictions, average="macro"
        ),
        "hidden_size": hidden_size,
        "context_length": context_length,
        "learning_rate": learning_rate,
        "best_epoch": best_epoch,
        "training_seconds": time.time() - start,
        "history": history
    }

    return model, result



# 7. GRU Hyperparameter Experiments

def run_gru_experiments(
    X_train,
    X_valid,
    y_train,
    y_valid,
    train_sequence_ids,
    valid_sequence_ids,
    number_of_classes
):

    configurations = [
        {
            "hidden_size": 64,
            "context_length": 3,
            "learning_rate": 0.001,
            "experiment_name": "GRU - Hidden 64 Context 3"
        },
        {
            "hidden_size": 128,
            "context_length": 5,
            "learning_rate": 0.0005,
            "experiment_name": "GRU - Hidden 128 Context 5"
        }
    ]

    results = []
    best_model = None
    best_result = None

    for config in configurations:

        model, result = train_gru(
            X_train,
            X_valid,
            y_train,
            y_valid,
            train_sequence_ids,
            valid_sequence_ids,
            number_of_classes,
            **config
        )

        results.append(result)

        if (
            best_result is None
            or result["log_loss"] < best_result["log_loss"]
        ):
            best_model = model
            best_result = result

    print("\nBest GRU:", best_result["experiment"])
    print("Best Log Loss:", best_result["log_loss"])

    return best_model, best_result, results
