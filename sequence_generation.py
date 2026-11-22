
# EventFlow - Sequence Generation

# 1. Imports

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import time

from torch.utils.data import TensorDataset, DataLoader


# 2. Configuration

RANDOM_STATE = 42

GEN_CONTEXT_LENGTH = 5
GEN_MAX_TRAINING_WINDOWS = 300000
GEN_HIDDEN_SIZE = 64
GEN_BATCH_SIZE = 1024
GEN_EPOCHS = 3
GEN_TEMPERATURE = 0.90

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


# 3. Event Training Windows

def create_event_training_windows(
    sequences,
    context_length,
    maximum_windows
):

    contexts = []
    targets = []

    for sequence in sequences:

        sequence = np.asarray(sequence, dtype=np.int64)

        for target_position in range(1, len(sequence)):

            start = max(
                0,
                target_position - context_length
            )

            history = sequence[start:target_position]

            padded = np.zeros(
                context_length,
                dtype=np.int64
            )

            padded[-len(history):] = history + 1

            contexts.append(padded)
            targets.append(sequence[target_position])

    if not contexts:
        raise ValueError("No training windows were created.")

    contexts = np.asarray(contexts, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)

    if len(contexts) > maximum_windows:

        rng = np.random.default_rng(RANDOM_STATE)

        selected = rng.choice(
            len(contexts),
            size=maximum_windows,
            replace=False
        )

        contexts = contexts[selected]
        targets = targets[selected]

    return contexts, targets


# 4. Sequence Generation GRU Architecture

class EventGenerationGRU(nn.Module):

    def __init__(
        self,
        number_of_classes,
        embedding_size=32,
        hidden_size=64
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            number_of_classes + 1,
            embedding_size,
            padding_idx=0
        )

        self.gru = nn.GRU(
            input_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.output = nn.Linear(
            hidden_size,
            number_of_classes
        )

    def forward(self, x):

        embedded = self.embedding(x)

        output, _ = self.gru(embedded)

        final_state = output[:, -1, :]

        return self.output(final_state)



# 5. Train the Sequence Generation Model

def train_generation_model(
    train_sequences,
    number_of_classes
):

    generation_X, generation_y = create_event_training_windows(
        train_sequences,
        GEN_CONTEXT_LENGTH,
        GEN_MAX_TRAINING_WINDOWS
    )

    print("Generative training windows:", len(generation_X))

    model = EventGenerationGRU(
        number_of_classes,
        embedding_size=32,
        hidden_size=GEN_HIDDEN_SIZE
    ).to(DEVICE)

    dataset = TensorDataset(
        torch.tensor(generation_X, dtype=torch.long),
        torch.tensor(generation_y, dtype=torch.long)
    )

    loader = DataLoader(
        dataset,
        batch_size=GEN_BATCH_SIZE,
        shuffle=True
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    training_start = time.time()
    epoch_losses = []

    for epoch in range(GEN_EPOCHS):

        model.train()

        total_loss = 0.0
        total_examples = 0

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(logits, batch_y)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            total_examples += len(batch_y)

        average_loss = total_loss / max(total_examples, 1)

        epoch_losses.append(average_loss)

        print(
            f"Generative GRU | Epoch {epoch + 1}/{GEN_EPOCHS} "
            f"| Loss: {average_loss:.5f}"
        )

    training_time = time.time() - training_start

    return model, epoch_losses, training_time



# 6. Stochastic Sampling

def sample_next_event(
    model,
    history,
    context_length=GEN_CONTEXT_LENGTH,
    temperature=GEN_TEMPERATURE
):

    model.eval()

    encoded_history = np.asarray(
        history[-context_length:],
        dtype=np.int64
    ) + 1

    padded = np.zeros(
        context_length,
        dtype=np.int64
    )

    if len(encoded_history) > 0:
        padded[-len(encoded_history):] = encoded_history

    input_tensor = torch.tensor(
        padded.reshape(1, -1),
        dtype=torch.long
    ).to(DEVICE)

    with torch.no_grad():

        logits = model(input_tensor)

        logits = logits / temperature

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        sampled = torch.multinomial(
            probabilities,
            num_samples=1
        ).item()

    return int(sampled)


# 7. Generate Future Events

def generate_continuation(
    model,
    prefix,
    rollout_length=20,
    context_length=GEN_CONTEXT_LENGTH,
    temperature=GEN_TEMPERATURE
):

    history = list(prefix)

    generated = []

    for _ in range(rollout_length):

        next_event = sample_next_event(
            model,
            history,
            context_length,
            temperature
        )

        generated.append(next_event)

        history.append(next_event)

    return generated



# 8. Validation Prefixes and Rollouts

GEN_PREFIX_COUNT = 40
GEN_ROLLOUT_LENGTH = 20
GEN_ROLLOUTS_PER_PREFIX = 5


def run_validation_rollouts(
    model,
    validation_sequences,
    class_names
):

    rng = np.random.default_rng(RANDOM_STATE)

    eligible_validation = [
        sequence
        for sequence in validation_sequences
        if len(sequence) >= (
            GEN_CONTEXT_LENGTH
            + GEN_ROLLOUT_LENGTH
            + 1
        )
    ]

    if len(eligible_validation) < 5:
        raise ValueError(
            "Not enough long validation sequences "
            "for generative analysis."
        )

    selected_count = min(
        GEN_PREFIX_COUNT,
        len(eligible_validation)
    )

    selected_indices = rng.choice(
        len(eligible_validation),
        size=selected_count,
        replace=False
    )

    selected_validation = [
        eligible_validation[index]
        for index in selected_indices
    ]

    real_continuations = []
    generated_continuations = []
    rollout_rows = []

    for prefix_number, sequence in enumerate(
        selected_validation,
        start=1
    ):

        split_position = max(
            GEN_CONTEXT_LENGTH,
            int(len(sequence) * 0.60)
        )

        if split_position + GEN_ROLLOUT_LENGTH > len(sequence):
            split_position = len(sequence) - GEN_ROLLOUT_LENGTH

        prefix = sequence[:split_position]

        real_continuation = list(
            sequence[
                split_position:
                split_position + GEN_ROLLOUT_LENGTH
            ]
        )

        real_continuations.append(real_continuation)

        for rollout_number in range(
            1,
            GEN_ROLLOUTS_PER_PREFIX + 1
        ):

            generated = generate_continuation(
                model,
                prefix,
                GEN_ROLLOUT_LENGTH,
                GEN_CONTEXT_LENGTH,
                GEN_TEMPERATURE
            )

            generated_continuations.append(generated)

            rollout_rows.append({
                "Validation Prefix": prefix_number,
                "Rollout": rollout_number,
                "Prefix Length": len(prefix),
                "Real Continuation": " | ".join(
                    class_names[x]
                    for x in real_continuation
                ),
                "Generated Continuation": " | ".join(
                    class_names[x]
                    for x in generated
                )
            })

    print("Validation prefixes:", selected_count)

    print("Stochastic rollouts:", len(generated_continuations))

    print("Events per rollout:", GEN_ROLLOUT_LENGTH)

    return (
        real_continuations,
        generated_continuations,
        pd.DataFrame(rollout_rows)
    )



# 9. Generative Diagnostics

from scipy.spatial.distance import jensenshannon


def flatten_sequences(sequences):

    return [
        event
        for sequence in sequences
        for event in sequence
    ]


def event_frequency_distribution(
    sequences,
    number_of_classes
):

    counts = np.zeros(
        number_of_classes,
        dtype=np.float64
    )

    for event in flatten_sequences(sequences):
        counts[event] += 1

    return counts / max(counts.sum(), 1)


def ngram_distribution(sequences, n):

    counts = {}

    for sequence in sequences:

        for start in range(len(sequence) - n + 1):

            gram = tuple(sequence[start:start + n])

            counts[gram] = counts.get(gram, 0) + 1

    total = sum(counts.values())

    if total == 0:
        return {}

    return {
        key: value / total
        for key, value in counts.items()
    }


def ngram_js_divergence(
    real_sequences,
    generated_sequences,
    n
):

    real_distribution = ngram_distribution(
        real_sequences, n
    )

    generated_distribution = ngram_distribution(
        generated_sequences, n
    )

    all_ngrams = sorted(
        set(real_distribution)
        | set(generated_distribution)
    )

    if not all_ngrams:
        return np.nan

    real_values = np.array([
        real_distribution.get(gram, 0.0)
        for gram in all_ngrams
    ])

    generated_values = np.array([
        generated_distribution.get(gram, 0.0)
        for gram in all_ngrams
    ])

    return float(
        jensenshannon(
            real_values,
            generated_values
        ) ** 2
    )


def evaluate_generation(
    real_continuations,
    generated_continuations,
    class_names
):

    number_of_classes = len(class_names)

    real_frequency = event_frequency_distribution(
        real_continuations,
        number_of_classes
    )

    generated_frequency = event_frequency_distribution(
        generated_continuations,
        number_of_classes
    )

    frequency_js = float(
        jensenshannon(
            real_frequency,
            generated_frequency
        ) ** 2
    )

    bigram_js = ngram_js_divergence(
        real_continuations,
        generated_continuations,
        2
    )

    trigram_js = ngram_js_divergence(
        real_continuations,
        generated_continuations,
        3
    )

    unique_generated_sequences = len({
        tuple(sequence)
        for sequence in generated_continuations
    })

    unique_sequence_ratio = (
        unique_generated_sequences
        / max(len(generated_continuations), 1)
    )

    generated_bigrams = ngram_distribution(
        generated_continuations, 2
    )

    generated_trigrams = ngram_distribution(
        generated_continuations, 3
    )

    unique_bigram_ratio = (
        len(generated_bigrams)
        / max(
            sum(
                len(sequence) - 1
                for sequence in generated_continuations
            ),
            1
        )
    )

    unique_trigram_ratio = (
        len(generated_trigrams)
        / max(
            sum(
                max(len(sequence) - 2, 0)
                for sequence in generated_continuations
            ),
            1
        )
    )

    diagnostics_df = pd.DataFrame([
        {
            "Diagnostic": "Event frequency JS divergence",
            "Value": frequency_js,
            "Interpretation":
                "Lower indicates closer event frequency distributions."
        },
        {
            "Diagnostic": "Bigram JS divergence",
            "Value": bigram_js,
            "Interpretation":
                "Lower indicates closer adjacent-event ordering."
        },
        {
            "Diagnostic": "Trigram JS divergence",
            "Value": trigram_js,
            "Interpretation":
                "Lower indicates closer three-event ordering."
        },
        {
            "Diagnostic": "Unique rollout sequence ratio",
            "Value": unique_sequence_ratio,
            "Interpretation":
                "Higher indicates more distinct generated sequences."
        },
        {
            "Diagnostic": "Unique generated bigram ratio",
            "Value": unique_bigram_ratio,
            "Interpretation":
                "Higher indicates greater adjacent-event variety."
        },
        {
            "Diagnostic": "Unique generated trigram ratio",
            "Value": unique_trigram_ratio,
            "Interpretation":
                "Higher indicates greater three-event variety."
        }
    ])

    event_frequency_df = pd.DataFrame({
        "Event": class_names,
        "Real Frequency": real_frequency,
        "Generated Frequency": generated_frequency
    })

    event_frequency_df["Difference"] = (
        event_frequency_df["Generated Frequency"]
        - event_frequency_df["Real Frequency"]
    )

    print(diagnostics_df.to_string(index=False))

    return diagnostics_df, event_frequency_df



# 10. Bigram and Trigram Comparison Tables

def create_ngram_comparison_tables(
    real_continuations,
    generated_continuations,
    class_names
):

    real_bigram = ngram_distribution(
        real_continuations, 2
    )

    generated_bigram = ngram_distribution(
        generated_continuations, 2
    )

    bigram_rows = []

    for gram in sorted(
        set(real_bigram) | set(generated_bigram)
    ):

        bigram_rows.append({
            "First Event": class_names[gram[0]],
            "Second Event": class_names[gram[1]],
            "Real Frequency": real_bigram.get(gram, 0.0),
            "Generated Frequency": generated_bigram.get(gram, 0.0)
        })

    bigram_df = pd.DataFrame(bigram_rows)

    real_trigram = ngram_distribution(
        real_continuations, 3
    )

    generated_trigram = ngram_distribution(
        generated_continuations, 3
    )

    trigram_rows = []

    for gram in sorted(
        set(real_trigram) | set(generated_trigram)
    ):

        trigram_rows.append({
            "First Event": class_names[gram[0]],
            "Second Event": class_names[gram[1]],
            "Third Event": class_names[gram[2]],
            "Real Frequency": real_trigram.get(gram, 0.0),
            "Generated Frequency": generated_trigram.get(gram, 0.0)
        })

    trigram_df = pd.DataFrame(trigram_rows)

    return bigram_df, trigram_df



# 11. Generate Sequence Generation Figures

import matplotlib.pyplot as plt
from pathlib import Path


def save_generation_figures(
    diagnostics_df,
    event_frequency_df,
    epoch_losses,
    figure_dir
):

    figure_dir = Path(figure_dir)

    figure_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Figure 4: Event Frequency Comparison

    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(len(event_frequency_df))
    width = 0.38

    ax.bar(
        x - width / 2,
        event_frequency_df["Real Frequency"],
        width,
        label="Real"
    )

    ax.bar(
        x + width / 2,
        event_frequency_df["Generated Frequency"],
        width,
        label="Generated"
    )

    ax.set_title("Real vs Generated Event Frequencies")

    ax.set_ylabel("Relative Frequency")

    ax.set_xticks(x)

    ax.set_xticklabels(
        event_frequency_df["Event"],
        rotation=65,
        ha="right",
        fontsize=8
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figure_dir / "04_event_frequency_comparison.png",
        dpi=300
    )

    plt.close(fig)


    # Figure 5: Generative Diagnostics

    diagnostic_plot = diagnostics_df[
        diagnostics_df["Diagnostic"].str.contains(
            "JS divergence"
        )
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        diagnostic_plot["Diagnostic"],
        diagnostic_plot["Value"]
    )

    ax.set_title(
        "Real vs Generated Sequence Distribution Differences"
    )

    ax.set_ylabel("Jensen-Shannon Divergence")

    ax.tick_params(
        axis="x",
        rotation=20
    )

    fig.tight_layout()

    fig.savefig(
        figure_dir / "05_sequence_distribution_diagnostics.png",
        dpi=300
    )

    plt.close(fig)


    # Figure 6: Generation Training Loss

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        range(1, len(epoch_losses) + 1),
        epoch_losses,
        marker="o"
    )

    ax.set_title("Event Generation GRU Training Loss")

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Training Loss")

    fig.tight_layout()

    fig.savefig(
        figure_dir / "06_generation_training_loss.png",
        dpi=300
    )

    plt.close(fig)

    print("Generation figures saved to:", figure_dir)



# 12. Save Generation Results

def save_generation_results(
    diagnostics_df,
    event_frequency_df,
    bigram_df,
    trigram_df,
    rollout_df,
    epoch_losses,
    workbook_file
):

    workbook_file = Path(workbook_file)

    workbook_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    generation_training_df = pd.DataFrame({
        "Epoch": np.arange(1, len(epoch_losses) + 1),
        "Training Loss": epoch_losses
    })

    with pd.ExcelWriter(
        workbook_file,
        engine="openpyxl"
    ) as writer:

        diagnostics_df.to_excel(
            writer,
            sheet_name="Generative Diagnostics",
            index=False
        )

        event_frequency_df.to_excel(
            writer,
            sheet_name="Event Frequencies",
            index=False
        )

        bigram_df.to_excel(
            writer,
            sheet_name="Bigram Comparison",
            index=False
        )

        trigram_df.to_excel(
            writer,
            sheet_name="Trigram Comparison",
            index=False
        )

        rollout_df.to_excel(
            writer,
            sheet_name="Generated Examples",
            index=False
        )

        generation_training_df.to_excel(
            writer,
            sheet_name="Generation Training",
            index=False
        )

    print("Generation workbook saved to:", workbook_file)



# 13. Save Generation Summary

from datetime import datetime


def save_generation_summary(
    diagnostics_df,
    training_time,
    epoch_losses,
    real_continuations,
    generated_continuations,
    summary_file
):

    summary_file = Path(summary_file)

    summary_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_lines = [
        "EVENTFLOW - SEQUENCE GENERATION SUMMARY",
        "=" * 75,

        f"Created: {datetime.now():%Y-%m-%d %H:%M:%S}",

        "",
        "1. GENERATIVE ANALYSIS",

        "Generative architecture: Event-only GRU",
        "Training: From scratch",
        "Generative training data: Training sequences only",
        "Comparison data: Held-out validation sequences",

        f"Generative epochs: {len(epoch_losses)}",
        f"Training time (seconds): {training_time:.2f}",
        f"Validation prefixes: {len(real_continuations)}",
        f"Generated rollouts: {len(generated_continuations)}",
        f"Rollouts per prefix: {GEN_ROLLOUTS_PER_PREFIX}",
        f"Events per rollout: {GEN_ROLLOUT_LENGTH}",
        f"Sampling temperature: {GEN_TEMPERATURE}",

        "",
        "2. GENERATIVE DIAGNOSTICS"
    ]

    for _, row in diagnostics_df.iterrows():

        summary_lines.append(
            f"{row['Diagnostic']}: {row['Value']:.8f}"
        )

    summary_lines.extend([
        "",
        "3. GENERATIVE LIMITATIONS",

        "The event-only generator models event types, "
        "not sensor readings or time gaps.",

        "Generated continuations are stochastic samples, "
        "not guaranteed forecasts.",

        "The generation comparison uses held-out "
        "validation histories.",

        "The test labels are not used in generative training.",

        "The diversity measures do not prove that "
        "every generated sequence is realistic.",

        "",
        "END OF SUMMARY"
    ])

    summary_file.write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    print("Generation summary saved to:", summary_file)



# 14. Prepare Real Event Sequences

def prepare_event_sequences(
    train_file,
    train_sequence_ids,
    validation_sequence_ids,
    class_names
):

    train_df = pd.read_csv(
        train_file,
        usecols=[
            "sequence_id",
            "event_index",
            "event_type"
        ]
    )

    train_df = train_df.sort_values(
        ["sequence_id", "event_index"]
    ).reset_index(drop=True)

    train_id_set = {
        str(sequence_id)
        for sequence_id in np.asarray(
            train_sequence_ids
        ).reshape(-1)
    }

    validation_id_set = {
        str(sequence_id)
        for sequence_id in np.asarray(
            validation_sequence_ids
        ).reshape(-1)
    }

    if train_id_set.intersection(validation_id_set):

        raise ValueError(
            "Training and validation sequence IDs overlap."
        )

    class_to_index = {
        str(name): index
        for index, name in enumerate(class_names)
    }

    train_df["sequence_id_string"] = (
        train_df["sequence_id"].astype(str)
    )

    train_df["event_index"] = pd.to_numeric(
        train_df["event_index"],
        errors="coerce"
    )

    train_df["event_code"] = (
        train_df["event_type"]
        .astype(str)
        .map(class_to_index)
    )

    if train_df["event_code"].isna().any():

        raise ValueError(
            "Training data contains unknown event types."
        )

    train_df["event_code"] = (
        train_df["event_code"].astype(int)
    )

    train_sequences = []
    validation_sequences = []

    for sequence_id, group in train_df.groupby(
        "sequence_id_string",
        sort=False
    ):

        events = group["event_code"].to_numpy(
            dtype=np.int64
        )

        if len(events) < 2:
            continue

        if sequence_id in train_id_set:

            train_sequences.append(events)

        elif sequence_id in validation_id_set:

            validation_sequences.append(events)

    print("Training event histories:", len(train_sequences))

    print(
        "Validation event histories:",
        len(validation_sequences)
    )

    return train_sequences, validation_sequences
