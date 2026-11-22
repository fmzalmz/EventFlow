
# EventFlow - Execute Sequence Generation Pipeline

# 1. Imports

from pathlib import Path
import joblib

from sequence_generation import (
    prepare_event_sequences,
    train_generation_model,
    run_validation_rollouts,
    evaluate_generation,
    create_ngram_comparison_tables,
    save_generation_figures,
    save_generation_results,
    save_generation_summary
)


# 2. File Configuration

PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_FILE = (
    PROJECT_DIR / "data" / "eventflow_train.csv"
)

FEATURE_FILE = (
    PROJECT_DIR / "results" /
    "feature_engineering" / "engineered_data.joblib"
)

MODEL_FILE = (
    PROJECT_DIR / "results" /
    "preprocessing" / "preprocessed_data.joblib"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results" / "sequence_generation"
)

NUMBER_OF_CLASSES = 14


# 3. Complete Generation Pipeline

def run_generation_pipeline(
    train_file=TRAIN_FILE,
    feature_file=FEATURE_FILE,
    model_file=MODEL_FILE,
    output_dir=OUTPUT_DIR
):

    train_file = Path(train_file)
    feature_file = Path(feature_file)
    model_file = Path(model_file)
    output_dir = Path(output_dir)

    print("=" * 60)
    print("EVENTFLOW - SEQUENCE GENERATION")
    print("=" * 60)


    # 4. Check Required Files

    for path in [
        train_file,
        feature_file,
        model_file
    ]:

        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("All required files found.")


    # 5. Load Saved Artifacts

    feature_data = joblib.load(feature_file)
    model_data = joblib.load(model_file)

    print("Feature artifact loaded.")
    print("Model artifact loaded.")


    # 6. Retrieve Class Names and Sequence IDs

    class_names = [
        str(x)
        for x in model_data["class_names"]
    ]

    if len(class_names) != NUMBER_OF_CLASSES:

        raise ValueError(
            f"Expected 14 classes, found {len(class_names)}."
        )

    train_sequence_ids = feature_data[
        "train_sequence_ids"
    ]

    validation_sequence_ids = feature_data[
        "validation_sequence_ids"
    ]

    print("Number of event classes:", len(class_names))


    # 7. Prepare Real Event Histories

    print("\nPreparing event sequences...")

    train_sequences, validation_sequences = (
        prepare_event_sequences(
            train_file,
            train_sequence_ids,
            validation_sequence_ids,
            class_names
        )
    )


    # 8. Train the Event Generation GRU

    print("\nTraining generation model...")

    model, epoch_losses, training_time = (
        train_generation_model(
            train_sequences,
            NUMBER_OF_CLASSES
        )
    )


    # 9. Generate Validation Rollouts

    print("\nGenerating stochastic continuations...")

    (
        real_continuations,
        generated_continuations,
        rollout_df
    ) = run_validation_rollouts(
        model,
        validation_sequences,
        class_names
    )


    # 10. Evaluate Generated Sequences

    print("\nEvaluating generated sequences...")

    diagnostics_df, event_frequency_df = (
        evaluate_generation(
            real_continuations,
            generated_continuations,
            class_names
        )
    )


    # 11. Create N-gram Comparison Tables

    bigram_df, trigram_df = (
        create_ngram_comparison_tables(
            real_continuations,
            generated_continuations,
            class_names
        )
    )


    # 12. Configure Output Files

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figure_dir = output_dir / "figures"

    workbook_file = (
        output_dir / "generation_results.xlsx"
    )

    summary_file = (
        output_dir / "generation_summary.txt"
    )


    # 13. Save Figures

    save_generation_figures(
        diagnostics_df,
        event_frequency_df,
        epoch_losses,
        figure_dir
    )


    # 14. Save Excel Workbook

    save_generation_results(
        diagnostics_df,
        event_frequency_df,
        bigram_df,
        trigram_df,
        rollout_df,
        epoch_losses,
        workbook_file
    )


    # 15. Save Text Summary

    save_generation_summary(
        diagnostics_df,
        training_time,
        epoch_losses,
        real_continuations,
        generated_continuations,
        summary_file
    )


    # 16. Finish

    print("\n" + "=" * 60)
    print("SEQUENCE GENERATION COMPLETED")
    print("=" * 60)

    print("Training time:", round(training_time, 2), "seconds")
    print("Validation prefixes:", len(real_continuations))
    print("Generated rollouts:", len(generated_continuations))
    print("Results saved to:", output_dir)


# 17. Execute Pipeline

if __name__ == "__main__":

    run_generation_pipeline()


