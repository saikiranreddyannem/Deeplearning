
import json
from pathlib import Path

import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVALUATION_FILE = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
    / "evaluation_summary.json"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "comparison"

MODEL_NAMES = ["ANN", "CNN", "RESNET18"]

METRICS = {
    "accuracy": {
        "title": "Model Accuracy Comparison",
        "filename": "accuracy_comparison.png",
        "label": "Accuracy (%)"
    },
    "macro_precision": {
        "title": "Model Precision Comparison",
        "filename": "precision_comparison.png",
        "label": "Macro Precision (%)"
    },
    "macro_recall": {
        "title": "Model Recall Comparison",
        "filename": "recall_comparison.png",
        "label": "Macro Recall (%)"
    },
    "macro_f1": {
        "title": "Model F1-Score Comparison",
        "filename": "f1_score_comparison.png",
        "label": "Macro F1-score (%)"
    },
    "roc_auc": {
        "title": "Model ROC-AUC Comparison",
        "filename": "roc_auc_comparison.png",
        "label": "ROC-AUC (%)"
    }
}


# --------------------------------------------------
# 2. LOAD EVALUATION RESULTS
# --------------------------------------------------

def load_evaluation_results():

    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {EVALUATION_FILE}"
        )

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Evaluation results loaded successfully.")

    return data


# --------------------------------------------------
# 3. FIND INDIVIDUAL MODEL RESULTS
# --------------------------------------------------

def find_model_results(data):

    if not isinstance(data, dict):
        raise ValueError("Unexpected evaluation JSON format.")

    model_keys = {name.lower() for name in MODEL_NAMES}

    # Check whether all three model results exist
    # in the current dictionary.

    found_models = {}

    for key, value in data.items():

        if key.lower() in model_keys and isinstance(value, dict):

            found_models[key.lower()] = value

    # Return each model's own evaluation results.
    if all(name.lower() in found_models for name in MODEL_NAMES):

        return {
            model: found_models[model.lower()]
            for model in MODEL_NAMES
        }

    # Search nested dictionaries if necessary.
    for value in data.values():

        if isinstance(value, dict):

            try:
                return find_model_results(value)

            except ValueError:
                continue

    raise ValueError(
        "Could not find ANN, CNN and RESNET18 results "
        "inside evaluation_summary.json."
    )


# --------------------------------------------------
# 4. EXTRACT REQUIRED METRICS
# --------------------------------------------------

def extract_metrics(model_results):

    metric_aliases = {

        "accuracy": [
            "accuracy"
        ],

        "macro_precision": [
            "macro_precision",
            "precision"
        ],

        "macro_recall": [
            "macro_recall",
            "recall"
        ],

        "macro_f1": [
            "macro_f1",
            "macro_f1_score",
            "f1_score",
            "f1"
        ],

        "roc_auc": [
            "roc_auc",
            "roc_auc_parasitized"
        ]
    }

    comparison_data = {}

    for model_name in MODEL_NAMES:

        saved_metrics = model_results[model_name]

        # Make metric names case-insensitive.
        saved_metrics = {
            key.lower(): value
            for key, value in saved_metrics.items()
        }

        comparison_data[model_name] = {}

        for metric_name, aliases in metric_aliases.items():

            metric_value = None

            for alias in aliases:

                if alias in saved_metrics:

                    metric_value = saved_metrics[alias]
                    break

            if metric_value is None:

                raise ValueError(
                    f"Metric '{metric_name}' missing for {model_name}. "
                    f"Available fields: {list(saved_metrics.keys())}"
                )

            comparison_data[model_name][metric_name] = float(
                metric_value
            )

    return comparison_data


# --------------------------------------------------
# 5. GENERATE INDIVIDUAL COMPARISON CHARTS
# --------------------------------------------------

def generate_comparison_charts(comparison_data):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for metric_name, config in METRICS.items():

        model_values = [

            comparison_data[model][metric_name] * 100

            for model in MODEL_NAMES
        ]

        plt.figure(figsize=(9, 6))

        bars = plt.bar(
            MODEL_NAMES,
            model_values,
            width=0.55
        )

        plt.title(
            config["title"],
            fontsize=15,
            fontweight="bold"
        )

        plt.xlabel("Models")
        plt.ylabel(config["label"])

        plt.ylim(0, 105)

        plt.grid(
            axis="y",
            linestyle="--",
            alpha=0.4
        )

        # Display metric values above each bar.
        for bar, value in zip(bars, model_values):

            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10
            )

        plt.tight_layout()

        output_path = OUTPUT_DIR / config["filename"]

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Chart saved: {output_path}")


# --------------------------------------------------
# 6. FIND BEST MODEL FOR EACH METRIC
# --------------------------------------------------

def find_best_models(comparison_data):

    best_models = {}

    for metric_name in METRICS:

        best_model = max(
            MODEL_NAMES,
            key=lambda model: comparison_data[model][metric_name]
        )

        best_models[metric_name] = {

            "model": best_model,

            "score": comparison_data[best_model][metric_name]

        }

    return best_models


# --------------------------------------------------
# 7. SAVE COMPARISON SUMMARY
# --------------------------------------------------

def save_comparison_summary(comparison_data, best_models):

    summary = {

        "models": comparison_data,

        "best_models": best_models

    }

    output_path = OUTPUT_DIR / "model_comparison_summary.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print(
        f"\nComparison summary saved: {output_path}"
    )


# --------------------------------------------------
# 8. DISPLAY COMPARISON TABLE
# --------------------------------------------------

def display_comparison(comparison_data):

    print("\n")

    print("=" * 78)

    print("                 FINAL MODEL COMPARISON")

    print("=" * 78)

    print(
        f"{'MODEL':<12}"
        f"{'ACCURACY':<14}"
        f"{'PRECISION':<14}"
        f"{'RECALL':<14}"
        f"{'F1-SCORE':<14}"
        f"{'ROC-AUC':<12}"
    )

    print("-" * 78)

    for model in MODEL_NAMES:

        metrics = comparison_data[model]

        print(

            f"{model:<12}"

            f"{metrics['accuracy'] * 100:<14.2f}"

            f"{metrics['macro_precision'] * 100:<14.2f}"

            f"{metrics['macro_recall'] * 100:<14.2f}"

            f"{metrics['macro_f1'] * 100:<14.2f}"

            f"{metrics['roc_auc'] * 100:<12.2f}"

        )

    print("=" * 78)


# --------------------------------------------------
# 9. DISPLAY BEST-PERFORMING MODELS
# --------------------------------------------------

def display_best_models(best_models):

    print("\nBEST MODEL FOR EACH METRIC")

    for metric, result in best_models.items():

        print(

            f"{metric}: "

            f"{result['model']} "

            f"({result['score'] * 100:.2f}%)"

        )


# --------------------------------------------------
# 10. MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)

    print("             MALARIA MODEL COMPARISON")

    print("=" * 65)

    # Load saved evaluation results.
    evaluation_data = load_evaluation_results()

    # Find individual model results.
    model_results = find_model_results(evaluation_data)

    # Extract model metrics.
    comparison_data = extract_metrics(model_results)

    # Generate comparison charts.
    print("\nGenerating comparison charts...")

    generate_comparison_charts(comparison_data)

    # Identify the best model for every metric.
    best_models = find_best_models(comparison_data)

    # Display comparison table.
    display_comparison(comparison_data)

    # Display best models.
    display_best_models(best_models)

    # Save comparison summary.
    save_comparison_summary(
        comparison_data,
        best_models
    )

    print("\nModel comparison completed successfully!")

    print("=" * 65)
