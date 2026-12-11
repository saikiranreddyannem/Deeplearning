
import json

from pathlib import Path
from datetime import datetime, timedelta

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ==========================================================
# 1. PROJECT PATH CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

COMPARISON_DIR = RESULTS_DIR / "comparison"

IMAGE_DIR = (
    BASE_DIR.parent
    / "DeepLearning_Web"
    / "static"
    / "images"
    / "sequence"
    / "comparison"
)

COMPARISON_DIR.mkdir(
    parents=True,
    exist_ok=True
)

IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 2. MODEL CONFIGURATION
# ==========================================================

MODEL_NAMES = [
    "RNN",
    "LSTM",
    "GRU"
]

MODEL_COLORS = {
    "RNN": "#2563eb",
    "LSTM": "#16a34a",
    "GRU": "#7c3aed"
}

MODEL_FULL_NAMES = {
    "RNN": "Recurrent Neural Network",
    "LSTM": "Long Short-Term Memory",
    "GRU": "Gated Recurrent Unit"
}

FORECAST_HORIZON = 7


# ==========================================================
# 3. GRAPH CONFIGURATION
# ==========================================================

plt.rcParams.update({

    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ==========================================================
# 4. LOAD INDIVIDUAL MODEL RESULTS
# ==========================================================

def load_model_results(model_name):

    result_path = (
        RESULTS_DIR
        / model_name.lower()
        / "results.json"
    )

    if not result_path.is_file():

        raise FileNotFoundError(

            f"{model_name} results not found:\n"
            f"{result_path}\n\n"

            f"Execute {model_name.lower()}.py "
            f"before running model comparison."
        )

    with open(
        result_path,
        mode="r",
        encoding="utf-8"
    ) as file:

        results = json.load(file)

    print(
        f"{model_name} results loaded successfully."
    )

    return results


# ==========================================================
# 5. LOAD ALL THREE MODELS
# ==========================================================

def load_all_results():

    all_results = {}

    for model_name in MODEL_NAMES:

        all_results[model_name] = (
            load_model_results(model_name)
        )

    return all_results


# ==========================================================
# 6. VALIDATE MODEL RESULTS
# ==========================================================

def validate_results(all_results):

    required_fields = [

        "model",
        "dataset",
        "configuration",
        "total_parameters",
        "training_time",
        "training_losses",
        "final_training_loss",
        "metrics",
        "baseline_metrics",
        "horizon_metrics",
        "forecast",
        "test_predictions"
    ]

    required_metrics = [
        "mae",
        "mse",
        "rmse",
        "r2"
    ]

    reference = all_results["RNN"]

    reference_dataset = reference["dataset"]

    reference_configuration = (
        reference["configuration"]
    )

    reference_predictions = (
        reference["test_predictions"]
    )

    reference_forecast = reference["forecast"]

    dataset_fields = [

        "total_records",
        "start_date",
        "end_date",
        "training_records",
        "testing_records",
        "training_sequences",
        "testing_sequences",
        "training_end_date",
        "testing_start_date"
    ]

    configuration_fields = [

        "input_size",
        "sequence_length",
        "forecast_horizon",
        "hidden_size",
        "num_layers",
        "epochs",
        "batch_size",
        "learning_rate",
        "train_ratio",
        "test_ratio",
        "normalization",
        "optimizer",
        "loss_function",
        "seed",
        "device"
    ]

    for model_name, results in all_results.items():

        # Validate required JSON fields.

        for field in required_fields:

            if field not in results:

                raise ValueError(
                    f"{model_name}: "
                    f"Missing required field '{field}'."
                )

        if results["model"].upper() != model_name:

            raise ValueError(
                f"Incorrect model name in "
                f"{model_name} results."
            )

        # Validate evaluation metrics.

        for metric in required_metrics:

            if metric not in results["metrics"]:

                raise ValueError(
                    f"{model_name}: "
                    f"Missing metric '{metric}'."
                )

            value = results["metrics"][metric]

            if metric == "r2" and value is None:
                continue

            if not np.isfinite(value):

                raise ValueError(
                    f"{model_name}: "
                    f"Invalid metric '{metric}'."
                )

            if metric != "r2" and value < 0:

                raise ValueError(
                    f"{model_name}: "
                    f"Negative error metric '{metric}'."
                )

        # Verify identical dataset splits.

        for field in dataset_fields:

            if (
                results["dataset"][field]
                != reference_dataset[field]
            ):

                raise ValueError(
                    f"{model_name}: Dataset mismatch "
                    f"in field '{field}'."
                )

        # Verify identical training configurations.

        for field in configuration_fields:

            if (
                results["configuration"][field]
                != reference_configuration[field]
            ):

                raise ValueError(
                    f"{model_name}: Configuration "
                    f"mismatch in field '{field}'."
                )

        if (
            results["configuration"]["forecast_horizon"]
            != FORECAST_HORIZON
        ):

            raise ValueError(
                f"{model_name}: Invalid forecast horizon."
            )

        # Validate training history.

        losses = results["training_losses"]

        if (
            len(losses)
            != results["configuration"]["epochs"]
        ):

            raise ValueError(
                f"{model_name}: Training history "
                f"does not match epoch count."
            )

        if not np.all(np.isfinite(losses)):

            raise ValueError(
                f"{model_name}: Invalid training losses."
            )

        if not np.isclose(
            losses[-1],
            results["final_training_loss"]
        ):

            raise ValueError(
                f"{model_name}: Final loss mismatch."
            )

        if (
            not np.isfinite(results["training_time"])
            or results["training_time"] < 0
            or results["total_parameters"] <= 0
        ):

            raise ValueError(
                f"{model_name}: Invalid training statistics."
            )

        # Validate seven-day forecast.

        forecast = results["forecast"]

        if len(forecast) != FORECAST_HORIZON:

            raise ValueError(
                f"{model_name}: Expected seven "
                f"forecast values."
            )

        if len(results["horizon_metrics"]) != FORECAST_HORIZON:

            raise ValueError(
                f"{model_name}: Invalid horizon metrics."
            )

        last_date = datetime.strptime(
            results["dataset"]["end_date"],
            "%Y-%m-%d"
        )

        for index in range(FORECAST_HORIZON):

            expected_date = (
                last_date + timedelta(days=index + 1)
            ).strftime("%Y-%m-%d")

            item = forecast[index]

            if (
                item["day"] != index + 1
                or item["date"] != expected_date
                or item["date"] != reference_forecast[index]["date"]
                or not np.isfinite(item["temperature"])
            ):

                raise ValueError(
                    f"{model_name}: Invalid forecast "
                    f"at Day {index + 1}."
                )

            horizon = results["horizon_metrics"][index]

            if (
                horizon["day"] != index + 1
                or not np.isfinite(horizon["rmse"])
                or horizon["rmse"] < 0
            ):

                raise ValueError(
                    f"{model_name}: Invalid horizon RMSE."
                )

        # Verify identical test samples.

        predictions = results["test_predictions"]

        if (
            not predictions
            or len(predictions) != len(reference_predictions)
            or len(predictions) != results["dataset"]["testing_sequences"]
        ):

            raise ValueError(
                f"{model_name}: Test sample count mismatch."
            )

        for index, (current, expected) in enumerate(
            zip(predictions, reference_predictions)
        ):

            if (
                current["forecast_origin"]
                != expected["forecast_origin"]

                or current["dates"]
                != expected["dates"]
            ):

                raise ValueError(
                    f"{model_name}: Test dates mismatch "
                    f"at sample {index + 1}."
                )

            for field in ["actual", "predicted"]:

                values = current[field]

                if (
                    len(values) != FORECAST_HORIZON
                    or not np.all(np.isfinite(values))
                ):

                    raise ValueError(
                        f"{model_name}: Invalid {field} "
                        f"values at sample {index + 1}."
                    )

            if not np.allclose(
                current["actual"],
                expected["actual"],
                rtol=0,
                atol=1e-5
            ):

                raise ValueError(
                    f"{model_name}: Actual temperature "
                    f"values do not match."
                )

        # Verify baseline RMSE.

        baseline_rmse = results["baseline_metrics"]["rmse"]

        if (
            not np.isfinite(baseline_rmse)
            or baseline_rmse < 0
            or not np.isclose(
                baseline_rmse,
                reference["baseline_metrics"]["rmse"],
                rtol=0,
                atol=1e-5
            )
        ):

            raise ValueError(
                f"{model_name}: Baseline RMSE mismatch."
            )

    print(
        "\nAll model results validated successfully."
    )

    print(
        "All models use matching test samples "
        "and training configurations."
    )


# ==========================================================
# 7. BASELINE IMPROVEMENT
# ==========================================================

def calculate_baseline_improvement(results):

    model_rmse = results["metrics"]["rmse"]

    baseline_rmse = (
        results["baseline_metrics"]["rmse"]
    )

    if baseline_rmse == 0:

        return None

    improvement = (

        (baseline_rmse - model_rmse)
        / baseline_rmse

    ) * 100

    return float(improvement)


# ==========================================================
# 8. PREPARE MODEL SUMMARY
# ==========================================================

def prepare_model_summary(all_results):

    summary = []

    for model_name in MODEL_NAMES:

        results = all_results[model_name]

        metrics = results["metrics"]

        model_summary = {

            "model": model_name,

            "full_name":
                MODEL_FULL_NAMES[model_name],

            "mae": metrics["mae"],

            "mse": metrics["mse"],

            "rmse": metrics["rmse"],

            "r2": metrics["r2"],

            "training_time":
                results["training_time"],

            "total_parameters":
                results["total_parameters"],

            "final_training_loss":
                results["final_training_loss"],

            "baseline_rmse":
                results["baseline_metrics"]["rmse"],

            "baseline_improvement":
                calculate_baseline_improvement(
                    results
                )
        }

        summary.append(model_summary)

    return summary


# ==========================================================
# 9. MODEL RANKING
# ==========================================================

def rank_models(summary):

    ranked_models = sorted(

        summary,

        key=lambda item: item["rmse"]
    )

    ranking = []

    for position, item in enumerate(
        ranked_models,
        start=1
    ):

        ranking.append({

            "rank": position,

            **item
        })

    return ranking


# ==========================================================
# 10. IDENTIFY BEST MODELS
# ==========================================================

def identify_best_models(summary):

    valid_r2_models = [

        item

        for item in summary

        if item["r2"] is not None
    ]

    return {

        "best_mae": min(

            summary,

            key=lambda item: item["mae"]

        )["model"],

        "best_mse": min(

            summary,

            key=lambda item: item["mse"]

        )["model"],

        "best_rmse": min(

            summary,

            key=lambda item: item["rmse"]

        )["model"],

        "best_r2": (

            max(

                valid_r2_models,

                key=lambda item: item["r2"]

            )["model"]

            if valid_r2_models

            else None
        ),

        "fastest_training": min(

            summary,

            key=lambda item: item["training_time"]

        )["model"],

        "fewest_parameters": min(

            summary,

            key=lambda item: item["total_parameters"]

        )["model"],

        "lowest_training_loss": min(

            summary,

            key=lambda item: item["final_training_loss"]

        )["model"]
    }


# ==========================================================
# 11. SAVE GRAPH
# ==========================================================

def save_graph(filename):

    plt.tight_layout()

    plt.savefig(

        IMAGE_DIR / filename,

        dpi=150,

        bbox_inches="tight",

        facecolor="white"
    )

    plt.close()

    print(
        f"Generated: {filename}"
    )


# ==========================================================
# 12. GENERIC BAR CHART FUNCTION
# ==========================================================

def plot_metric_comparison(

    summary,

    metric,

    title,

    ylabel,

    filename,

    number_format=".4f"
):

    names = [
        item["model"]
        for item in summary
    ]

    values = [

        item[metric]
        if item[metric] is not None
        else np.nan

        for item in summary
    ]

    colors = [

        MODEL_COLORS[name]

        for name in names
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(

        names,

        values,

        color=colors,

        width=0.55
    )

    for bar, value in zip(bars, values):

        if not np.isfinite(value):

            plt.annotate(

                "N/A",

                (
                    bar.get_x()
                    + bar.get_width() / 2,
                    0
                ),

                ha="center",

                xytext=(0, 6),

                textcoords="offset points"
            )

            continue

        plt.annotate(

            format(value, number_format),

            (
                bar.get_x()
                + bar.get_width() / 2,

                value
            ),

            ha="center",

            va="bottom" if value >= 0 else "top",

            xytext=(0, 5 if value >= 0 else -5),

            textcoords="offset points",

            fontsize=11,

            fontweight="bold"
        )

    plt.title(title)

    plt.xlabel("Sequence Modelling Algorithm")

    plt.ylabel(ylabel)

    plt.axhline(

        y=0,

        color="#64748b",

        linewidth=0.8
    )

    plt.grid(

        axis="y",

        alpha=0.25
    )

    plt.margins(y=0.20)

    save_graph(filename)


# ==========================================================
# 13. EVALUATION METRIC COMPARISON GRAPHS
# ==========================================================

def plot_evaluation_comparisons(summary):

    plot_metric_comparison(

        summary,

        metric="mae",

        title="Mean Absolute Error Comparison",

        ylabel="MAE (°C)",

        filename="mae_comparison.png"
    )

    plot_metric_comparison(

        summary,

        metric="mse",

        title="Mean Squared Error Comparison",

        ylabel="MSE (°C²)",

        filename="mse_comparison.png"
    )

    plot_metric_comparison(

        summary,

        metric="rmse",

        title="Root Mean Squared Error Comparison",

        ylabel="RMSE (°C)",

        filename="rmse_comparison.png"
    )

    plot_metric_comparison(

        summary,

        metric="r2",

        title="Coefficient of Determination Comparison",

        ylabel="R² Score",

        filename="r2_comparison.png"
    )


# ==========================================================
# 14. TRAINING TIME COMPARISON
# ==========================================================

def plot_training_time_comparison(summary):

    plot_metric_comparison(

        summary,

        metric="training_time",

        title="Model Training Time Comparison",

        ylabel="Training Time (Seconds)",

        filename="training_time_comparison.png",

        number_format=".2f"
    )


# ==========================================================
# 15. PARAMETER COUNT COMPARISON
# ==========================================================

def plot_parameter_comparison(summary):

    plot_metric_comparison(

        summary,

        metric="total_parameters",

        title="Trainable Parameter Comparison",

        ylabel="Number of Parameters",

        filename="parameter_comparison.png",

        number_format=",d"
    )


# ==========================================================
# 16. FINAL TRAINING LOSS COMPARISON
# ==========================================================

def plot_final_loss_comparison(summary):

    plot_metric_comparison(

        summary,

        metric="final_training_loss",

        title="Final Training Loss Comparison",

        ylabel="Normalized MSE Loss",

        filename="final_loss_comparison.png",

        number_format=".6f"
    )


# ==========================================================
# 17. COMBINED TRAINING LOSS GRAPH
# ==========================================================

def plot_training_loss_comparison(all_results):

    plt.figure(figsize=(12, 5))

    for model_name in MODEL_NAMES:

        losses = all_results[
            model_name
        ]["training_losses"]

        epochs = range(

            1,

            len(losses) + 1
        )

        plt.plot(

            epochs,

            losses,

            color=MODEL_COLORS[model_name],

            linewidth=2,

            label=model_name
        )

    plt.title(

        "RNN vs LSTM vs GRU - Training Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Normalized MSE Loss")

    plt.grid(alpha=0.25)

    plt.legend()

    save_graph(

        "training_loss_comparison.png"
    )


# ==========================================================
# 18. EXTRACT DAY-1 TEST PREDICTIONS
# ==========================================================

def extract_day_one_predictions(results):

    records = results["test_predictions"]

    dates = [

        datetime.strptime(

            record["dates"][0],

            "%Y-%m-%d"
        )

        for record in records
    ]

    actual = np.array([

        record["actual"][0]

        for record in records

    ], dtype=np.float64)

    predicted = np.array([

        record["predicted"][0]

        for record in records

    ], dtype=np.float64)

    return dates, actual, predicted


# ==========================================================
# 19. ACTUAL VS PREDICTED COMPARISON
# ==========================================================

def plot_prediction_comparison(all_results):

    dates, actual, _ = (
        extract_day_one_predictions(
            all_results["RNN"]
        )
    )

    plt.figure(figsize=(15, 6))

    plt.plot(

        dates,

        actual,

        color="#111827",

        linewidth=1.5,

        label="Actual Temperature",

        alpha=0.85
    )

    for model_name in MODEL_NAMES:

        model_dates, _, predicted = (
            extract_day_one_predictions(
                all_results[model_name]
            )
        )

        plt.plot(

            model_dates,

            predicted,

            color=MODEL_COLORS[model_name],

            linewidth=1.1,

            alpha=0.85,

            label=f"{model_name} Prediction"
        )

    plt.title(

        "Actual vs Predicted Temperature "
        "- All Models (Day 1 Horizon)"
    )

    plt.xlabel("Date")

    plt.ylabel("Temperature (°C)")

    plt.gca().xaxis.set_major_locator(

        mdates.MonthLocator(interval=3)
    )

    plt.gca().xaxis.set_major_formatter(

        mdates.DateFormatter("%b %Y")
    )

    plt.xticks(rotation=30)

    plt.grid(alpha=0.25)

    plt.legend()

    save_graph(

        "prediction_comparison.png"
    )


# ==========================================================
# 20. PREDICTION ERROR COMPARISON
# ==========================================================

def plot_prediction_error_comparison(all_results):

    plt.figure(figsize=(14, 5))

    for model_name in MODEL_NAMES:

        dates, actual, predicted = (
            extract_day_one_predictions(
                all_results[model_name]
            )
        )

        errors = actual - predicted

        plt.plot(

            dates,

            errors,

            color=MODEL_COLORS[model_name],

            linewidth=1,

            alpha=0.8,

            label=model_name
        )

    plt.axhline(

        y=0,

        color="black",

        linestyle="--",

        linewidth=1
    )

    plt.title(

        "Prediction Error Comparison "
        "(Day 1 Horizon)"
    )

    plt.xlabel("Date")

    plt.ylabel("Actual - Predicted (°C)")

    plt.gca().xaxis.set_major_locator(

        mdates.MonthLocator(interval=3)
    )

    plt.gca().xaxis.set_major_formatter(

        mdates.DateFormatter("%b %Y")
    )

    plt.xticks(rotation=30)

    plt.grid(alpha=0.25)

    plt.legend()

    save_graph(

        "prediction_error_comparison.png"
    )


# ==========================================================
# 21. SEVEN-DAY FORECAST COMPARISON
# ==========================================================

def plot_seven_day_comparison(all_results):

    forecast_dates = [

        datetime.strptime(

            item["date"],

            "%Y-%m-%d"
        )

        for item in all_results["RNN"]["forecast"]
    ]

    markers = {

        "RNN": "o",

        "LSTM": "s",

        "GRU": "^"
    }

    plt.figure(figsize=(11, 6))

    for model_name in MODEL_NAMES:

        forecast = all_results[
            model_name
        ]["forecast"]

        temperatures = [

            item["temperature"]

            for item in forecast
        ]

        plt.plot(

            forecast_dates,

            temperatures,

            color=MODEL_COLORS[model_name],

            marker=markers[model_name],

            markersize=8,

            linewidth=2.2,

            label=model_name
        )

    plt.title(

        "Seven-Day Temperature Forecast Comparison"
    )

    plt.xlabel("Forecast Date")

    plt.ylabel("Predicted Temperature (°C)")

    plt.xticks(forecast_dates)

    plt.gca().xaxis.set_major_formatter(

        mdates.DateFormatter("%d %b")
    )

    plt.grid(alpha=0.25)

    plt.legend()

    plt.margins(y=0.15)

    save_graph(

        "seven_day_comparison.png"
    )


# ==========================================================
# 22. HORIZON-WISE RMSE COMPARISON
# ==========================================================

def plot_horizon_error_comparison(all_results):

    days = np.arange(

        1,

        FORECAST_HORIZON + 1
    )

    width = 0.25

    plt.figure(figsize=(12, 6))

    for index, model_name in enumerate(
        MODEL_NAMES
    ):

        horizon_metrics = all_results[
            model_name
        ]["horizon_metrics"]

        rmse_values = [

            item["rmse"]

            for item in horizon_metrics
        ]

        offset = (

            index - 1

        ) * width

        bars = plt.bar(

            days + offset,

            rmse_values,

            width=width,

            color=MODEL_COLORS[model_name],

            label=model_name
        )

        plt.bar_label(

            bars,

            fmt="%.2f",

            padding=3,

            fontsize=8
        )

    plt.title(

        "RMSE Comparison Across Seven Forecast Horizons"
    )

    plt.xlabel("Forecast Horizon")

    plt.ylabel("RMSE (°C)")

    plt.xticks(

        days,

        [
            f"Day {day}"
            for day in days
        ]
    )

    plt.grid(

        axis="y",

        alpha=0.25
    )

    plt.legend()

    plt.margins(y=0.20)

    save_graph(

        "horizon_error_comparison.png"
    )


# ==========================================================
# 23. PERSISTENCE BASELINE COMPARISON
# ==========================================================

def plot_baseline_comparison(summary):

    names = [

        item["model"]

        for item in summary
    ]

    rmse_values = [

        item["rmse"]

        for item in summary
    ]

    baseline_rmse = summary[0]["baseline_rmse"]

    names.append("Persistence")

    rmse_values.append(baseline_rmse)

    colors = [

        MODEL_COLORS[item["model"]]

        for item in summary
    ]

    colors.append("#64748b")

    plt.figure(figsize=(10, 5))

    bars = plt.bar(

        names,

        rmse_values,

        color=colors,

        width=0.55
    )

    plt.bar_label(

        bars,

        fmt="%.4f",

        padding=5
    )

    plt.title(

        "Model RMSE vs Persistence Baseline"
    )

    plt.xlabel("Forecasting Method")

    plt.ylabel("RMSE (°C)")

    plt.grid(

        axis="y",

        alpha=0.25
    )

    plt.margins(y=0.20)

    save_graph(

        "baseline_comparison.png"
    )


# ==========================================================
# 24. PREPARE SEVEN-DAY COMPARISON TABLE
# ==========================================================

def prepare_forecast_comparison(all_results):

    forecast_comparison = []

    for index in range(FORECAST_HORIZON):

        row = {

            "day": index + 1,

            "date": all_results[
                "RNN"
            ]["forecast"][index]["date"]
        }

        for model_name in MODEL_NAMES:

            row[model_name.lower()] = (

                all_results[model_name]
                ["forecast"][index]
                ["temperature"]
            )

        forecast_comparison.append(row)

    return forecast_comparison


# ==========================================================
# 25. PREPARE HORIZON COMPARISON TABLE
# ==========================================================

def prepare_horizon_comparison(all_results):

    horizon_comparison = []

    for index in range(FORECAST_HORIZON):

        row = {

            "day": index + 1
        }

        for model_name in MODEL_NAMES:

            row[model_name.lower()] = (

                all_results[model_name]
                ["horizon_metrics"][index]
                ["rmse"]
            )

        best_rmse = min(

            row[model_name.lower()]

            for model_name in MODEL_NAMES
        )

        best_models = [

            model_name

            for model_name in MODEL_NAMES

            if row[model_name.lower()] == best_rmse
        ]

        row["best_model"] = best_models[0]

        row["best_models"] = best_models

        horizon_comparison.append(row)

    return horizon_comparison


# ==========================================================
# 26. DISPLAY MODEL COMPARISON TABLE
# ==========================================================

def display_comparison_table(summary):

    print("\n" + "=" * 85)

    print("MODEL PERFORMANCE COMPARISON")

    print("=" * 85)

    print(

        f"{'Model':<10}"

        f"{'MAE':>12}"

        f"{'MSE':>12}"

        f"{'RMSE':>12}"

        f"{'R2':>12}"

        f"{'Time(s)':>12}"

        f"{'Params':>12}"
    )

    print("-" * 85)

    for item in summary:

        r2_text = (

            f"{item['r2']:.4f}"

            if item["r2"] is not None

            else "N/A"
        )

        print(

            f"{item['model']:<10}"

            f"{item['mae']:>12.4f}"

            f"{item['mse']:>12.4f}"

            f"{item['rmse']:>12.4f}"

            f"{r2_text:>12}"

            f"{item['training_time']:>12.2f}"

            f"{item['total_parameters']:>12,d}"
        )

    print("=" * 85)


# ==========================================================
# 27. DISPLAY MODEL RANKING
# ==========================================================

def display_ranking(ranking):

    print("\nMODEL RANKING BASED ON TEST RMSE")

    print("=" * 65)

    for item in ranking:

        print(

            f"Rank {item['rank']} - "

            f"{item['model']} | "

            f"RMSE: {item['rmse']:.4f} °C | "

            f"MAE: {item['mae']:.4f} °C"
        )

    best_rmse = ranking[0]["rmse"]

    winners = [

        item["model"]

        for item in ranking

        if item["rmse"] == best_rmse
    ]

    print("-" * 65)

    print(

        "Best-performing model(s):",

        ", ".join(winners)
    )

    print(

        f"Lowest test RMSE: {best_rmse:.4f} °C"
    )


# ==========================================================
# 28. DISPLAY CATEGORY WINNERS
# ==========================================================

def display_best_models(best_models):

    print("\nBEST MODELS BY CATEGORY")

    print("=" * 65)

    print(

        "Lowest MAE:",

        best_models["best_mae"]
    )

    print(

        "Lowest MSE:",

        best_models["best_mse"]
    )

    print(

        "Lowest RMSE:",

        best_models["best_rmse"]
    )

    print(

        "Highest R2:",

        best_models["best_r2"]
    )

    print(

        "Fastest training:",

        best_models["fastest_training"]
    )

    print(

        "Fewest parameters:",

        best_models["fewest_parameters"]
    )

    print(

        "Lowest training loss:",

        best_models["lowest_training_loss"]
    )


# ==========================================================
# 29. DISPLAY BASELINE COMPARISON
# ==========================================================

def display_baseline_comparison(summary):

    print("\nPERSISTENCE BASELINE COMPARISON")

    print("=" * 65)

    print(

        f"{'Model':<12}"

        f"{'Model RMSE':>15}"

        f"{'Baseline RMSE':>18}"

        f"{'Improvement':>18}"
    )

    print("-" * 65)

    for item in summary:

        improvement = item["baseline_improvement"]

        improvement_text = (

            f"{improvement:.2f}%"

            if improvement is not None

            else "N/A"
        )

        print(

            f"{item['model']:<12}"

            f"{item['rmse']:>15.4f}"

            f"{item['baseline_rmse']:>18.4f}"

            f"{improvement_text:>18}"
        )


# ==========================================================
# 30. DISPLAY SEVEN-DAY FORECAST COMPARISON
# ==========================================================

def display_forecast_comparison(
    forecast_comparison
):

    print("\nSEVEN-DAY TEMPERATURE FORECAST COMPARISON")

    print("=" * 70)

    print(

        f"{'Day':<8}"

        f"{'Date':<18}"

        f"{'RNN (C)':>13}"

        f"{'LSTM (C)':>13}"

        f"{'GRU (C)':>13}"
    )

    print("-" * 70)

    for item in forecast_comparison:

        date = datetime.strptime(

            item["date"],

            "%Y-%m-%d"

        ).strftime("%d-%m-%Y")

        print(

            f"{item['day']:<8}"

            f"{date:<18}"

            f"{item['rnn']:>13.2f}"

            f"{item['lstm']:>13.2f}"

            f"{item['gru']:>13.2f}"
        )


# ==========================================================
# 31. DISPLAY HORIZON COMPARISON
# ==========================================================

def display_horizon_comparison(
    horizon_comparison
):

    print("\nFORECAST HORIZON RMSE COMPARISON")

    print("=" * 75)

    print(

        f"{'Day':<10}"

        f"{'RNN':>12}"

        f"{'LSTM':>12}"

        f"{'GRU':>12}"

        f"{'Best Model':>25}"
    )

    print("-" * 75)

    for item in horizon_comparison:

        winners = ", ".join(item["best_models"])

        print(

            f"{item['day']:<10}"

            f"{item['rnn']:>12.4f}"

            f"{item['lstm']:>12.4f}"

            f"{item['gru']:>12.4f}"

            f"{winners:>25}"
        )


# ==========================================================
# 32. GENERATE ALL COMPARISON GRAPHS
# ==========================================================

def generate_all_graphs(
    all_results,
    summary
):

    print("\nGENERATING COMPARISON GRAPHS")

    print("=" * 65)

    plot_evaluation_comparisons(
        summary
    )

    plot_training_time_comparison(
        summary
    )

    plot_parameter_comparison(
        summary
    )

    plot_final_loss_comparison(
        summary
    )

    plot_training_loss_comparison(
        all_results
    )

    plot_prediction_comparison(
        all_results
    )

    plot_prediction_error_comparison(
        all_results
    )

    plot_seven_day_comparison(
        all_results
    )

    plot_horizon_error_comparison(
        all_results
    )

    plot_baseline_comparison(
        summary
    )


# ==========================================================
# 33. PREPARE GRAPH PATHS FOR FLASK
# ==========================================================

def prepare_graph_paths():

    prefix = "images/sequence/comparison"

    return {

        "mae_comparison":
            f"{prefix}/mae_comparison.png",

        "mse_comparison":
            f"{prefix}/mse_comparison.png",

        "rmse_comparison":
            f"{prefix}/rmse_comparison.png",

        "r2_comparison":
            f"{prefix}/r2_comparison.png",

        "training_time_comparison":
            f"{prefix}/training_time_comparison.png",

        "parameter_comparison":
            f"{prefix}/parameter_comparison.png",

        "final_loss_comparison":
            f"{prefix}/final_loss_comparison.png",

        "training_loss_comparison":
            f"{prefix}/training_loss_comparison.png",

        "prediction_comparison":
            f"{prefix}/prediction_comparison.png",

        "prediction_error_comparison":
            f"{prefix}/prediction_error_comparison.png",

        "seven_day_comparison":
            f"{prefix}/seven_day_comparison.png",

        "horizon_error_comparison":
            f"{prefix}/horizon_error_comparison.png",

        "baseline_comparison":
            f"{prefix}/baseline_comparison.png"
    }


# ==========================================================
# 34. SAVE COMPARISON RESULTS
# ==========================================================

def save_comparison_results(

    all_results,

    summary,

    ranking,

    best_models,

    forecast_comparison,

    horizon_comparison
):

    best_model = ranking[0]

    tied_best_models = [

        item["model"]

        for item in ranking

        if item["rmse"] == best_model["rmse"]
    ]

    reference = all_results["RNN"]

    results = {

        "title": (

            "RNN, LSTM and GRU "
            "Model Comparison"
        ),

        "description": (

            "Comparative analysis of three recurrent "
            "neural network architectures for "
            "seven-day minimum temperature forecasting."
        ),

        "generated_at":

            datetime.now().isoformat(
                timespec="seconds"
            ),

        "total_models": len(MODEL_NAMES),

        "models": MODEL_NAMES,

        "dataset": reference["dataset"],

        "configuration": {

            "sequence_length":

                reference["configuration"]
                ["sequence_length"],

            "forecast_horizon":

                reference["configuration"]
                ["forecast_horizon"],

            "hidden_size":

                reference["configuration"]
                ["hidden_size"],

            "num_layers":

                reference["configuration"]
                ["num_layers"],

            "epochs":

                reference["configuration"]
                ["epochs"],

            "batch_size":

                reference["configuration"]
                ["batch_size"],

            "learning_rate":

                reference["configuration"]
                ["learning_rate"],

            "optimizer":

                reference["configuration"]
                ["optimizer"],

            "loss_function":

                reference["configuration"]
                ["loss_function"],

            "normalization":

                reference["configuration"]
                ["normalization"],

            "train_ratio":

                reference["configuration"]
                ["train_ratio"],

            "test_ratio":

                reference["configuration"]
                ["test_ratio"],

            "device":

                reference["configuration"]
                ["device"]
        },

        "evaluation_method": (

            "Rolling-origin test evaluation using "
            "direct seven-day forecasts. Overall metrics "
            "are calculated across all test windows "
            "and seven forecast horizons."
        ),

        "ranking_criterion":

            "Lowest overall test RMSE",

        "model_summary": summary,

        "ranking": ranking,

        "best_model": best_model,

        "tied_best_models": tied_best_models,

        "best_models_by_category": best_models,

        "baseline_metrics":

            reference["baseline_metrics"],

        "forecast_comparison":

            forecast_comparison,

        "horizon_comparison":

            horizon_comparison,

        "graphs":

            prepare_graph_paths()
    }

    output_path = (

        COMPARISON_DIR

        / "comparison_results.json"
    )

    with open(

        output_path,

        mode="w",

        encoding="utf-8"

    ) as file:

        json.dump(

            results,

            file,

            indent=4,

            allow_nan=False
        )

    return output_path


# ==========================================================
# 35. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 75)

    print(

        "RNN, LSTM AND GRU - MODEL COMPARISON"
    )

    print("=" * 75)

    # ------------------------------------------------------
    # Load saved model results
    # ------------------------------------------------------

    print("\nLOADING MODEL RESULTS")

    print("-" * 65)

    all_results = load_all_results()

    # ------------------------------------------------------
    # Validate results
    # ------------------------------------------------------

    validate_results(all_results)

    # ------------------------------------------------------
    # Prepare comparison summary
    # ------------------------------------------------------

    summary = prepare_model_summary(
        all_results
    )

    # ------------------------------------------------------
    # Rank models
    # ------------------------------------------------------

    ranking = rank_models(
        summary
    )

    # ------------------------------------------------------
    # Identify category winners
    # ------------------------------------------------------

    best_models = identify_best_models(
        summary
    )

    # ------------------------------------------------------
    # Prepare forecast comparison
    # ------------------------------------------------------

    forecast_comparison = (
        prepare_forecast_comparison(
            all_results
        )
    )

    # ------------------------------------------------------
    # Prepare horizon comparison
    # ------------------------------------------------------

    horizon_comparison = (
        prepare_horizon_comparison(
            all_results
        )
    )

    # ------------------------------------------------------
    # Display comparison results
    # ------------------------------------------------------

    display_comparison_table(
        summary
    )

    display_ranking(
        ranking
    )

    display_best_models(
        best_models
    )

    display_baseline_comparison(
        summary
    )

    display_forecast_comparison(
        forecast_comparison
    )

    display_horizon_comparison(
        horizon_comparison
    )

    # ------------------------------------------------------
    # Generate comparison graphs
    # ------------------------------------------------------

    generate_all_graphs(

        all_results,

        summary
    )

    # ------------------------------------------------------
    # Save comparison JSON
    # ------------------------------------------------------

    output_path = save_comparison_results(

        all_results,

        summary,

        ranking,

        best_models,

        forecast_comparison,

        horizon_comparison
    )

    # ------------------------------------------------------
    # Final execution summary
    # ------------------------------------------------------

    print("\n" + "=" * 75)

    print(

        "MODEL COMPARISON COMPLETED SUCCESSFULLY"
    )

    print("=" * 75)

    print(

        "Models compared:",

        len(MODEL_NAMES)
    )

    print(

        "Lowest-RMSE model:",

        ranking[0]["model"]
    )

    print(

        f"Best RMSE: "

        f"{ranking[0]['rmse']:.4f} °C"
    )

    print(

        "Comparison graphs generated:",

        len(prepare_graph_paths())
    )

    print(

        "Comparison results saved:",

        output_path
    )

    print(

        "Comparison graphs saved:",

        IMAGE_DIR
    )

    print("=" * 75)


# ==========================================================
# 36. EXECUTE PROGRAM
# ==========================================================

if __name__ == "__main__":

    main()
