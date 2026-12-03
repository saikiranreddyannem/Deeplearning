
import contextlib
import io
import runpy
from pathlib import Path

import matplotlib

# Select a non-interactive backend before importing pyplot.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ==========================================================
# 1. FORMAT MODEL PARAMETERS
# ==========================================================

def format_parameter(value):

    if isinstance(value, np.ndarray):
        return np.array2string(
            value,
            precision=6,
            suppress_small=True
        )

    return str(value)


# ==========================================================
# 2. EXECUTE ORIGINAL PYTHON PROGRAM
# ==========================================================

def run_model(script_path, plot_path, model_type):

    script_path = Path(script_path).resolve()
    plot_path = Path(plot_path).resolve()

    if not script_path.is_file():
        raise FileNotFoundError(
            f"Python program not found: {script_path}"
        )

    plot_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_buffer = io.StringIO()

    # Remove figures from previous executions.
    plt.close("all")

    # Prevent the original program from opening a GUI window.
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None

    try:

        # Execute the original Python file.
        with contextlib.redirect_stdout(output_buffer):

            namespace = runpy.run_path(
                str(script_path),
                run_name="__main__"
            )

        # --------------------------------------------------
        # SAVE MATPLOTLIB FIGURES
        # --------------------------------------------------

        figures = plt.get_fignums()

        if not figures:
            raise RuntimeError(
                "The Python program did not generate a Matplotlib figure."
            )

        # Save the most recently created figure.
        figure = plt.figure(figures[-1])

        figure.savefig(
            str(plot_path),
            dpi=150,
            bbox_inches="tight"
        )

        print(f"Graph saved successfully: {plot_path}")

    finally:

        plt.show = original_show
        plt.close("all")


    # ======================================================
    # 3. EXTRACT DATASET AND PREDICTIONS
    # ======================================================

    X = np.asarray(namespace["X"])

    if model_type == "perceptron":

        expected_values = np.asarray(
            namespace["target"]
        ).flatten()

        predictions = np.asarray(
            namespace["predictions"]
        ).flatten()

        parameters = {
            "Weights": format_parameter(
                namespace["weights"]
            ),

            "Bias": format_parameter(
                namespace["bias"]
            )
        }

        probabilities = None

        epochs_completed = int(namespace["epoch"]) + 1

    elif model_type == "mlp":

        expected_values = np.asarray(
            namespace["Y"]
        ).flatten()

        probabilities = namespace.get(
            "probabilities",
            namespace.get("predicted_probabilities")
        )

        if probabilities is None:
            raise ValueError(
                "Could not extract MLP probabilities."
            )

        probabilities = np.asarray(
            probabilities
        ).flatten()

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        parameters = {
            "Input-to-Hidden Weights (W1)": format_parameter(
                namespace["W1"]
            ),

            "Hidden Layer Bias (b1)": format_parameter(
                namespace["b1"]
            ),

            "Hidden-to-Output Weights (W2)": format_parameter(
                namespace["W2"]
            ),

            "Output Layer Bias (b2)": format_parameter(
                namespace["b2"]
            )
        }

        epochs_completed = int(namespace["epoch"])

    else:

        raise ValueError(
            f"Unsupported model type: {model_type}"
        )


    # ======================================================
    # 4. CALCULATE ACCURACY
    # ======================================================

    predictions = np.asarray(
        predictions
    ).flatten().astype(int)

    expected_values = expected_values.astype(int)

    if len(predictions) != len(expected_values):
        raise ValueError(
            "Prediction count does not match target count."
        )

    correct_predictions = int(
        np.sum(predictions == expected_values)
    )

    total_predictions = len(expected_values)

    accuracy = (
        correct_predictions / total_predictions
    ) * 100


    # ======================================================
    # 5. CREATE TRUTH TABLE
    # ======================================================

    rows = []

    for index in range(total_predictions):

        probability = None

        if probabilities is not None:
            probability = float(
                probabilities[index]
            )

        rows.append({

            "input_a": int(X[index][0]),

            "input_b": int(X[index][1]),

            "expected": int(expected_values[index]),

            "predicted": int(predictions[index]),

            "probability": probability,

            "correct": bool(
                predictions[index] == expected_values[index]
            )

        })


    # ======================================================
    # 6. RETURN RESULTS TO FLASK
    # ======================================================

    return {

        "accuracy": float(accuracy),

        "correct_predictions": correct_predictions,

        "total_predictions": total_predictions,

        "epochs_completed": epochs_completed,

        "rows": rows,

        "parameters": parameters,

        "training_output": output_buffer.getvalue(),

        "plot_available": plot_path.is_file(),

        "plot_filename": plot_path.name

    }
