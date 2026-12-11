
import json

from pathlib import Path
from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    abort,
    url_for
)

from model_runner import run_model


# ==========================================================
# 1. FLASK APPLICATION CONFIGURATION
# ==========================================================

app = Flask(__name__)

# Current web application directory:
# DeepLearning-Repository/Deeplearning/DeepLearning_Web/

WEB_DIR = Path(__file__).resolve().parent

# Original Deep Learning programs directory:
# DeepLearning-Repository/Deeplearning/

PROGRAM_DIR = WEB_DIR.parent

# Directory for generated decision-boundary images.

IMAGES_DIR = Path(app.static_folder) / "images"

IMAGES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 2. SEQUENCE MODELLING PATH CONFIGURATION
# ==========================================================

SEQUENCE_DIR = (
    PROGRAM_DIR / "Sequence_Modelling"
)

SEQUENCE_RESULTS_DIR = (
    SEQUENCE_DIR / "results"
)

SEQUENCE_MODELS_DIR = (
    SEQUENCE_DIR / "models"
)

SEQUENCE_IMAGES_DIR = (
    IMAGES_DIR / "sequence"
)

COMPARISON_RESULTS_PATH = (
    SEQUENCE_RESULTS_DIR
    / "comparison"
    / "comparison_results.json"
)


# ==========================================================
# 3. EXISTING DEEP LEARNING PROGRAM DETAILS
# ==========================================================

PROGRAMS = {

    # ------------------------------------------------------
    # PROGRAM 1: PERCEPTRON OR
    # ------------------------------------------------------

    "perceptron_or": {

        "name": "Perceptron OR Gate",

        "category": "Perceptron",

        "folder": "Perceptron",

        "file": "perceptron_or.py",

        "architecture": "2 Inputs → 1 Output",

        "activation": "Binary Step Function",

        "description": (
            "Implementation of the OR logic gate using "
            "a single-layer perceptron."
        ),

        "difficulty": "Beginner",

        "objective": (
            "To implement a single-layer perceptron "
            "that learns the OR logical operation "
            "using the perceptron learning rule."
        ),

        "inputs": 2,

        "hidden_neurons": 0,

        "output_neurons": 1,

        "learning_rate": 0.1,

        "max_epochs": 20,

        "learning_method": "Perceptron Learning Rule",

        "loss_function": "Classification Error",

        "truth_table": [
            (0, 0, 0),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 1)
        ],

        "concept": (
            "The OR gate produces an output of 1 when "
            "at least one input is 1. It produces 0 "
            "only when both inputs are 0."
        )
    },


    # ------------------------------------------------------
    # PROGRAM 2: PERCEPTRON AND
    # ------------------------------------------------------

    "perceptron_and": {

        "name": "Perceptron AND Gate",

        "category": "Perceptron",

        "folder": "Perceptron",

        "file": "perceptron_and.py",

        "architecture": "2 Inputs → 1 Output",

        "activation": "Binary Step Function",

        "description": (
            "Implementation of the AND logic gate using "
            "a single-layer perceptron."
        ),

        "difficulty": "Beginner",

        "objective": (
            "To implement a single-layer perceptron "
            "that learns the AND logical operation "
            "using the perceptron learning rule."
        ),

        "inputs": 2,

        "hidden_neurons": 0,

        "output_neurons": 1,

        "learning_rate": 0.1,

        "max_epochs": 20,

        "learning_method": "Perceptron Learning Rule",

        "loss_function": "Classification Error",

        "truth_table": [
            (0, 0, 0),
            (0, 1, 0),
            (1, 0, 0),
            (1, 1, 1)
        ],

        "concept": (
            "The AND gate produces an output of 1 "
            "only when both inputs are 1. "
            "Otherwise, the output is 0."
        )
    },


    # ------------------------------------------------------
    # PROGRAM 3: MLP OR
    # ------------------------------------------------------

    "mlp_or": {

        "name": "Multilayer Perceptron OR Gate",

        "category": "Multilayer Perceptron",

        "folder": "Multilayer_Perceptron",

        "file": "mlp_or.py",

        "architecture": "2 → 2 → 1",

        "activation": "Sigmoid",

        "description": (
            "Implementation of the OR logic gate using "
            "a multilayer perceptron with backpropagation."
        ),

        "difficulty": "Intermediate",

        "objective": (
            "To implement a multilayer perceptron "
            "using forward propagation and "
            "backpropagation to learn the OR operation."
        ),

        "inputs": 2,

        "hidden_neurons": 2,

        "output_neurons": 1,

        "learning_rate": 1.0,

        "max_epochs": 20000,

        "learning_method": (
            "Backpropagation with Gradient Descent"
        ),

        "loss_function": "Binary Cross-Entropy",

        "truth_table": [
            (0, 0, 0),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 1)
        ],

        "concept": (
            "The multilayer perceptron uses a hidden "
            "layer and sigmoid activation functions "
            "to learn the OR logical operation."
        )
    },


    # ------------------------------------------------------
    # PROGRAM 4: MLP AND
    # ------------------------------------------------------

    "mlp_and": {

        "name": "Multilayer Perceptron AND Gate",

        "category": "Multilayer Perceptron",

        "folder": "Multilayer_Perceptron",

        "file": "mlp_and.py",

        "architecture": "2 → 2 → 1",

        "activation": "Sigmoid",

        "description": (
            "Implementation of the AND logic gate using "
            "a multilayer perceptron and backpropagation."
        ),

        "difficulty": "Intermediate",

        "objective": (
            "To implement a multilayer perceptron "
            "that learns the AND operation through "
            "forward propagation and backpropagation."
        ),

        "inputs": 2,

        "hidden_neurons": 2,

        "output_neurons": 1,

        "learning_rate": 1.0,

        "max_epochs": 20000,

        "learning_method": (
            "Backpropagation with Gradient Descent"
        ),

        "loss_function": "Binary Cross-Entropy",

        "truth_table": [
            (0, 0, 0),
            (0, 1, 0),
            (1, 0, 0),
            (1, 1, 1)
        ],

        "concept": (
            "The multilayer perceptron learns the AND "
            "logical operation by updating its weights "
            "and biases using backpropagation."
        )
    },


    # ------------------------------------------------------
    # PROGRAM 5: MLP XOR
    # ------------------------------------------------------

    "mlp_xor": {

        "name": "Multilayer Perceptron XOR Gate",

        "category": "Multilayer Perceptron",

        "folder": "Multilayer_Perceptron",

        "file": "mlp_xor.py",

        "architecture": "2 → 3 → 1",

        "activation": "Sigmoid",

        "description": (
            "Implementation of the XOR logic gate using "
            "a multilayer perceptron with three hidden neurons."
        ),

        "difficulty": "Advanced",

        "objective": (
            "To implement a multilayer perceptron "
            "that learns the XOR operation using "
            "a hidden layer and backpropagation."
        ),

        "inputs": 2,

        "hidden_neurons": 3,

        "output_neurons": 1,

        "learning_rate": 1.0,

        "max_epochs": 20000,

        "learning_method": (
            "Backpropagation with Gradient Descent"
        ),

        "loss_function": "Binary Cross-Entropy",

        "truth_table": [
            (0, 0, 0),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0)
        ],

        "concept": (
            "XOR is not linearly separable. "
            "A hidden layer allows the multilayer "
            "perceptron to learn its nonlinear "
            "decision boundary."
        )
    }

}


# ==========================================================
# 4. SEQUENCE MODELLING PROGRAM DETAILS
# ==========================================================

SEQUENCE_MODELS = {

    # ------------------------------------------------------
    # PROGRAM 6: RECURRENT NEURAL NETWORK
    # ------------------------------------------------------

    "rnn": {

        "name": "Recurrent Neural Network",

        "short_name": "RNN",

        "category": "Sequence Modelling",

        "folder": "Sequence_Modelling",

        "file": "rnn.py",

        "color": "#2563eb",

        "difficulty": "Intermediate",

        "description": (
            "A Recurrent Neural Network processes "
            "sequential data by maintaining a hidden "
            "state that captures information from "
            "previous time steps."
        ),

        "objective": (
            "Predict the minimum temperatures for "
            "the next seven days using the previous "
            "30 days of temperature observations."
        ),

        "architecture": (
            "Input Sequence → RNN Layer → "
            "Final Hidden State → Fully Connected "
            "Layer → Seven-Day Forecast"
        ),

        "activation": "Tanh",

        "gates": "None",

        "hidden_state": "Yes",

        "cell_state": "No",

        "learning_method": (
            "Backpropagation Through Time"
        ),

        "concept": (
            "RNN processes one time step at a time "
            "and passes its hidden state to the "
            "next time step. The final hidden state "
            "is used to predict seven future "
            "temperature values simultaneously."
        ),

        "advantages": [

            "Simple recurrent architecture",

            "Fewer trainable parameters",

            "Suitable for sequential data",

            "Lower architectural complexity"
        ],

        "limitations": [

            "Vanishing gradient problem",

            "Exploding gradient problem",

            "Limited long-term memory",

            "Sequential computation"
        ],

        "applications": [

            "Temperature forecasting",

            "Time-series prediction",

            "Text prediction",

            "Sequential pattern recognition"
        ],

        "architecture_layers": [

            {
                "name": "Input Layer",
                "shape": "(Batch, 30, 1)",
                "description": (
                    "Previous 30 days of temperature"
                )
            },

            {
                "name": "RNN Layer",
                "shape": "(Batch, 30, 32)",
                "description": (
                    "32 recurrent hidden units"
                )
            },

            {
                "name": "Final Hidden State",
                "shape": "(Batch, 32)",
                "description": (
                    "Extract final time-step features"
                )
            },

            {
                "name": "Fully Connected Layer",
                "shape": "(Batch, 7)",
                "description": (
                    "Generate seven temperature values"
                )
            }
        ]
    },


    # ------------------------------------------------------
    # PROGRAM 7: LONG SHORT-TERM MEMORY
    # ------------------------------------------------------

    "lstm": {

        "name": "Long Short-Term Memory",

        "short_name": "LSTM",

        "category": "Sequence Modelling",

        "folder": "Sequence_Modelling",

        "file": "lstm.py",

        "color": "#16a34a",

        "difficulty": "Advanced",

        "description": (
            "Long Short-Term Memory is a recurrent "
            "neural network architecture that uses "
            "gates and a cell state to retain "
            "important information across time steps."
        ),

        "objective": (
            "Predict the minimum temperatures for "
            "the next seven days while learning "
            "temporal dependencies from the previous "
            "30 days of observations."
        ),

        "architecture": (
            "Input Sequence → LSTM Layer → "
            "Final Hidden State → Fully Connected "
            "Layer → Seven-Day Forecast"
        ),

        "activation": "Sigmoid and Tanh",

        "gates": "Forget, Input and Output Gates",

        "hidden_state": "Yes",

        "cell_state": "Yes",

        "learning_method": (
            "Backpropagation Through Time"
        ),

        "concept": (
            "LSTM uses a forget gate to discard "
            "unnecessary information, an input gate "
            "to store relevant information and an "
            "output gate to determine the hidden "
            "state. Its cell state helps preserve "
            "information over longer sequences."
        ),

        "advantages": [

            "Improved long-term dependency learning",

            "Mitigates vanishing gradients",

            "Selective information retention",

            "Suitable for complex sequential patterns"
        ],

        "limitations": [

            "Higher parameter count",

            "Greater computational complexity",

            "Potentially longer training time",

            "Sequential computation"
        ],

        "applications": [

            "Weather forecasting",

            "Equipment failure prediction",

            "Speech recognition",

            "Language modelling"
        ],

        "architecture_layers": [

            {
                "name": "Input Layer",
                "shape": "(Batch, 30, 1)",
                "description": (
                    "Previous 30 days of temperature"
                )
            },

            {
                "name": "LSTM Layer",
                "shape": "(Batch, 30, 32)",
                "description": (
                    "32 gated recurrent hidden units"
                )
            },

            {
                "name": "Final Hidden State",
                "shape": "(Batch, 32)",
                "description": (
                    "Extract learned temporal features"
                )
            },

            {
                "name": "Fully Connected Layer",
                "shape": "(Batch, 7)",
                "description": (
                    "Generate seven temperature values"
                )
            }
        ]
    },


    # ------------------------------------------------------
    # PROGRAM 8: GATED RECURRENT UNIT
    # ------------------------------------------------------

    "gru": {

        "name": "Gated Recurrent Unit",

        "short_name": "GRU",

        "category": "Sequence Modelling",

        "folder": "Sequence_Modelling",

        "file": "gru.py",

        "color": "#7c3aed",

        "difficulty": "Advanced",

        "description": (
            "A Gated Recurrent Unit is a recurrent "
            "neural network architecture that uses "
            "reset and update gates to control "
            "information retention without maintaining "
            "a separate cell state."
        ),

        "objective": (
            "Predict the minimum temperatures for "
            "the next seven days using a simplified "
            "gated recurrent architecture."
        ),

        "architecture": (
            "Input Sequence → GRU Layer → "
            "Final Hidden State → Fully Connected "
            "Layer → Seven-Day Forecast"
        ),

        "activation": "Sigmoid and Tanh",

        "gates": "Reset and Update Gates",

        "hidden_state": "Yes",

        "cell_state": "No",

        "learning_method": (
            "Backpropagation Through Time"
        ),

        "concept": (
            "GRU uses a reset gate to control "
            "the influence of previous information "
            "and an update gate to balance retained "
            "information with newly learned features. "
            "It combines memory and hidden-state "
            "operations into a single hidden state."
        ),

        "advantages": [

            "Fewer parameters than LSTM",

            "Improved information retention over RNN",

            "Simplified gating mechanism",

            "Suitable for time-series forecasting"
        ],

        "limitations": [

            "More complex than vanilla RNN",

            "No separate cell state",

            "Performance depends on the dataset",

            "Sequential computation"
        ],

        "applications": [

            "Temperature forecasting",

            "Traffic prediction",

            "Energy consumption forecasting",

            "Natural language processing"
        ],

        "architecture_layers": [

            {
                "name": "Input Layer",
                "shape": "(Batch, 30, 1)",
                "description": (
                    "Previous 30 days of temperature"
                )
            },

            {
                "name": "GRU Layer",
                "shape": "(Batch, 30, 32)",
                "description": (
                    "32 gated recurrent hidden units"
                )
            },

            {
                "name": "Final Hidden State",
                "shape": "(Batch, 32)",
                "description": (
                    "Extract learned temporal features"
                )
            },

            {
                "name": "Fully Connected Layer",
                "shape": "(Batch, 7)",
                "description": (
                    "Generate seven temperature values"
                )
            }
        ]
    }

}


# ==========================================================
# 5. JSON FILE LOADING
# ==========================================================

def load_json_file(file_path):

    file_path = Path(file_path)

    if not file_path.is_file():

        return None

    with open(
        file_path,
        mode="r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):

        raise ValueError(
            f"Invalid JSON result structure: {file_path}"
        )

    return data


# ==========================================================
# 6. LOAD INDIVIDUAL SEQUENCE MODEL RESULTS
# ==========================================================

def load_sequence_results(model_id):

    if model_id not in SEQUENCE_MODELS:

        return None

    result_path = (
        SEQUENCE_RESULTS_DIR
        / model_id
        / "results.json"
    )

    return load_json_file(
        result_path
    )


# ==========================================================
# 7. LOAD MODEL COMPARISON RESULTS
# ==========================================================

def load_comparison_results():

    return load_json_file(
        COMPARISON_RESULTS_PATH
    )


# ==========================================================
# 8. JINJA TEMPLATE FILTER - DATE FORMATTING
# ==========================================================

@app.template_filter("format_date")
def format_date(value):

    if not value:

        return "N/A"

    try:

        return datetime.strptime(

            str(value),

            "%Y-%m-%d"

        ).strftime("%d-%m-%Y")

    except (
        ValueError,
        TypeError
    ):

        return str(value)


# ==========================================================
# 9. JINJA TEMPLATE FILTER - NUMBER FORMATTING
# ==========================================================

@app.template_filter("format_number")
def format_number(value, decimals=4):

    if value is None:

        return "N/A"

    try:

        return f"{float(value):.{int(decimals)}f}"

    except (
        ValueError,
        TypeError
    ):

        return "N/A"


# ==========================================================
# 10. JINJA TEMPLATE FILTER - DURATION FORMATTING
# ==========================================================

@app.template_filter("format_duration")
def format_duration(seconds):

    if seconds is None:

        return "N/A"

    try:

        seconds = float(seconds)

        if seconds < 60:

            return f"{seconds:.2f} seconds"

        minutes, remaining_seconds = divmod(
            seconds,
            60
        )

        if minutes < 60:

            return (
                f"{int(minutes)} min "
                f"{remaining_seconds:.2f} sec"
            )

        hours, remaining_minutes = divmod(
            minutes,
            60
        )

        return (
            f"{int(hours)} hr "
            f"{int(remaining_minutes)} min "
            f"{remaining_seconds:.2f} sec"
        )

    except (
        ValueError,
        TypeError,
        OverflowError
    ):

        return "N/A"


# ==========================================================
# 11. JINJA TEMPLATE FILTER - INTEGER FORMATTING
# ==========================================================

@app.template_filter("format_integer")
def format_integer(value):

    if value is None:

        return "N/A"

    try:

        return f"{int(value):,}"

    except (
        ValueError,
        TypeError,
        OverflowError
    ):

        return "N/A"


# ==========================================================
# 12. PREPARE GENERATED GRAPH INFORMATION
# ==========================================================

def prepare_graphs(graph_paths):

    graphs = {}

    static_directory = Path(
        app.static_folder
    ).resolve()

    for graph_name, relative_path in graph_paths.items():

        graph_path = (
            static_directory
            / relative_path
        ).resolve()

        # Only allow graph files inside the static directory.

        if not graph_path.is_relative_to(
            static_directory
        ):

            app.logger.warning(
                "Invalid graph path: %s",
                relative_path
            )

            continue

        graphs[graph_name] = {

            "name": graph_name,

            "title": (
                graph_name
                .replace("_", " ")
                .title()
            ),

            "path": relative_path,

            "exists": graph_path.is_file()
        }

    return graphs


# ==========================================================
# 13. GET SEQUENCE MODEL AVAILABILITY
# ==========================================================

def get_sequence_model_status():

    model_status = []

    for model_id, model_info in SEQUENCE_MODELS.items():

        result_path = (
            SEQUENCE_RESULTS_DIR
            / model_id
            / "results.json"
        )

        checkpoint_path = (
            SEQUENCE_MODELS_DIR
            / f"{model_id}.pth"
        )

        script_path = (
            SEQUENCE_DIR
            / model_info["file"]
        )

        model_status.append({

            "id": model_id,

            "name": model_info["name"],

            "short_name": model_info["short_name"],

            "color": model_info["color"],

            "script_available":
                script_path.is_file(),

            "results_available":
                result_path.is_file(),

            "model_available":
                checkpoint_path.is_file()
        })

    return model_status


# ==========================================================
# 14. GLOBAL TEMPLATE CONTEXT
# ==========================================================

@app.context_processor
def inject_sequence_navigation():

    return {

        "sequence_navigation":
            SEQUENCE_MODELS,

        "sequence_model_status":
            get_sequence_model_status(),

        "sequence_comparison_available":
            COMPARISON_RESULTS_PATH.is_file(),

        "total_sequence_models":
            len(SEQUENCE_MODELS)
    }


# ==========================================================
# 15. DASHBOARD ROUTE
# ==========================================================

@app.route("/")
def home():

    # ------------------------------------------------------
    # Count existing classification programs
    # ------------------------------------------------------

    perceptron_count = sum(

        1

        for program in PROGRAMS.values()

        if program["category"] == "Perceptron"
    )

    mlp_count = sum(

        1

        for program in PROGRAMS.values()

        if program["category"] == "Multilayer Perceptron"
    )

    # ------------------------------------------------------
    # Count sequence modelling programs
    # ------------------------------------------------------

    sequence_count = len(
        SEQUENCE_MODELS
    )

    sequence_status = (
        get_sequence_model_status()
    )

    trained_sequence_count = sum(

        1

        for model in sequence_status

        if (
            model["results_available"]
            and model["model_available"]
        )
    )

    # ------------------------------------------------------
    # Load model comparison results
    # ------------------------------------------------------

    try:

        comparison_results = (
            load_comparison_results()
        )

    except (
        OSError,
        ValueError
    ):

        app.logger.exception(
            "Unable to load comparison results"
        )

        comparison_results = None

    # ------------------------------------------------------
    # Identify the best sequence model
    # ------------------------------------------------------

    best_sequence_model = (

        comparison_results.get(
            "best_model"
        )

        if comparison_results

        else None
    )

    # ------------------------------------------------------
    # Render dashboard
    # ------------------------------------------------------

    return render_template(

        "index.html",

        total_programs=(
            len(PROGRAMS)
            + sequence_count
        ),

        classification_programs=len(
            PROGRAMS
        ),

        perceptron_count=perceptron_count,

        mlp_count=mlp_count,

        sequence_count=sequence_count,

        trained_sequence_count=trained_sequence_count,

        sequence_status=sequence_status,

        best_sequence_model=best_sequence_model,

        comparison_available=(
            comparison_results is not None
        )
    )


# ==========================================================
# 16. PROGRAM LISTING ROUTE
# ==========================================================

@app.route("/programs")
def programs():

    # ------------------------------------------------------
    # Separate perceptron programs
    # ------------------------------------------------------

    perceptron_programs = {

        program_id: program

        for program_id, program in PROGRAMS.items()

        if program["category"] == "Perceptron"
    }

    # ------------------------------------------------------
    # Separate multilayer perceptron programs
    # ------------------------------------------------------

    mlp_programs = {

        program_id: program

        for program_id, program in PROGRAMS.items()

        if program["category"] == "Multilayer Perceptron"
    }

    # ------------------------------------------------------
    # Render all programs page
    # ------------------------------------------------------

    return render_template(

        "programs.html",

        perceptron_programs=perceptron_programs,

        mlp_programs=mlp_programs,

        sequence_programs=SEQUENCE_MODELS,

        total_programs=(
            len(PROGRAMS)
            + len(SEQUENCE_MODELS)
        )
    )


# ==========================================================
# 17. INDIVIDUAL CLASSIFICATION PROGRAM DETAILS ROUTE
# ==========================================================

@app.route("/program/<program_id>")
def program_detail(program_id):

    program = PROGRAMS.get(
        program_id
    )

    # Return 404 if the program does not exist.

    if program is None:

        abort(404)

    return render_template(

        "program_details.html",

        program=program,

        program_id=program_id
    )


# ==========================================================
# 18. EXECUTE SELECTED CLASSIFICATION PROGRAM
# ==========================================================

@app.route(
    "/run/<program_id>",
    methods=["POST"]
)
def run_program(program_id):

    # ------------------------------------------------------
    # STEP 1: Find the selected program
    # ------------------------------------------------------

    program = PROGRAMS.get(
        program_id
    )

    if program is None:

        abort(404)

    # ------------------------------------------------------
    # STEP 2: Locate the original Python program
    # ------------------------------------------------------

    script_path = (

        PROGRAM_DIR

        / program["folder"]

        / program["file"]
    )

    # ------------------------------------------------------
    # STEP 3: Validate the Python program path
    # ------------------------------------------------------

    if not script_path.is_file():

        error_message = (
            f"Python program not found: {script_path}"
        )

        app.logger.error(
            error_message
        )

        return render_template(

            "results.html",

            program=program,

            program_id=program_id,

            result=None,

            error=error_message
        )

    # ------------------------------------------------------
    # STEP 4: Define graph output location
    # ------------------------------------------------------

    IMAGES_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    plot_path = (

        IMAGES_DIR

        / f"{program_id}_decision_boundary.png"
    )

    # ------------------------------------------------------
    # STEP 5: Identify the model type
    # ------------------------------------------------------

    if program["category"] == "Perceptron":

        model_type = "perceptron"

    else:

        model_type = "mlp"

    # ------------------------------------------------------
    # STEP 6: Execute the selected model
    # ------------------------------------------------------

    try:

        app.logger.info(

            "Executing program: %s",

            script_path
        )

        result = run_model(

            script_path=script_path,

            plot_path=plot_path,

            model_type=model_type
        )

        # --------------------------------------------------
        # STEP 7: Verify graph generation
        # --------------------------------------------------

        result["plot_available"] = (
            plot_path.is_file()
        )

        # --------------------------------------------------
        # STEP 8: Display execution results
        # --------------------------------------------------

        return render_template(

            "results.html",

            program=program,

            program_id=program_id,

            result=result,

            error=None
        )

    except Exception as error:

        # Handle errors without crashing the Flask server.

        app.logger.exception(

            "Error while executing %s",

            program_id
        )

        return render_template(

            "results.html",

            program=program,

            program_id=program_id,

            result=None,

            error=str(error)
        )


# ==========================================================
# 19. PREPARE TRAINING HISTORY
# ==========================================================

def prepare_training_history(training_losses):

    training_history = [

        {

            "epoch": index + 1,

            "loss": loss
        }

        for index, loss in enumerate(
            training_losses
        )
    ]

    return training_history


# ==========================================================
# 20. PREPARE SEVEN-DAY FORECAST STATISTICS
# ==========================================================

def prepare_forecast_statistics(forecast):

    if not forecast:

        return None

    temperatures = [

        item["temperature"]

        for item in forecast
    ]

    minimum_item = min(

        forecast,

        key=lambda item: item["temperature"]
    )

    maximum_item = max(

        forecast,

        key=lambda item: item["temperature"]
    )

    return {

        "minimum": min(
            temperatures
        ),

        "maximum": max(
            temperatures
        ),

        "average": (

            sum(temperatures)

            / len(temperatures)
        ),

        "minimum_date":
            minimum_item["date"],

        "maximum_date":
            maximum_item["date"],

        "start_date":
            forecast[0]["date"],

        "end_date":
            forecast[-1]["date"],

        "total_days":
            len(forecast)
    }


# ==========================================================
# 21. CALCULATE PERSISTENCE BASELINE IMPROVEMENT
# ==========================================================

def calculate_baseline_improvement(
    metrics,
    baseline_metrics
):

    baseline_rmse = baseline_metrics.get(
        "rmse"
    )

    model_rmse = metrics.get(
        "rmse"
    )

    if (

        baseline_rmse is not None

        and model_rmse is not None

        and baseline_rmse > 0
    ):

        improvement = (

            (baseline_rmse - model_rmse)

            / baseline_rmse

        ) * 100

        return improvement

    return None


# ==========================================================
# 22. PREPARE RECENT TEST PREDICTIONS
# ==========================================================

def prepare_recent_predictions(
    test_predictions,
    limit=10
):

    recent_predictions = []

    for item in test_predictions[-limit:]:

        if (

            item.get("dates")

            and item.get("actual")

            and item.get("predicted")
        ):

            actual = item["actual"][0]

            predicted = item["predicted"][0]

            error = actual - predicted

            recent_predictions.append({

                "date": item["dates"][0],

                "actual": actual,

                "predicted": predicted,

                "error": error,

                "absolute_error": abs(error)
            })

    return recent_predictions


# ==========================================================
# 23. INDIVIDUAL SEQUENCE MODELLING MODEL ROUTE
# ==========================================================

@app.route("/sequence/<model_id>")
def sequence_model(model_id):

    # ------------------------------------------------------
    # STEP 1: Validate selected model
    # ------------------------------------------------------

    model_id = model_id.lower()

    if model_id not in SEQUENCE_MODELS:

        abort(404)

    model_info = SEQUENCE_MODELS[
        model_id
    ]

    # ------------------------------------------------------
    # STEP 2: Load saved model results
    # ------------------------------------------------------

    try:

        results = load_sequence_results(
            model_id
        )

    except (
        OSError,
        ValueError
    ):

        app.logger.exception(

            "Unable to load %s results",

            model_id
        )

        return render_template(

            "sequence_model.html",

            model_id=model_id,

            model_info=model_info,

            results=None,

            graphs={},

            error_message=(

                "Unable to read the saved model "
                "results. Check the JSON file or "
                "execute the training program again."
            )

        ), 500

    # ------------------------------------------------------
    # STEP 3: Handle unavailable results
    # ------------------------------------------------------

    if results is None:

        return render_template(

            "sequence_model.html",

            model_id=model_id,

            model_info=model_info,

            results=None,

            graphs={},

            error_message=(

                f"{model_info['short_name']} results "
                f"are not available. Execute "
                f"{model_info['file']} first."
            )

        ), 503

    # ------------------------------------------------------
    # STEP 4: Extract dataset information
    # ------------------------------------------------------

    dataset = results.get(

        "dataset",

        {}
    )

    # ------------------------------------------------------
    # STEP 5: Extract model configuration
    # ------------------------------------------------------

    configuration = results.get(

        "configuration",

        {}
    )

    # ------------------------------------------------------
    # STEP 6: Extract evaluation metrics
    # ------------------------------------------------------

    metrics = results.get(

        "metrics",

        {}
    )

    baseline_metrics = results.get(

        "baseline_metrics",

        {}
    )

    horizon_metrics = results.get(

        "horizon_metrics",

        []
    )

    # ------------------------------------------------------
    # STEP 7: Extract seven-day forecast
    # ------------------------------------------------------

    forecast = results.get(

        "forecast",

        []
    )

    forecast_statistics = (
        prepare_forecast_statistics(
            forecast
        )
    )

    # ------------------------------------------------------
    # STEP 8: Extract training history
    # ------------------------------------------------------

    training_losses = results.get(

        "training_losses",

        []
    )

    training_history = (
        prepare_training_history(
            training_losses
        )
    )

    final_training_loss = results.get(

        "final_training_loss",

        training_losses[-1]
        if training_losses
        else None
    )

    initial_training_loss = (

        training_losses[0]

        if training_losses

        else None
    )

    minimum_training_loss = (

        min(training_losses)

        if training_losses

        else None
    )

    # ------------------------------------------------------
    # STEP 9: Calculate baseline improvement
    # ------------------------------------------------------

    baseline_improvement = (
        calculate_baseline_improvement(

            metrics,

            baseline_metrics
        )
    )

    # ------------------------------------------------------
    # STEP 10: Prepare generated graphs
    # ------------------------------------------------------

    graphs = prepare_graphs(

        results.get(

            "graphs",

            {}
        )
    )

    available_graph_count = sum(

        1

        for graph in graphs.values()

        if graph["exists"]
    )

    # ------------------------------------------------------
    # STEP 11: Prepare model checkpoint information
    # ------------------------------------------------------

    checkpoint_path = (

        SEQUENCE_MODELS_DIR

        / f"{model_id}.pth"
    )

    checkpoint_available = (
        checkpoint_path.is_file()
    )

    checkpoint_size = (

        checkpoint_path.stat().st_size / 1024

        if checkpoint_available

        else None
    )

    # ------------------------------------------------------
    # STEP 12: Prepare recent test predictions
    # ------------------------------------------------------

    test_predictions = results.get(

        "test_predictions",

        []
    )

    recent_predictions = (
        prepare_recent_predictions(

            test_predictions,

            limit=10
        )
    )

    # ------------------------------------------------------
    # STEP 13: Render individual sequence model webpage
    # ------------------------------------------------------

    return render_template(

        "sequence_model.html",

        model_id=model_id,

        model_info=model_info,

        results=results,

        dataset=dataset,

        configuration=configuration,

        metrics=metrics,

        baseline_metrics=baseline_metrics,

        baseline_improvement=baseline_improvement,

        horizon_metrics=horizon_metrics,

        forecast=forecast,

        forecast_statistics=forecast_statistics,

        training_history=training_history,

        training_losses=training_losses,

        initial_training_loss=initial_training_loss,

        final_training_loss=final_training_loss,

        minimum_training_loss=minimum_training_loss,

        recent_predictions=recent_predictions,

        graphs=graphs,

        available_graph_count=available_graph_count,

        checkpoint_available=checkpoint_available,

        checkpoint_size=checkpoint_size,

        error_message=None
    )


# ==========================================================
# 24. PREPARE MODEL COMPARISON STATISTICS
# ==========================================================

def prepare_comparison_statistics(model_summary):

    total_models = len(
        model_summary
    )

    total_training_time = sum(

        item.get("training_time", 0)

        for item in model_summary
    )

    total_parameters = sum(

        item.get("total_parameters", 0)

        for item in model_summary
    )

    rmse_values = [

        item["rmse"]

        for item in model_summary

        if item.get("rmse") is not None
    ]

    average_rmse = (

        sum(rmse_values)

        / len(rmse_values)

        if rmse_values

        else None
    )

    return {

        "total_models":
            total_models,

        "total_training_time":
            total_training_time,

        "total_parameters":
            total_parameters,

        "average_rmse":
            average_rmse
    }


# ==========================================================
# 25. SEQUENCE MODEL COMPARISON ROUTE
# ==========================================================

@app.route("/sequence/comparison")
def sequence_comparison():

    # ------------------------------------------------------
    # STEP 1: Load comparison results
    # ------------------------------------------------------

    try:

        results = load_comparison_results()

    except (
        OSError,
        ValueError
    ):

        app.logger.exception(

            "Unable to load model comparison results"
        )

        return render_template(

            "model_comparison.html",

            results=None,

            graphs={},

            error_message=(

                "Unable to read the saved comparison "
                "results. Execute model_comparison.py "
                "again."
            )

        ), 500

    # ------------------------------------------------------
    # STEP 2: Handle unavailable comparison results
    # ------------------------------------------------------

    if results is None:

        return render_template(

            "model_comparison.html",

            results=None,

            graphs={},

            error_message=(

                "Model comparison results are not "
                "available. Execute model_comparison.py "
                "after training all three models."
            )

        ), 503

    # ------------------------------------------------------
    # STEP 3: Extract dataset and configuration
    # ------------------------------------------------------

    dataset = results.get(

        "dataset",

        {}
    )

    configuration = results.get(

        "configuration",

        {}
    )

    # ------------------------------------------------------
    # STEP 4: Extract model summary
    # ------------------------------------------------------

    model_summary = results.get(

        "model_summary",

        []
    )

    # ------------------------------------------------------
    # STEP 5: Extract model ranking
    # ------------------------------------------------------

    ranking = results.get(

        "ranking",

        []
    )

    best_model = results.get(

        "best_model",

        {}
    )

    tied_best_models = results.get(

        "tied_best_models",

        [best_model["model"]]
        if best_model.get("model")
        else []
    )

    best_models_by_category = results.get(

        "best_models_by_category",

        {}
    )

    # ------------------------------------------------------
    # STEP 6: Extract baseline metrics
    # ------------------------------------------------------

    baseline_metrics = results.get(

        "baseline_metrics",

        {}
    )

    # ------------------------------------------------------
    # STEP 7: Extract forecast comparison
    # ------------------------------------------------------

    forecast_comparison = results.get(

        "forecast_comparison",

        []
    )

    # ------------------------------------------------------
    # STEP 8: Extract horizon-wise comparison
    # ------------------------------------------------------

    horizon_comparison = results.get(

        "horizon_comparison",

        []
    )

    # ------------------------------------------------------
    # STEP 9: Prepare comparison summary statistics
    # ------------------------------------------------------

    comparison_statistics = (
        prepare_comparison_statistics(
            model_summary
        )
    )

    # ------------------------------------------------------
    # STEP 10: Identify fastest model
    # ------------------------------------------------------

    fastest_model = (

        min(

            model_summary,

            key=lambda item: item["training_time"]
        )

        if model_summary

        else None
    )

    # ------------------------------------------------------
    # STEP 11: Identify most parameter-efficient model
    # ------------------------------------------------------

    efficient_model = (

        min(

            model_summary,

            key=lambda item: item["total_parameters"]
        )

        if model_summary

        else None
    )

    # ------------------------------------------------------
    # STEP 12: Identify model with highest R2 score
    # ------------------------------------------------------

    valid_r2_models = [

        item

        for item in model_summary

        if item.get("r2") is not None
    ]

    highest_r2_model = (

        max(

            valid_r2_models,

            key=lambda item: item["r2"]
        )

        if valid_r2_models

        else None
    )

    # ------------------------------------------------------
    # STEP 13: Prepare comparison graphs
    # ------------------------------------------------------

    graphs = prepare_graphs(

        results.get(

            "graphs",

            {}
        )
    )

    available_graph_count = sum(

        1

        for graph in graphs.values()

        if graph["exists"]
    )

    # ------------------------------------------------------
    # STEP 14: Render model comparison webpage
    # ------------------------------------------------------

    return render_template(

        "model_comparison.html",

        results=results,

        dataset=dataset,

        configuration=configuration,

        model_summary=model_summary,

        ranking=ranking,

        best_model=best_model,

        tied_best_models=tied_best_models,

        best_models_by_category=best_models_by_category,

        baseline_metrics=baseline_metrics,

        forecast_comparison=forecast_comparison,

        horizon_comparison=horizon_comparison,

        comparison_statistics=comparison_statistics,

        fastest_model=fastest_model,

        efficient_model=efficient_model,

        highest_r2_model=highest_r2_model,

        graphs=graphs,

        available_graph_count=available_graph_count,

        error_message=None
    )


# ==========================================================
# 26. PAGE NOT FOUND ERROR
# ==========================================================

@app.errorhandler(404)
def page_not_found(error):

    return (

        render_template(
            "base.html"
        ),

        404
    )


# ==========================================================
# 27. CHECK CLASSIFICATION PROGRAMS
# ==========================================================

def check_classification_programs():

    print("\nCLASSIFICATION PROGRAMS")

    print("-" * 65)

    for program_id, program in PROGRAMS.items():

        program_path = (

            PROGRAM_DIR

            / program["folder"]

            / program["file"]
        )

        status = (

            "FOUND"

            if program_path.is_file()

            else "MISSING"
        )

        print(
            f"{program_id:<25}: {status}"
        )


# ==========================================================
# 28. CHECK SEQUENCE MODELLING PROGRAMS
# ==========================================================

def check_sequence_programs():

    print("\nSEQUENCE MODELLING PROGRAMS")

    print("-" * 65)

    for model_id, model_info in SEQUENCE_MODELS.items():

        script_path = (

            SEQUENCE_DIR

            / model_info["file"]
        )

        result_path = (

            SEQUENCE_RESULTS_DIR

            / model_id

            / "results.json"
        )

        checkpoint_path = (

            SEQUENCE_MODELS_DIR

            / f"{model_id}.pth"
        )

        script_status = (

            "FOUND"

            if script_path.is_file()

            else "MISSING"
        )

        result_status = (

            "AVAILABLE"

            if result_path.is_file()

            else "MISSING"
        )

        checkpoint_status = (

            "AVAILABLE"

            if checkpoint_path.is_file()

            else "MISSING"
        )

        print(
            f"\n{model_info['short_name']}"
        )

        print(
            f"  Python script : {script_status}"
        )

        print(
            f"  Model results : {result_status}"
        )

        print(
            f"  Checkpoint    : {checkpoint_status}"
        )


# ==========================================================
# 29. CHECK MODEL COMPARISON RESULTS
# ==========================================================

def check_comparison_results():

    print("\nMODEL COMPARISON")

    print("-" * 65)

    comparison_status = (

        "AVAILABLE"

        if COMPARISON_RESULTS_PATH.is_file()

        else "MISSING"
    )

    print(

        "Comparison results:",

        comparison_status
    )

    if COMPARISON_RESULTS_PATH.is_file():

        try:

            results = load_comparison_results()

            best_model = results.get(

                "best_model",

                {}
            )

            if best_model:

                print(

                    "Best sequence model:",

                    best_model.get(
                        "model",
                        "N/A"
                    )
                )

                print(

                    "Best RMSE:",

                    format_number(
                        best_model.get("rmse")
                    )
                )

        except (
            OSError,
            ValueError
        ):

            print(

                "Warning: Unable to read "
                "comparison results."
            )


# ==========================================================
# 30. RUN FLASK APPLICATION
# ==========================================================

if __name__ == "__main__":

    print("\n" + "=" * 65)

    print("DEEP LEARNING INTERACTIVE LAB")

    print("=" * 65)

    # ------------------------------------------------------
    # Display application paths
    # ------------------------------------------------------

    print(

        "Web application directory:",

        WEB_DIR
    )

    print(

        "Programs directory:",

        PROGRAM_DIR
    )

    print(

        "Images directory:",

        IMAGES_DIR
    )

    print(

        "Sequence modelling directory:",

        SEQUENCE_DIR
    )

    print(

        "Sequence results directory:",

        SEQUENCE_RESULTS_DIR
    )

    # ------------------------------------------------------
    # Display total number of programs
    # ------------------------------------------------------

    print("\nPROGRAM SUMMARY")

    print("-" * 65)

    print(

        "Classification programs:",

        len(PROGRAMS)
    )

    print(

        "Sequence modelling programs:",

        len(SEQUENCE_MODELS)
    )

    print(

        "Total programs:",

        len(PROGRAMS)
        + len(SEQUENCE_MODELS)
    )

    # ------------------------------------------------------
    # Check existing classification programs
    # ------------------------------------------------------

    check_classification_programs()

    # ------------------------------------------------------
    # Check sequence modelling programs
    # ------------------------------------------------------

    check_sequence_programs()

    # ------------------------------------------------------
    # Check model comparison results
    # ------------------------------------------------------

    check_comparison_results()

    # ------------------------------------------------------
    # Display available application URLs
    # ------------------------------------------------------

    print("\nAVAILABLE APPLICATION URLS")

    print("-" * 65)

    print(

        "Dashboard       : "
        "http://127.0.0.1:5000/"
    )

    print(

        "All Programs    : "
        "http://127.0.0.1:5000/programs"
    )

    print(

        "RNN             : "
        "http://127.0.0.1:5000/sequence/rnn"
    )

    print(

        "LSTM            : "
        "http://127.0.0.1:5000/sequence/lstm"
    )

    print(

        "GRU             : "
        "http://127.0.0.1:5000/sequence/gru"
    )

    print(

        "Model Comparison: "
        "http://127.0.0.1:5000/sequence/comparison"
    )

    print("\n" + "=" * 65)

    print("Starting Flask server...")

    print("=" * 65)

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
