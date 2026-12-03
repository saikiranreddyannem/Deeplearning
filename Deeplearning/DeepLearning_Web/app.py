
from pathlib import Path

from flask import (
    Flask,
    render_template,
    abort
)

from model_runner import run_model


# ==========================================================
# 1. FLASK APPLICATION CONFIGURATION
# ==========================================================

app = Flask(__name__)

# Current directory:
# DeepLearning-Repository/Deeplearning/DeepLearning_Web/

WEB_DIR = Path(__file__).resolve().parent

# Original Deep Learning programs directory:
# DeepLearning-Repository/Deeplearning/

PROGRAM_DIR = WEB_DIR.parent

# Directory for generated decision-boundary images.
IMAGES_DIR = Path(app.static_folder) / "images"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. DEEP LEARNING PROGRAM DETAILS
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
# 3. DASHBOARD ROUTE
# ==========================================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        total_programs=len(PROGRAMS)
    )


# ==========================================================
# 4. PROGRAM LISTING ROUTE
# ==========================================================

@app.route("/programs")
def programs():

    # Separate programs into two categories.

    perceptron_programs = {

        program_id: program

        for program_id, program in PROGRAMS.items()

        if program["category"] == "Perceptron"
    }

    mlp_programs = {

        program_id: program

        for program_id, program in PROGRAMS.items()

        if program["category"] == "Multilayer Perceptron"
    }

    return render_template(
        "programs.html",
        perceptron_programs=perceptron_programs,
        mlp_programs=mlp_programs
    )


# ==========================================================
# 5. INDIVIDUAL PROGRAM DETAILS ROUTE
# ==========================================================

@app.route("/program/<program_id>")
def program_detail(program_id):

    program = PROGRAMS.get(program_id)

    # Return 404 if the program does not exist.

    if program is None:
        abort(404)

    return render_template(
        "program_details.html",
        program=program,
        program_id=program_id
    )


# ==========================================================
# 6. EXECUTE SELECTED DEEP LEARNING PROGRAM
# ==========================================================

@app.route(
    "/run/<program_id>",
    methods=["POST"]
)
def run_program(program_id):

    # ------------------------------------------------------
    # STEP 1: Find the selected program
    # ------------------------------------------------------

    program = PROGRAMS.get(program_id)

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

        app.logger.error(error_message)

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

        result["plot_available"] = plot_path.is_file()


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
# 7. PAGE NOT FOUND ERROR
# ==========================================================

@app.errorhandler(404)
def page_not_found(error):

    return (
        render_template("base.html"),
        404
    )


# ==========================================================
# 8. RUN FLASK APPLICATION
# ==========================================================

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("DEEP LEARNING INTERACTIVE LAB")
    print("=" * 55)

    print("Web application directory:", WEB_DIR)
    print("Programs directory:", PROGRAM_DIR)
    print("Images directory:", IMAGES_DIR)

    print("\nChecking registered Python programs:")

    for program_id, program in PROGRAMS.items():

        program_path = (
            PROGRAM_DIR
            / program["folder"]
            / program["file"]
        )

        status = "FOUND" if program_path.is_file() else "MISSING"

        print(f"{program_id}: {status}")

    print("\nStarting Flask server...")

    app.run(debug=True)
