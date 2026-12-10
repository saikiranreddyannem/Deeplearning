
import json

from pathlib import Path

import torch
import torch.nn as nn

from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARCHITECTURE_RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "architecture"
    / "convnext"
)

ARCHITECTURE_SUMMARY_FILE = (
    ARCHITECTURE_RESULTS_DIR
    / "architecture_summary.json"
)


# ==========================================================
# 2. MODEL CONFIGURATION
# ==========================================================

MODEL_NAME = "ConvNeXt-Tiny"

NUM_CLASSES = 2

IMAGE_SIZE = 128

INPUT_CHANNELS = 3

FEATURE_DIMENSION = 768

RANDOM_SEED = 42

CPU_THREADS = 4

CLASS_TO_INDEX = {
    "Parasitized": 0,
    "Uninfected": 1
}

INDEX_TO_CLASS = {
    0: "Parasitized",
    1: "Uninfected"
}

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225
]


# ==========================================================
# 3. CONVNEXT-TINY MODEL CLASS
# ==========================================================

class MalariaConvNeXt(nn.Module):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True
    ):

        super().__init__()

        self.num_classes = num_classes

        self.pretrained = pretrained

        self.feature_dimension = FEATURE_DIMENSION

        # --------------------------------------------------
        # Load official ConvNeXt-Tiny architecture
        # --------------------------------------------------

        if pretrained:

            weights = (
                ConvNeXt_Tiny_Weights.DEFAULT
            )

        else:

            weights = None

        backbone = convnext_tiny(
            weights=weights
        )

        # --------------------------------------------------
        # Feature extraction layers
        # --------------------------------------------------

        self.features = backbone.features

        # --------------------------------------------------
        # Global average pooling
        # --------------------------------------------------

        self.avgpool = backbone.avgpool

        # --------------------------------------------------
        # Preserve pretrained normalization and flattening
        # --------------------------------------------------

        self.feature_normalization = (
            backbone.classifier[0]
        )

        self.flatten = (
            backbone.classifier[1]
        )

        # --------------------------------------------------
        # Binary classification layer
        # --------------------------------------------------

        self.classifier = nn.Linear(

            in_features=FEATURE_DIMENSION,

            out_features=num_classes
        )

        # Initialize new classifier

        nn.init.trunc_normal_(

            self.classifier.weight,

            std=0.02
        )

        nn.init.zeros_(
            self.classifier.bias
        )

        # --------------------------------------------------
        # Freeze pretrained backbone if requested
        # --------------------------------------------------

        if freeze_backbone:

            self.freeze_backbone()

    # ======================================================
    # 4. FREEZE PRETRAINED BACKBONE
    # ======================================================

    def freeze_backbone(self):

        for parameter in self.features.parameters():

            parameter.requires_grad = False

        for parameter in self.avgpool.parameters():

            parameter.requires_grad = False

        for parameter in (
            self.feature_normalization.parameters()
        ):

            parameter.requires_grad = False

        # Keep binary classifier trainable

        for parameter in self.classifier.parameters():

            parameter.requires_grad = True

        self.features.eval()

        self.avgpool.eval()

        self.feature_normalization.eval()

    # ======================================================
    # 5. UNFREEZE SELECTED FEATURE LAYERS
    # ======================================================

    def unfreeze_last_layers(
        self,
        num_blocks=2
    ):

        if not 1 <= num_blocks <= len(self.features):

            raise ValueError(
                "Invalid number of feature modules "
                "to unfreeze."
            )

        # Freeze all feature layers first

        self.freeze_backbone()

        # Unfreeze selected final feature modules

        for module in list(
            self.features.children()
        )[-num_blocks:]:

            for parameter in module.parameters():

                parameter.requires_grad = True

        # Unfreeze final normalization

        for parameter in (
            self.feature_normalization.parameters()
        ):

            parameter.requires_grad = True

        # Keep classifier trainable

        for parameter in self.classifier.parameters():

            parameter.requires_grad = True

        self.train(self.training)

    # ======================================================
    # 6. UNFREEZE COMPLETE MODEL
    # ======================================================

    def unfreeze_all_layers(self):

        for parameter in self.parameters():

            parameter.requires_grad = True

        self.train(self.training)

    # ======================================================
    # 7. CONTROL TRAINING AND EVALUATION MODES
    # ======================================================

    def train(self, mode=True):

        super().train(mode)

        if mode:

            # Keep frozen feature modules in evaluation mode.
            # This disables stochastic depth in frozen stages.

            for module in self.features.children():

                is_trainable = any(

                    parameter.requires_grad

                    for parameter in module.parameters()
                )

                if not is_trainable:

                    module.eval()

            normalization_trainable = any(

                parameter.requires_grad

                for parameter in (
                    self.feature_normalization.parameters()
                )
            )

            if not normalization_trainable:

                self.feature_normalization.eval()

        return self

    # ======================================================
    # 8. EXTRACT IMAGE FEATURES
    # ======================================================

    def extract_features(self, images):

        # Input:
        # [batch_size, 3, 128, 128]

        features = self.features(images)

        # Output:
        # [batch_size, 768, 4, 4]

        features = self.avgpool(features)

        # Output:
        # [batch_size, 768, 1, 1]

        features = self.feature_normalization(
            features
        )

        features = self.flatten(features)

        # Output:
        # [batch_size, 768]

        return features

    # ======================================================
    # 9. CLASSIFY EXTRACTED FEATURES
    # ======================================================

    def classify_features(self, features):

        outputs = self.classifier(features)

        # Output:
        # [batch_size, 2]

        return outputs

    # ======================================================
    # 10. COMPLETE FORWARD PASS
    # ======================================================

    def forward(self, images):

        features = self.extract_features(images)

        outputs = self.classify_features(features)

        return outputs

    # ======================================================
    # 11. PARAMETER STATISTICS
    # ======================================================

    def get_parameter_statistics(self):

        total_parameters = sum(

            parameter.numel()

            for parameter in self.parameters()
        )

        trainable_parameters = sum(

            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad
        )

        frozen_parameters = (

            total_parameters

            - trainable_parameters
        )

        trainable_percentage = (

            trainable_parameters

            / total_parameters

            * 100
        )

        frozen_percentage = (

            frozen_parameters

            / total_parameters

            * 100
        )

        return {

            "total_parameters": total_parameters,

            "trainable_parameters": (
                trainable_parameters
            ),

            "frozen_parameters": frozen_parameters,

            "trainable_percentage": (
                trainable_percentage
            ),

            "frozen_percentage": (
                frozen_percentage
            )
        }


# ==========================================================
# 12. MODEL BUILDER FUNCTION
# ==========================================================

def build_convnext_model(
    num_classes=NUM_CLASSES,
    pretrained=True,
    freeze_backbone=True,
    device=None
):

    if device is None:

        device = torch.device("cpu")

    model = MalariaConvNeXt(

        num_classes=num_classes,

        pretrained=pretrained,

        freeze_backbone=freeze_backbone
    )

    model = model.to(device)

    return model


# ==========================================================
# 13. DISPLAY PARAMETER STATISTICS
# ==========================================================

def display_parameter_statistics(
    statistics,
    title
):

    print("\n" + "-" * 75)

    print(title)

    print("-" * 75)

    print(

        "Total parameters     :",

        f"{statistics['total_parameters']:,}"
    )

    print(

        "Trainable parameters :",

        f"{statistics['trainable_parameters']:,}"
    )

    print(

        "Frozen parameters    :",

        f"{statistics['frozen_parameters']:,}"
    )

    print(

        "Trainable percentage :",

        f"{statistics['trainable_percentage']:.6f}%"
    )

    print(

        "Frozen percentage    :",

        f"{statistics['frozen_percentage']:.6f}%"
    )


# ==========================================================
# 14. VERIFY MODEL FORWARD PASS
# ==========================================================

def verify_forward_pass(
    model,
    device
):

    print("\n" + "=" * 75)

    print("VERIFYING MODEL FORWARD PASS")

    print("=" * 75)

    model.eval()

    # Create two dummy RGB images

    dummy_input = torch.randn(

        2,

        INPUT_CHANNELS,

        IMAGE_SIZE,

        IMAGE_SIZE,

        device=device
    )

    print(
        "Input shape:",
        list(dummy_input.shape)
    )

    feature_module_shapes = []

    with torch.inference_mode():

        # --------------------------------------------------
        # Verify individual feature modules
        # --------------------------------------------------

        current_features = dummy_input

        for index, module in enumerate(
            model.features
        ):

            current_features = module(
                current_features
            )

            output_shape = list(
                current_features.shape
            )

            feature_module_shapes.append({

                "module_index": index,

                "module_type": (
                    module.__class__.__name__
                ),

                "output_shape": output_shape
            })

            print(

                f"Feature module {index}: ",

                output_shape
            )

        # --------------------------------------------------
        # Verify extracted feature vector
        # --------------------------------------------------

        extracted_features = model.extract_features(
            dummy_input
        )

        print(

            "\nExtracted feature shape:",

            list(extracted_features.shape)
        )

        # --------------------------------------------------
        # Verify classifier
        # --------------------------------------------------

        classifier_output = model.classify_features(
            extracted_features
        )

        print(

            "Classifier output shape:",

            list(classifier_output.shape)
        )

        # --------------------------------------------------
        # Verify complete forward pass
        # --------------------------------------------------

        outputs = model(dummy_input)

        print(

            "Complete model output shape:",

            list(outputs.shape)
        )

        probabilities = torch.softmax(

            outputs,

            dim=1
        )

        print(

            "\nOutput probabilities:\n",

            probabilities
        )

        probability_sums = probabilities.sum(
            dim=1
        )

        print(

            "\nProbability sums:",

            probability_sums
        )

    # ------------------------------------------------------
    # Verify extracted feature dimensions
    # ------------------------------------------------------

    expected_feature_shape = (

        2,

        FEATURE_DIMENSION
    )

    if tuple(
        extracted_features.shape
    ) != expected_feature_shape:

        raise RuntimeError(
            "Extracted feature shape is incorrect."
        )

    # ------------------------------------------------------
    # Verify classifier output dimensions
    # ------------------------------------------------------

    expected_output_shape = (

        2,

        model.num_classes
    )

    if tuple(
        outputs.shape
    ) != expected_output_shape:

        raise RuntimeError(
            "Model output shape is incorrect."
        )

    # ------------------------------------------------------
    # Verify cached and direct inference consistency
    # ------------------------------------------------------

    if not torch.allclose(

        classifier_output,

        outputs,

        atol=1e-6,

        rtol=1e-5
    ):

        raise RuntimeError(
            "Cached feature inference does not "
            "match direct model inference."
        )

    # ------------------------------------------------------
    # Verify finite outputs
    # ------------------------------------------------------

    if not torch.isfinite(
        extracted_features
    ).all().item():

        raise RuntimeError(
            "Invalid extracted features detected."
        )

    if not torch.isfinite(
        outputs
    ).all().item():

        raise RuntimeError(
            "Invalid model outputs detected."
        )

    # ------------------------------------------------------
    # Verify probability sums
    # ------------------------------------------------------

    if not torch.allclose(

        probability_sums,

        torch.ones_like(probability_sums),

        atol=1e-6
    ):

        raise RuntimeError(
            "Softmax probability verification failed."
        )

    print("\nForward pass verification: PASSED")

    return {

        "input_shape": list(dummy_input.shape),

        "feature_module_shapes": (
            feature_module_shapes
        ),

        "extracted_feature_shape": (
            list(extracted_features.shape)
        ),

        "classifier_output_shape": (
            list(classifier_output.shape)
        ),

        "model_output_shape": (
            list(outputs.shape)
        ),

        "cached_inference_consistent": True,

        "finite_outputs": True,

        "softmax_verification": "passed",

        "forward_pass_verification": "passed"
    }


# ==========================================================
# 15. VERIFY FREEZING AND FINE-TUNING
# ==========================================================

def verify_training_configurations(model):

    print("\n" + "=" * 75)

    print("VERIFYING TRAINING CONFIGURATIONS")

    print("=" * 75)

    # ------------------------------------------------------
    # Configuration 1: Classifier-only training
    # ------------------------------------------------------

    model.freeze_backbone()

    model.train()

    frozen_statistics = (
        model.get_parameter_statistics()
    )

    display_parameter_statistics(

        frozen_statistics,

        "CONFIGURATION 1 - CLASSIFIER-ONLY TRAINING"
    )

    expected_classifier_parameters = (

        FEATURE_DIMENSION

        * model.num_classes

        + model.num_classes
    )

    if (
        frozen_statistics["trainable_parameters"]
        != expected_classifier_parameters
    ):

        raise RuntimeError(
            "Classifier-only parameter verification failed."
        )

    if any(

        module.training

        for module in model.features.children()
    ):

        raise RuntimeError(
            "Frozen feature modules must remain "
            "in evaluation mode."
        )

    # ------------------------------------------------------
    # Configuration 2: Partial fine-tuning
    # ------------------------------------------------------

    model.unfreeze_last_layers(
        num_blocks=2
    )

    model.train()

    fine_tuning_statistics = (
        model.get_parameter_statistics()
    )

    display_parameter_statistics(

        fine_tuning_statistics,

        "CONFIGURATION 2 - PARTIAL FINE-TUNING"
    )

    if (

        fine_tuning_statistics["trainable_parameters"]

        <= frozen_statistics["trainable_parameters"]
    ):

        raise RuntimeError(
            "Partial fine-tuning verification failed."
        )

    if fine_tuning_statistics["frozen_parameters"] == 0:

        raise RuntimeError(
            "Partial fine-tuning unexpectedly "
            "unfroze the complete model."
        )

    # ------------------------------------------------------
    # Configuration 3: Full fine-tuning
    # ------------------------------------------------------

    model.unfreeze_all_layers()

    full_training_statistics = (
        model.get_parameter_statistics()
    )

    display_parameter_statistics(

        full_training_statistics,

        "CONFIGURATION 3 - FULL FINE-TUNING"
    )

    if full_training_statistics["frozen_parameters"] != 0:

        raise RuntimeError(
            "Full fine-tuning verification failed."
        )

    # ------------------------------------------------------
    # Restore classifier-only training configuration
    # ------------------------------------------------------

    model.freeze_backbone()

    model.eval()

    print("\nOriginal frozen configuration restored.")

    print("Training configuration verification: PASSED")

    return {

        "classifier_only": frozen_statistics,

        "partial_fine_tuning": fine_tuning_statistics,

        "full_fine_tuning": full_training_statistics,

        "partial_fine_tuning_modules": 2,

        "verification": "passed"
    }


# ==========================================================
# 16. SAVE ARCHITECTURE SUMMARY
# ==========================================================

def save_architecture_summary(summary):

    ARCHITECTURE_RESULTS_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    temporary_file = (
        ARCHITECTURE_SUMMARY_FILE.with_suffix(".tmp")
    )

    with temporary_file.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            allow_nan=False
        )

    temporary_file.replace(
        ARCHITECTURE_SUMMARY_FILE
    )

    print("\nArchitecture summary saved:")

    print(ARCHITECTURE_SUMMARY_FILE)


# ==========================================================
# 17. MAIN ARCHITECTURE VERIFICATION PROGRAM
# ==========================================================

def main():

    torch.manual_seed(RANDOM_SEED)

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    device = torch.device("cpu")

    print("=" * 75)

    print("MALARIA CELL RECOGNITION - CONVNEXT-TINY")

    print("=" * 75)

    print("Model             :", MODEL_NAME)

    print("Device            :", device)

    print("Input channels    :", INPUT_CHANNELS)

    print("Image size        :", IMAGE_SIZE)

    print("Feature dimension :", FEATURE_DIMENSION)

    print("Number of classes :", NUM_CLASSES)

    print("Pretrained weights: ImageNet-1K")

    print("CPU threads       :", CPU_THREADS)

    print("Random seed       :", RANDOM_SEED)

    print("=" * 75)

    # ------------------------------------------------------
    # Load pretrained ConvNeXt-Tiny
    # ------------------------------------------------------

    print("\nLoading pretrained ConvNeXt-Tiny...")

    model = build_convnext_model(

        num_classes=NUM_CLASSES,

        pretrained=True,

        freeze_backbone=True,

        device=device
    )

    print("Model loaded successfully.")

    # ------------------------------------------------------
    # Display architecture overview
    # ------------------------------------------------------

    print("\nMODEL ARCHITECTURE OVERVIEW")

    print("-" * 75)

    print("Architecture       : ConvNeXt-Tiny")

    print("Stem channels      : 96")

    print("Stage channels     : [96, 192, 384, 768]")

    print("Stage depths       : [3, 3, 9, 3]")

    print("Total ConvNeXt blocks: 18")

    print("Depthwise kernel   : 7 x 7")

    print("Activation         : GELU")

    print("Normalization      : LayerNorm")

    print("Pooling            : Global Average Pooling")

    print("Classifier         :", model.classifier)

    # ------------------------------------------------------
    # Initial parameter statistics
    # ------------------------------------------------------

    initial_statistics = (
        model.get_parameter_statistics()
    )

    display_parameter_statistics(

        initial_statistics,

        "INITIAL MODEL PARAMETER STATISTICS"
    )

    # ------------------------------------------------------
    # Verify forward pass
    # ------------------------------------------------------

    forward_verification = verify_forward_pass(

        model,

        device
    )

    # ------------------------------------------------------
    # Verify training configurations
    # ------------------------------------------------------

    training_configurations = (
        verify_training_configurations(model)
    )

    # ------------------------------------------------------
    # Prepare architecture summary
    # ------------------------------------------------------

    summary = {

        "model": MODEL_NAME,

        "architecture": "ConvNeXt-Tiny",

        "architecture_type": (
            "Modern Convolutional Neural Network"
        ),

        "framework": "PyTorch",

        "pretrained": True,

        "pretrained_dataset": "ImageNet-1K",

        "image_size": IMAGE_SIZE,

        "input_channels": INPUT_CHANNELS,

        "input_shape": [

            INPUT_CHANNELS,

            IMAGE_SIZE,

            IMAGE_SIZE
        ],

        "num_classes": NUM_CLASSES,

        "class_to_index": CLASS_TO_INDEX,

        "feature_dimension": FEATURE_DIMENSION,

        "stem": {

            "kernel_size": 4,

            "stride": 4,

            "output_channels": 96
        },

        "stage_depths": [
            3, 3, 9, 3
        ],

        "stage_channels": [
            96, 192, 384, 768
        ],

        "total_convnext_blocks": 18,

        "depthwise_kernel_size": 7,

        "activation": "GELU",

        "normalization": "LayerNorm",

        "pooling": "Global Average Pooling",

        "residual_connections": True,

        "layer_scale": True,

        "stochastic_depth": True,

        "classifier": {

            "type": "Linear",

            "input_features": FEATURE_DIMENSION,

            "output_features": NUM_CLASSES
        },

        "normalization_mean": IMAGENET_MEAN,

        "normalization_std": IMAGENET_STD,

        "parameter_statistics": initial_statistics,

        "training_configurations": (
            training_configurations
        ),

        "forward_verification": (
            forward_verification
        ),

        "device": str(device),

        "status": "verified"
    }

    save_architecture_summary(summary)

    # ------------------------------------------------------
    # Final verification output
    # ------------------------------------------------------

    print("\n" + "=" * 75)

    print("CONVNEXT-TINY ARCHITECTURE VERIFIED SUCCESSFULLY")

    print("=" * 75)

    print(

        "Total parameters     :",

        f"{initial_statistics['total_parameters']:,}"
    )

    print(

        "Trainable parameters :",

        f"{initial_statistics['trainable_parameters']:,}"
    )

    print(

        "Frozen parameters    :",

        f"{initial_statistics['frozen_parameters']:,}"
    )

    print(

        "Feature dimension    :",

        FEATURE_DIMENSION
    )

    print(

        "Output classes       :",

        NUM_CLASSES
    )

    print("Forward pass         : PASSED")

    print("Feature extraction   : PASSED")

    print("Classifier freezing  : PASSED")

    print("Partial fine-tuning  : PASSED")

    print("Full fine-tuning     : PASSED")

    print("=" * 75)


# ==========================================================
# 18. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
