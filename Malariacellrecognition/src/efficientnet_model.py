
import json

from pathlib import Path

import torch
import torch.nn as nn

from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARCHITECTURE_DIR = (
    PROJECT_ROOT
    / "results"
    / "architecture"
    / "efficientnet"
)

ARCHITECTURE_SUMMARY_FILE = (
    ARCHITECTURE_DIR
    / "architecture_summary.json"
)

MODEL_STRUCTURE_FILE = (
    ARCHITECTURE_DIR
    / "model_structure.txt"
)

MODEL_NAME = "EfficientNet-B0"

IMAGE_SIZE = 128

NUM_CLASSES = 2

DROPOUT = 0.2

RANDOM_SEED = 42

CLASS_TO_INDEX = {
    "Parasitized": 0,
    "Uninfected": 1
}

INDEX_TO_CLASS = {
    0: "Parasitized",
    1: "Uninfected"
}


# ==========================================================
# 2. EFFICIENTNET-B0 MODEL
# ==========================================================

class MalariaEfficientNet(nn.Module):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True
    ):

        super().__init__()

        self.num_classes = num_classes

        self.pretrained = pretrained

        # --------------------------------------------------
        # Load pretrained ImageNet weights
        # --------------------------------------------------

        if pretrained:

            weights = EfficientNet_B0_Weights.DEFAULT

        else:

            weights = None

        backbone = efficientnet_b0(
            weights=weights
        )

        # --------------------------------------------------
        # Feature extraction layers
        # --------------------------------------------------

        self.features = backbone.features

        self.avgpool = backbone.avgpool

        self.num_features = (
            backbone.classifier[1].in_features
        )

        # --------------------------------------------------
        # Replace original ImageNet classifier
        # --------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Dropout(
                p=DROPOUT
            ),

            nn.Linear(
                self.num_features,
                num_classes
            )
        )

        # Initialize training mode

        if freeze_backbone:

            self.freeze_backbone()

        else:

            self.unfreeze_all_layers()


    # ======================================================
    # 3. FREEZE PRETRAINED BACKBONE
    # ======================================================

    def freeze_backbone(self):

        for parameter in self.features.parameters():

            parameter.requires_grad = False

        for parameter in self.classifier.parameters():

            parameter.requires_grad = True

        self.training_phase = "classifier_only"

        # Keep frozen BatchNorm layers in evaluation mode

        self.train(self.training)

        return self


    # ======================================================
    # 4. UNFREEZE FINAL FEATURE STAGES
    # ======================================================

    def unfreeze_last_layers(self, num_blocks=2):

        if not 1 <= num_blocks <= len(self.features):

            raise ValueError(
                "Invalid number of feature blocks"
            )

        # Freeze all feature layers first

        for parameter in self.features.parameters():

            parameter.requires_grad = False

        # Unfreeze selected final feature blocks

        for block in self.features[-num_blocks:]:

            for parameter in block.parameters():

                parameter.requires_grad = True

        # Keep classifier trainable

        for parameter in self.classifier.parameters():

            parameter.requires_grad = True

        self.training_phase = "partial_fine_tuning"

        self.train(self.training)

        return self


    # ======================================================
    # 5. UNFREEZE ENTIRE NETWORK
    # ======================================================

    def unfreeze_all_layers(self):

        for parameter in self.parameters():

            parameter.requires_grad = True

        self.training_phase = "full_fine_tuning"

        self.train(self.training)

        return self


    # ======================================================
    # 6. CONTROL TRAINING AND EVALUATION MODES
    # ======================================================

    def train(self, mode=True):

        super().train(mode)

        if mode:

            # Frozen blocks must remain in evaluation mode.
            # This prevents BatchNorm running statistics
            # and stochastic depth from changing.

            for block in self.features:

                block_trainable = any(

                    parameter.requires_grad

                    for parameter in block.parameters()
                )

                if not block_trainable:

                    block.eval()

        return self


    # ======================================================
    # 7. FEATURE EXTRACTION
    # ======================================================

    def extract_features(self, images):

        features = self.features(images)

        features = self.avgpool(features)

        features = torch.flatten(
            features,
            start_dim=1
        )

        return features


    # ======================================================
    # 8. CLASSIFICATION FROM CACHED FEATURES
    # ======================================================

    def classify_features(self, features):

        outputs = self.classifier(features)

        return outputs


    # ======================================================
    # 9. COMPLETE FORWARD PASS
    # ======================================================

    def forward(self, images):

        features = self.extract_features(
            images
        )

        outputs = self.classify_features(
            features
        )

        return outputs


    # ======================================================
    # 10. PARAMETER STATISTICS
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

        return {

            "total_parameters": total_parameters,

            "trainable_parameters": trainable_parameters,

            "frozen_parameters": frozen_parameters,

            "trainable_percentage": round(
                trainable_percentage, 4
            ),

            "frozen_percentage": round(
                100 - trainable_percentage, 4
            )
        }


# ==========================================================
# 11. BUILD MODEL
# ==========================================================

def build_efficientnet_model(
    pretrained=True,
    freeze_backbone=True,
    device="cpu"
):

    model = MalariaEfficientNet(

        num_classes=NUM_CLASSES,

        pretrained=pretrained,

        freeze_backbone=freeze_backbone
    )

    model = model.to(device)

    return model


# ==========================================================
# 12. DISPLAY PARAMETER STATISTICS
# ==========================================================

def display_parameter_statistics(model):

    statistics = model.get_parameter_statistics()

    print("\n" + "-" * 65)

    print("MODEL PARAMETER STATISTICS")

    print("-" * 65)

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
        f"{statistics['trainable_percentage']:.4f}%"
    )

    print(
        "Frozen percentage    :",
        f"{statistics['frozen_percentage']:.4f}%"
    )

    return statistics


# ==========================================================
# 13. VERIFY MODEL FORWARD PASS
# ==========================================================

def verify_forward_pass(model, device):

    print("\n" + "-" * 65)

    print("FORWARD PASS VERIFICATION")

    print("-" * 65)

    model.eval()

    # Create two sample RGB images

    dummy_input = torch.randn(

        2,

        3,

        IMAGE_SIZE,

        IMAGE_SIZE,

        device=device
    )

    with torch.no_grad():

        extracted_features = model.extract_features(
            dummy_input
        )

        outputs = model.classify_features(
            extracted_features
        )

        direct_outputs = model(
            dummy_input
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

    # Verify feature dimensions

    if tuple(extracted_features.shape) != (2, 1280):

        raise RuntimeError(
            "Unexpected feature dimensions"
        )

    # Verify classifier dimensions

    if tuple(outputs.shape) != (2, NUM_CLASSES):

        raise RuntimeError(
            "Unexpected classifier output dimensions"
        )

    # Verify numerical validity

    if not torch.isfinite(outputs).all().item():

        raise RuntimeError(
            "Invalid model outputs detected"
        )

    # Verify cached feature classification compatibility

    if not torch.allclose(
        outputs,
        direct_outputs,
        atol=1e-6
    ):

        raise RuntimeError(
            "Feature classification verification failed"
        )

    print(
        "Input shape          :",
        dummy_input.shape
    )

    print(
        "Extracted features   :",
        extracted_features.shape
    )

    print(
        "Output shape         :",
        outputs.shape
    )

    print(
        "Probability shape    :",
        probabilities.shape
    )

    print("\nSample output logits:")

    print(outputs)

    print("\nSample probabilities:")

    print(probabilities)

    print("\nSample predicted classes:")

    for index, prediction in enumerate(predictions):

        class_name = INDEX_TO_CLASS[
            prediction.item()
        ]

        print(
            f"Sample {index + 1}: {class_name}"
        )

    print("\nForward pass verification: PASSED")

    return {

        "input_shape": list(
            dummy_input.shape
        ),

        "feature_shape": list(
            extracted_features.shape
        ),

        "output_shape": list(
            outputs.shape
        ),

        "probability_shape": list(
            probabilities.shape
        ),

        "cached_feature_compatibility": True,

        "verification": "passed"
    }


# ==========================================================
# 14. VERIFY FINE-TUNING CONFIGURATION
# ==========================================================

def verify_fine_tuning(model):

    print("\n" + "-" * 65)

    print("FINE-TUNING CONFIGURATION VERIFICATION")

    print("-" * 65)

    # Unfreeze the final two feature blocks

    model.unfreeze_last_layers(
        num_blocks=2
    )

    statistics = model.get_parameter_statistics()

    print(
        "Training phase       :",
        model.training_phase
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
        f"{statistics['trainable_percentage']:.4f}%"
    )

    # Restore initial classifier-only configuration

    model.freeze_backbone()

    print("\nInitial frozen configuration restored.")

    return {

        "unfrozen_feature_blocks": 2,

        **statistics
    }


# ==========================================================
# 15. SAVE MODEL ARCHITECTURE
# ==========================================================

def save_architecture_information(
    model,
    parameter_statistics,
    forward_pass_results,
    fine_tuning_statistics
):

    ARCHITECTURE_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    summary = {

        "model": MODEL_NAME,

        "framework": "PyTorch",

        "architecture": "Official EfficientNet-B0",

        "pretrained": model.pretrained,

        "pretrained_dataset": (
            "ImageNet"
            if model.pretrained
            else None
        ),

        "image_size": IMAGE_SIZE,

        "input_channels": 3,

        "num_classes": NUM_CLASSES,

        "class_to_index": CLASS_TO_INDEX,

        "feature_vector_size": model.num_features,

        "dropout": DROPOUT,

        "classifier": {

            "input_features": model.num_features,

            "output_features": NUM_CLASSES
        },

        "initial_training_phase": "classifier_only",

        "initial_parameter_statistics": (
            parameter_statistics
        ),

        "fine_tuning_parameter_statistics": (
            fine_tuning_statistics
        ),

        "forward_pass_verification": (
            forward_pass_results
        ),

        "architecture_components": [

            "Stem convolution",

            "MBConv blocks",

            "Depthwise convolution",

            "Squeeze-and-Excitation",

            "SiLU activation",

            "Residual connections",

            "Global average pooling",

            "Dropout",

            "Linear classifier"
        ]
    }

    # Save architecture summary JSON

    with ARCHITECTURE_SUMMARY_FILE.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4
        )

    # Save complete model structure

    with MODEL_STRUCTURE_FILE.open(

        "w",

        encoding="utf-8"

    ) as file:

        file.write(
            str(model)
        )

    print("\nArchitecture information saved:")

    print(ARCHITECTURE_SUMMARY_FILE)

    print(MODEL_STRUCTURE_FILE)


# ==========================================================
# 16. MAIN PROGRAM
# ==========================================================

def main():

    torch.manual_seed(
        RANDOM_SEED
    )

    device = torch.device("cpu")

    print("=" * 65)

    print("MALARIA CELL RECOGNITION - EFFICIENTNET-B0")

    print("=" * 65)

    print("\nModel configuration:")

    print("Model          :", MODEL_NAME)

    print("Device         :", device)

    print("Image size     :", IMAGE_SIZE)

    print("Output classes :", NUM_CLASSES)

    print("Pretrained     :", True)

    print("Freeze backbone:", True)

    print("\nLoading EfficientNet-B0...")

    model = build_efficientnet_model(

        pretrained=True,

        freeze_backbone=True,

        device=device
    )

    print("Model loaded successfully.")

    print("\nClassifier architecture:")

    print(model.classifier)

    # Initial parameter statistics

    parameter_statistics = (
        display_parameter_statistics(model)
    )

    # Verify forward pass

    forward_pass_results = (
        verify_forward_pass(
            model,
            device
        )
    )

    # Verify partial fine-tuning configuration

    fine_tuning_statistics = (
        verify_fine_tuning(model)
    )

    # Save architecture information

    save_architecture_information(

        model,

        parameter_statistics,

        forward_pass_results,

        fine_tuning_statistics
    )

    print("\n" + "=" * 65)

    print("EFFICIENTNET-B0 ARCHITECTURE VERIFIED SUCCESSFULLY")

    print("=" * 65)


# ==========================================================
# 17. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
