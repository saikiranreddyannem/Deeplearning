
import torch
import torch.nn as nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


# --------------------------------------------------
# 1. RESNET18 MODEL CONFIGURATION
# --------------------------------------------------

NUM_CLASSES = 2


# --------------------------------------------------
# 2. MALARIA RESNET18 MODEL
# --------------------------------------------------

class MalariaResNet18(nn.Module):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True
    ):

        super(MalariaResNet18, self).__init__()

        # Load pretrained ResNet18 architecture

        if pretrained:

            weights = ResNet18_Weights.DEFAULT

        else:

            weights = None

        self.model = resnet18(weights=weights)

        # Get the number of input features
        # from the original fully connected layer

        input_features = self.model.fc.in_features

        # Replace the original 1000-class
        # ImageNet classification layer

        self.model.fc = nn.Linear(
            input_features,
            num_classes
        )

        # Freeze the pretrained backbone
        # and train only the new classification layer

        if freeze_backbone:

            for parameter in self.model.parameters():

                parameter.requires_grad = False

            for parameter in self.model.fc.parameters():

                parameter.requires_grad = True

    # --------------------------------------------------
    # 3. FORWARD PROPAGATION
    # --------------------------------------------------

    def forward(self, x):

        output = self.model(x)

        return output

    # --------------------------------------------------
    # 4. UNFREEZE FINAL RESNET LAYER
    # --------------------------------------------------

    def unfreeze_layer4(self):

        # Enable training of the final residual block

        for parameter in self.model.layer4.parameters():

            parameter.requires_grad = True

        # Keep the classification layer trainable

        for parameter in self.model.fc.parameters():

            parameter.requires_grad = True

        print("\nResNet18 layer4 has been unfrozen.")

        print("Classification layer remains trainable.")

    # --------------------------------------------------
    # 5. COUNT MODEL PARAMETERS
    # --------------------------------------------------

    def count_parameters(self):

        total_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return total_parameters, trainable_parameters


# --------------------------------------------------
# 6. MODEL VERIFICATION
# --------------------------------------------------

def main():

    print("=" * 60)

    print("       MALARIA RESNET18 MODEL VERIFICATION")

    print("=" * 60)

    # Create ResNet18 model

    model = MalariaResNet18(
        num_classes=2,
        pretrained=True,
        freeze_backbone=True
    )

    print("\nResNet18 model created successfully.")

    # Display model architecture

    print("\nModel architecture:")

    print(model)

    # Count parameters

    total, trainable = model.count_parameters()

    print("\nMODEL PARAMETERS")

    print("Total parameters:", f"{total:,}")

    print("Trainable parameters:", f"{trainable:,}")

    # Create a sample input batch

    sample_input = torch.randn(
        8,
        3,
        160,
        160
    )

    # Perform forward propagation

    model.eval()

    with torch.no_grad():

        output = model(sample_input)

    print("\nFORWARD PROPAGATION VERIFICATION")

    print(
        "Input shape:",
        tuple(sample_input.shape)
    )

    print(
        "Output shape:",
        tuple(output.shape)
    )

    print("\nUNFREEZING FINAL RESNET LAYER")

    model.unfreeze_layer4()

    total, trainable = model.count_parameters()

    print(
        "Trainable parameters after unfreezing:",
        f"{trainable:,}"
    )

    print("\n" + "=" * 60)

    print("RESNET18 MODEL VERIFICATION SUCCESSFUL!")

    print("=" * 60)


if __name__ == "__main__":

    main()
