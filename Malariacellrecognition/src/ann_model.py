
import torch
import torch.nn as nn


# --------------------------------------------------
# 1. ANN MODEL CONFIGURATION
# --------------------------------------------------

IMAGE_SIZE = 64
INPUT_CHANNELS = 3

INPUT_FEATURES = IMAGE_SIZE * IMAGE_SIZE * INPUT_CHANNELS

NUM_CLASSES = 2


# --------------------------------------------------
# 2. ANN MODEL ARCHITECTURE
# --------------------------------------------------

class MalariaANN(nn.Module):

    def __init__(self):

        super(MalariaANN, self).__init__()

        self.flatten = nn.Flatten()

        self.network = nn.Sequential(

            # First fully connected layer
            nn.Linear(INPUT_FEATURES, 512),
            nn.ReLU(),

            # Dropout for regularization
            nn.Dropout(0.3),

            # Second fully connected layer
            nn.Linear(512, 128),
            nn.ReLU(),

            nn.Dropout(0.2),

            # Output layer
            nn.Linear(128, NUM_CLASSES)

        )

    def forward(self, x):

        x = self.flatten(x)

        x = self.network(x)

        return x


# --------------------------------------------------
# 3. MODEL VERIFICATION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("          MALARIA ANN MODEL VERIFICATION")
    print("=" * 55)

    # Create ANN model
    model = MalariaANN()

    print("\nANN Architecture:\n")

    print(model)

    # Display parameter count
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nTotal parameters:", total_parameters)

    print("Trainable parameters:", trainable_parameters)

    # Create a sample batch
    sample_input = torch.randn(32, 3, 64, 64)

    print("\nInput shape:", tuple(sample_input.shape))

    # Perform forward pass
    model.eval()

    with torch.no_grad():

        output = model(sample_input)

    print("Output shape:", tuple(output.shape))

    print("\nExpected output shape: (32, 2)")

    # Verify output dimensions
    assert output.shape == (32, NUM_CLASSES), (
        "ANN output shape verification failed!"
    )

    print("\nANN model verification successful!")

    print("=" * 55)


if __name__ == "__main__":
    main()
