
import torch
import torch.nn as nn


class MalariaCNN(nn.Module):

    def __init__(self):
        super(MalariaCNN, self).__init__()

        # Convolutional feature extraction
        self.features = nn.Sequential(

            # Convolution Block 1
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Convolution Block 2
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Convolution Block 3
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, 2)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# Model verification
if __name__ == "__main__":

    model = MalariaCNN()

    # Create a sample batch
    sample_input = torch.randn(16, 3, 128, 128)

    # Forward pass
    output = model(sample_input)

    print("=" * 50)
    print("MALARIA CNN MODEL VERIFICATION")
    print("=" * 50)

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    print("\nCNN model verification successful!")
