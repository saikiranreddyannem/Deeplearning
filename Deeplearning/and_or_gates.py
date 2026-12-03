
import torch
import torch.nn as nn

# Input combinations
X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

# Expected outputs
and_y = torch.tensor([[0.0], [0.0], [0.0], [1.0]])
or_y  = torch.tensor([[0.0], [1.0], [1.0], [1.0]])


# Create and train a single-neuron model
def train_gate(target, gate_name):

    model = nn.Linear(2, 1)

    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

    # Training
    for epoch in range(1000):
        predictions = model(X)
        loss = loss_function(predictions, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Testing
    with torch.no_grad():
        predictions = torch.sigmoid(model(X))
        results = (predictions >= 0.5).int()

    print(f"\n{gate_name} GATE RESULTS")
    print("-----------------------")

    for inputs, output in zip(X, results):
        print(f"Input: {inputs.tolist()} Output: {output.item()}")

    return model


# Main program
if __name__ == "__main__":

    torch.manual_seed(42)

    print("AND AND OR GATE USING PYTORCH")

    train_gate(and_y, "AND")
    train_gate(or_y, "OR")

    print("\nBoth gates trained successfully!")
