import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

DATA_PERCENT = 5
EPOCHS = 5
LR = 0.001
BATCH_SIZE = 64


def load_data():
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train = datasets.MNIST(
        "./data", train=True,
        download=True, transform=tfm
    )
    test = datasets.MNIST(
        "./data", train=False,
        download=True, transform=tfm
    )

    n_train = int(len(train) * DATA_PERCENT / 100)
    n_test = int(len(test) * DATA_PERCENT / 100)

    print(f"Training images: {n_train}, Testing images: {n_test}")

    train_loader = DataLoader(
        Subset(train, range(n_train)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        Subset(test, range(n_test)),
        batch_size=BATCH_SIZE, shuffle=False
    )

    return train_loader, test_loader


def build_model():
    return nn.Sequential(
        nn.Flatten(),          # 28x28 -> 784
        nn.Linear(784, 128),   # hidden layer
        nn.ReLU(),
        nn.Linear(128, 10)     # 10 digit scores
    )


def train(model, train_loader):
    loss_fn = nn.CrossEntropyLoss()
    losses, accs = [], []

    for epoch in range(1, EPOCHS + 1):
        total_loss, correct, total = 0, 0, 0

        for images, labels in train_loader:
            outputs = model(images)          # forward
            loss = loss_fn(outputs, labels)  # loss

            model.zero_grad()                # clear old gradients
            loss.backward()                  # compute gradients

            with torch.no_grad():
                for p in model.parameters():
                    p -= LR * p.grad

            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

        losses.append(total_loss / total)
        accs.append(correct / total)

        # This is the gradient norm from the final batch of the epoch.
        grad_norm = model[1].weight.grad.norm().item()
        print(
            f"Epoch {epoch}: loss={losses[-1]:.4f} "
            f"acc={accs[-1]:.4f} "
            f"hidden-layer grad norm={grad_norm:.4f}"
        )

    return losses, accs


def evaluate(model, test_loader):
    preds, labels = [], []

    with torch.no_grad():
        for x, y in test_loader:
            preds.append(model(x).argmax(1))
            labels.append(y)
            # Images are not retained; they are not needed for these metrics.

    preds, labels = torch.cat(preds), torch.cat(labels)

    print(f"Test accuracy: {(preds == labels).float().mean().item():.4f}")
    print(classification_report(labels, preds, digits=3))
    return preds, labels


def plot_training(losses, accs):
    plt.figure(figsize=(9, 3.5))

    plt.subplot(1, 2, 1)
    plt.plot(losses, marker="o")
    plt.title("Training loss")
    plt.xlabel("Epoch")

    plt.subplot(1, 2, 2)
    plt.plot(accs, marker="o", color="green")
    plt.title("Training accuracy")
    plt.xlabel("Epoch")

    plt.tight_layout()
    plt.show()


def plot_confusion(labels, preds):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.colorbar()
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(42)

    train_loader, test_loader = load_data()       # Module 1
    model = build_model()                         # Module 2
    losses, accs = train(model, train_loader)     # Module 3
    preds, labels = evaluate(model, test_loader)  # Module 4

    plot_training(losses, accs)                   # Module 5
    plot_confusion(labels, preds)

    torch.save(model.state_dict(), "mnist_mlp.pth")
    print("Model saved to mnist_mlp.pth")


