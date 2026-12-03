
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = (
    PROJECT_ROOT
    / "results"
    / "preprocessing"
    / "dataset_split.json"
)

STATS_FILE = (
    PROJECT_ROOT
    / "results"
    / "preprocessing"
    / "normalization_stats.json"
)

CLASS_TO_INDEX = {
    "Parasitized": 0,
    "Uninfected": 1
}

MODEL_CONFIGS = {
    "ann": {
        "image_size": 64,
        "batch_size": 32
    },
    "cnn": {
        "image_size": 128,
        "batch_size": 16
    },
    "resnet18": {
        "image_size": 160,
        "batch_size": 8
    }
}

NUM_WORKERS = 0


# --------------------------------------------------
# 2. IMAGENET NORMALIZATION
# --------------------------------------------------

# Pretrained ResNet18 expects ImageNet normalization.

IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------
# 3. LOAD DATASET SPLIT MANIFEST
# --------------------------------------------------

def load_split_manifest():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset split file not found: {SPLIT_FILE}"
        )

    with open(SPLIT_FILE, "r", encoding="utf-8") as file:
        splits = json.load(file)

    required_splits = ["train", "validation", "test"]

    for split_name in required_splits:

        if split_name not in splits:
            raise ValueError(
                f"Missing dataset split: {split_name}"
            )

        if not splits[split_name]:
            raise ValueError(
                f"The {split_name} split is empty."
            )

    return splits


# --------------------------------------------------
# 4. CUSTOM PYTORCH DATASET CLASS
# --------------------------------------------------

class MalariaDataset(Dataset):

    def __init__(self, records, image_size, mean=None, std=None):

        self.records = records

        self.transform = transforms.Compose([
            transforms.Resize(
                (image_size, image_size),
                antialias=True
            ),
            transforms.ToTensor()
        ])

        self.mean = mean
        self.std = std

        if mean is not None and std is not None:

            self.normalize = transforms.Normalize(
                mean=mean,
                std=std
            )

        else:
            self.normalize = None

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image_path = PROJECT_ROOT / record["path"]

        label_name = record["label"]

        if label_name not in CLASS_TO_INDEX:
            raise ValueError(
                f"Unknown class label: {label_name}"
            )

        # Load image and convert to RGB
        with Image.open(image_path) as image:

            image = image.convert("RGB")

            # Resize and convert to tensor
            image = self.transform(image)

        # Apply normalization
        if self.normalize is not None:

            image = self.normalize(image)

        label = CLASS_TO_INDEX[label_name]

        return image, label


# --------------------------------------------------
# 5. CALCULATE NORMALIZATION STATISTICS
# --------------------------------------------------

def calculate_normalization_stats(train_records):

    print(
        "\nCalculating training dataset "
        "normalization statistics..."
    )

    # Calculate RGB channel statistics using 64x64 images.

    resize_transform = transforms.Compose([
        transforms.Resize(
            (64, 64),
            antialias=True
        ),
        transforms.ToTensor()
    ])

    channel_sum = torch.zeros(
        3,
        dtype=torch.float64
    )

    channel_squared_sum = torch.zeros(
        3,
        dtype=torch.float64
    )

    total_pixels = 0

    for index, record in enumerate(train_records):

        image_path = PROJECT_ROOT / record["path"]

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            tensor = resize_transform(image)

        tensor = tensor.to(torch.float64)

        channel_sum += tensor.sum(dim=(1, 2))

        channel_squared_sum += (
            tensor.pow(2).sum(dim=(1, 2))
        )

        total_pixels += (
            tensor.shape[1] * tensor.shape[2]
        )

        if (index + 1) % 5000 == 0:

            print(
                f"Processed {index + 1}/"
                f"{len(train_records)} images"
            )

    mean = channel_sum / total_pixels

    variance = (
        channel_squared_sum / total_pixels
        - mean.pow(2)
    )

    std = torch.sqrt(
        variance.clamp(min=1e-12)
    )

    statistics = {
        "mean": mean.tolist(),
        "std": std.tolist()
    }

    STATS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        STATS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    print("\nNormalization statistics calculated.")

    print("Mean:", statistics["mean"])

    print(
        "Standard deviation:",
        statistics["std"]
    )

    return statistics


# --------------------------------------------------
# 6. LOAD OR CALCULATE NORMALIZATION STATISTICS
# --------------------------------------------------

def get_normalization_stats(train_records):

    if STATS_FILE.exists():

        print(
            "\nLoading existing normalization statistics..."
        )

        with open(
            STATS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            statistics = json.load(file)

        return statistics

    return calculate_normalization_stats(train_records)


# --------------------------------------------------
# 7. CREATE DATASETS AND DATALOADERS
# --------------------------------------------------

def create_dataloaders(model_name):

    if model_name not in MODEL_CONFIGS:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    splits = load_split_manifest()

    config = MODEL_CONFIGS[model_name]

    image_size = config["image_size"]

    batch_size = config["batch_size"]

    # Select normalization based on model architecture

    if model_name == "resnet18":

        mean = IMAGENET_MEAN

        std = IMAGENET_STD

        print(
            "\nUsing ImageNet normalization for ResNet18."
        )

    else:

        # Use statistics calculated from malaria training images

        statistics = get_normalization_stats(
            splits["train"]
        )

        mean = statistics["mean"]

        std = statistics["std"]

        print(
            "\nUsing malaria dataset normalization."
        )

    print(
        f"\nCreating datasets for: "
        f"{model_name.upper()}"
    )

    print("Image size:", image_size)

    print("Batch size:", batch_size)

    train_dataset = MalariaDataset(
        splits["train"],
        image_size,
        mean,
        std
    )

    validation_dataset = MalariaDataset(
        splits["validation"],
        image_size,
        mean,
        std
    )

    test_dataset = MalariaDataset(
        splits["test"],
        image_size,
        mean,
        std
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    return (
        train_loader,
        validation_loader,
        test_loader
    )


# --------------------------------------------------
# 8. TEST ALL THREE DATASET CONFIGURATIONS
# --------------------------------------------------

def main():

    print("=" * 60)

    print(
        "       MALARIA PYTORCH DATASET AND DATALOADER"
    )

    print("=" * 60)

    for model_name in MODEL_CONFIGS:

        print("\n" + "=" * 60)

        (
            train_loader,
            validation_loader,
            test_loader
        ) = create_dataloaders(model_name)

        # Get one batch to verify the data pipeline

        images, labels = next(iter(train_loader))

        print("\nDATALOADER VERIFICATION")

        print(
            "Training images:",
            len(train_loader.dataset)
        )

        print(
            "Validation images:",
            len(validation_loader.dataset)
        )

        print(
            "Testing images:",
            len(test_loader.dataset)
        )

        print(
            "Image batch shape:",
            tuple(images.shape)
        )

        print(
            "Label batch shape:",
            tuple(labels.shape)
        )

        print(
            "Class labels in batch:",
            labels.unique().tolist()
        )

        print("Data type:", images.dtype)

        print(
            "Minimum pixel value:",
            images.min().item()
        )

        print(
            "Maximum pixel value:",
            images.max().item()
        )

        print(
            f"\n{model_name.upper()} "
            "configuration verified."
        )

    print("\n" + "=" * 60)

    print(
        "ALL DATALOADER CONFIGURATIONS "
        "VERIFIED SUCCESSFULLY!"
    )

    print("=" * 60)


if __name__ == "__main__":

    main()
