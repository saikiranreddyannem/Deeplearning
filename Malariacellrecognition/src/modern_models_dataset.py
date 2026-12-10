
import json
import random

from pathlib import Path
from collections import Counter

import torch

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREPROCESSING_DIR = (
    PROJECT_ROOT / "results" / "preprocessing"
)

SUBSET_SPLIT_FILE = (
    PREPROCESSING_DIR / "modern_models_dataset_split.json"
)

DATALOADER_SUMMARY_FILE = (
    PREPROCESSING_DIR / "modern_models_dataloader_summary.json"
)

CLASS_TO_INDEX = {
    "Parasitized": 0,
    "Uninfected": 1
}

INDEX_TO_CLASS = {
    0: "Parasitized",
    1: "Uninfected"
}

IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 0
RANDOM_SEED = 42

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
# 2. RANDOM SEED CONFIGURATION
# ==========================================================

def set_random_seed(seed=RANDOM_SEED):

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==========================================================
# 3. LOAD DATASET SUBSET
# ==========================================================

def load_dataset_split():

    if not SUBSET_SPLIT_FILE.is_file():

        raise FileNotFoundError(
            f"Dataset subset file not found:\n"
            f"{SUBSET_SPLIT_FILE}\n"
            f"Execute subset_dataset.py first."
        )

    with SUBSET_SPLIT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    for partition in (
        "train",
        "validation",
        "test"
    ):

        if partition not in dataset:

            raise ValueError(
                f"Missing partition: {partition}"
            )

        if not isinstance(dataset[partition], list):

            raise ValueError(
                f"Invalid partition: {partition}"
            )

        if len(dataset[partition]) == 0:

            raise ValueError(
                f"Empty partition: {partition}"
            )

    return dataset


# ==========================================================
# 4. IMAGE TRANSFORMATIONS
# ==========================================================

def get_train_transform(
    image_size=IMAGE_SIZE,
    augment=True
):

    operations = [

        transforms.Resize(
            (image_size, image_size)
        )
    ]

    if augment:

        operations.extend([

            transforms.RandomHorizontalFlip(
                p=0.5
            ),

            transforms.RandomVerticalFlip(
                p=0.5
            ),

            transforms.RandomRotation(
                degrees=15,
                interpolation=transforms.InterpolationMode.BILINEAR
            )
        ])

    operations.extend([

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])

    return transforms.Compose(operations)


def get_evaluation_transform(
    image_size=IMAGE_SIZE
):

    return transforms.Compose([

        transforms.Resize(
            (image_size, image_size)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


# ==========================================================
# 5. CUSTOM PYTORCH DATASET
# ==========================================================

class ModernMalariaDataset(Dataset):

    def __init__(
        self,
        records,
        transform=None
    ):

        self.records = records

        self.transform = transform

        for record in self.records:

            if "path" not in record:

                raise ValueError(
                    "Dataset record missing image path"
                )

            if record.get("label") not in CLASS_TO_INDEX:

                raise ValueError(
                    f"Invalid class label: {record}"
                )

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image_path = (
            PROJECT_ROOT / record["path"]
        )

        class_name = record["label"]

        label = CLASS_TO_INDEX[class_name]

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Load image and convert to RGB

        with Image.open(image_path) as source:

            image = source.convert("RGB")

        # Apply image preprocessing

        if self.transform is not None:

            image = self.transform(image)

        return image, label

    def get_class_distribution(self):

        counts = Counter(

            record["label"]

            for record in self.records
        )

        return {

            "Parasitized": counts.get(
                "Parasitized", 0
            ),

            "Uninfected": counts.get(
                "Uninfected", 0
            )
        }


# ==========================================================
# 6. CREATE PYTORCH DATASETS
# ==========================================================

def create_datasets(
    image_size=IMAGE_SIZE,
    augment=True
):

    dataset_split = load_dataset_split()

    train_dataset = ModernMalariaDataset(

        records=dataset_split["train"],

        transform=get_train_transform(
            image_size=image_size,
            augment=augment
        )
    )

    validation_dataset = ModernMalariaDataset(

        records=dataset_split["validation"],

        transform=get_evaluation_transform(
            image_size=image_size
        )
    )

    test_dataset = ModernMalariaDataset(

        records=dataset_split["test"],

        transform=get_evaluation_transform(
            image_size=image_size
        )
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset
    )


# ==========================================================
# 7. CREATE DATA LOADERS
# ==========================================================

def get_dataloaders(
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    augment=True,
    train_shuffle=True,
    num_workers=NUM_WORKERS
):

    set_random_seed()

    (
        train_dataset,
        validation_dataset,
        test_dataset
    ) = create_datasets(

        image_size=image_size,

        augment=augment
    )

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    # Training data loader

    train_loader = DataLoader(

        train_dataset,

        batch_size=batch_size,

        shuffle=train_shuffle,

        num_workers=num_workers,

        pin_memory=False,

        drop_last=False,

        generator=generator
    )

    # Validation data loader

    validation_loader = DataLoader(

        validation_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=num_workers,

        pin_memory=False,

        drop_last=False
    )

    # Testing data loader

    test_loader = DataLoader(

        test_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=num_workers,

        pin_memory=False,

        drop_last=False
    )

    return (
        train_loader,
        validation_loader,
        test_loader
    )


# ==========================================================
# 8. FEATURE EXTRACTION DATA LOADERS
# ==========================================================

def get_feature_extraction_dataloaders(
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
):

    # Deterministic preprocessing is required
    # when caching pretrained image features.

    return get_dataloaders(

        image_size=image_size,

        batch_size=batch_size,

        augment=False,

        train_shuffle=False,

        num_workers=NUM_WORKERS
    )


# ==========================================================
# 9. VERIFY DATA LOADER
# ==========================================================

def verify_dataloader(
    name,
    dataloader,
    image_size=IMAGE_SIZE
):

    images, labels = next(iter(dataloader))

    expected_shape = (
        3,
        image_size,
        image_size
    )

    if tuple(images.shape[1:]) != expected_shape:

        raise ValueError(
            f"Invalid image shape: {images.shape}"
        )

    if images.dtype != torch.float32:

        raise ValueError(
            f"Invalid image datatype: {images.dtype}"
        )

    if labels.dtype != torch.int64:

        raise ValueError(
            f"Invalid label datatype: {labels.dtype}"
        )

    if not torch.isfinite(images).all().item():

        raise ValueError(
            "Images contain NaN or infinite values"
        )

    if not ((labels >= 0) & (labels <= 1)).all().item():

        raise ValueError(
            "Invalid class labels detected"
        )

    print("\n" + "-" * 65)

    print(name.upper())

    print("-" * 65)

    print(
        "Total images       :",
        len(dataloader.dataset)
    )

    print(
        "Total batches      :",
        len(dataloader)
    )

    print(
        "Image batch shape  :",
        images.shape
    )

    print(
        "Label batch shape  :",
        labels.shape
    )

    print(
        "Image datatype     :",
        images.dtype
    )

    print(
        "Label datatype     :",
        labels.dtype
    )

    print(
        "Minimum pixel value:",
        round(images.min().item(), 4)
    )

    print(
        "Maximum pixel value:",
        round(images.max().item(), 4)
    )

    print(
        "Class distribution :",
        dataloader.dataset.get_class_distribution()
    )

    print(
        "Sample labels      :",
        labels.tolist()
    )

    print("Batch verification : PASSED")

    return {

        "total_images": len(
            dataloader.dataset
        ),

        "total_batches": len(
            dataloader
        ),

        "image_batch_shape": list(
            images.shape
        ),

        "label_batch_shape": list(
            labels.shape
        ),

        "image_dtype": str(
            images.dtype
        ),

        "label_dtype": str(
            labels.dtype
        ),

        "class_distribution": (
            dataloader.dataset.get_class_distribution()
        ),

        "minimum_pixel_value": round(
            images.min().item(), 4
        ),

        "maximum_pixel_value": round(
            images.max().item(), 4
        ),

        "verification": "passed"
    }


# ==========================================================
# 10. SAVE DATA LOADER SUMMARY
# ==========================================================

def save_summary(summary):

    PREPROCESSING_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    with DATALOADER_SUMMARY_FILE.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4
        )

    print("\nSummary saved to:")

    print(DATALOADER_SUMMARY_FILE)


# ==========================================================
# 11. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print("MODERN MALARIA MODELS - DATA LOADER")

    print("=" * 65)

    set_random_seed()

    print("\nConfiguration:")

    print("Image size   :", IMAGE_SIZE)

    print("Batch size   :", BATCH_SIZE)

    print("Workers      :", NUM_WORKERS)

    print("Random seed  :", RANDOM_SEED)

    print("Normalization: ImageNet")

    print("Mean         :", IMAGENET_MEAN)

    print("Std          :", IMAGENET_STD)

    print("Class mapping:", CLASS_TO_INDEX)

    print("\nCreating data loaders...")

    (
        train_loader,
        validation_loader,
        test_loader
    ) = get_dataloaders()

    # Verify training batch

    train_summary = verify_dataloader(

        "Training",

        train_loader
    )

    # Verify validation batch

    validation_summary = verify_dataloader(

        "Validation",

        validation_loader
    )

    # Verify testing batch

    test_summary = verify_dataloader(

        "Testing",

        test_loader
    )

    # Verify deterministic feature extraction

    print("\nChecking feature extraction loader...")

    (
        feature_train_loader,
        feature_val_loader,
        feature_test_loader
    ) = get_feature_extraction_dataloaders()

    first_images, first_labels = next(
        iter(feature_train_loader)
    )

    second_images, second_labels = next(
        iter(feature_train_loader)
    )

    deterministic = (

        torch.equal(
            first_images,
            second_images
        )

        and

        torch.equal(
            first_labels,
            second_labels
        )
    )

    if not deterministic:

        raise RuntimeError(
            "Feature extraction loader is not deterministic"
        )

    print(
        "Deterministic preprocessing:",
        deterministic
    )

    # Prepare summary

    summary = {

        "models": [

            "EfficientNet-B0",

            "ConvNeXt-Tiny"
        ],

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "num_workers": NUM_WORKERS,

        "random_seed": RANDOM_SEED,

        "class_to_index": CLASS_TO_INDEX,

        "normalization": {

            "type": "ImageNet",

            "mean": IMAGENET_MEAN,

            "std": IMAGENET_STD
        },

        "training_augmentation": {

            "horizontal_flip": True,

            "vertical_flip": True,

            "random_rotation": 15
        },

        "feature_extraction_augmentation": False,

        "feature_extraction_deterministic": deterministic,

        "train": train_summary,

        "validation": validation_summary,

        "test": test_summary
    }

    save_summary(summary)

    print("\n" + "=" * 65)

    print("DATA LOADER VERIFICATION COMPLETED SUCCESSFULLY")

    print("=" * 65)


# ==========================================================
# 12. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
