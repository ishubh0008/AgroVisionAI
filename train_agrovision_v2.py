"""
AgroVision AI - Version 2 CPU-friendly training script

Dataset: PlantVillage raw/color class folders
Split: 70% train, 10% validation, 20% held-out test
Architecture: MobileNetV3-Small with ImageNet pretrained weights
Training: frozen feature extractor + class-balanced sampling

IMPORTANT:
- This script creates a NEW output folder and does not overwrite Version 1.
- PlantVillage-only training does not guarantee performance on arbitrary internet images.
- Keep the held-out test set untouched until final evaluation.
"""

import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# -------------------- Configuration --------------------

SEED = 42
IMAGE_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 3                 # Start with 3 on your CPU laptop
NUM_WORKERS = 0            # Recommended for Windows
LEARNING_RATE = 1e-3

DATA_DIR = Path("data_source/PlantVillage/extracted/raw/color")

# Separate Version 2 output; Version 1 remains untouched.
OUT_DIR = Path("models/agrovision_mobilenetv3_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- Reproducibility --------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
print("Device:", device)
print("Dataset folder:", DATA_DIR.resolve())

if not DATA_DIR.is_dir():
    raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR.resolve()}")

# -------------------- Dataset and class labels --------------------

# Read labels without applying transforms, so the same indices can be
# used with separate training and evaluation transforms.
base_dataset = datasets.ImageFolder(DATA_DIR)
class_names = base_dataset.classes
targets = np.array(base_dataset.targets)
indices = np.arange(len(targets))

if len(class_names) < 2:
    raise RuntimeError("Expected at least two class folders.")

# First reserve 20% for final testing.
trainval_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=SEED,
    stratify=targets,
)

# From the remaining 80%, reserve 12.5% for validation.
# Overall proportions: 70% train, 10% validation, 20% test.
train_idx, val_idx = train_test_split(
    trainval_idx,
    test_size=0.125,
    random_state=SEED,
    stratify=targets[trainval_idx],
)

# -------------------- Image transformations --------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10,
        hue=0.02,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

# Separate ImageFolder instances ensure augmentation is applied only
# to training images, never to validation or test images.
train_full = datasets.ImageFolder(DATA_DIR, transform=train_transform)
eval_full = datasets.ImageFolder(DATA_DIR, transform=eval_transform)

if train_full.classes != eval_full.classes:
    raise RuntimeError("Class order differs between dataset instances.")

train_set = Subset(train_full, train_idx.tolist())
val_set = Subset(eval_full, val_idx.tolist())
test_set = Subset(eval_full, test_idx.tolist())

# -------------------- Class-balanced sampling --------------------

# Calculate each training sample's class from its original dataset index.
train_labels = targets[train_idx]
class_counts = np.bincount(train_labels, minlength=len(class_names))

# Inverse-frequency weights: rarer classes receive greater sampling weight.
class_weights = 1.0 / np.maximum(class_counts, 1)
sample_weights = class_weights[train_labels]

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=len(train_idx),
    replacement=True,
)

train_loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
)
val_loader = DataLoader(
    val_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)
test_loader = DataLoader(
    test_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)

print("Classes:", len(class_names))
print("Total images:", len(base_dataset))
print("Training images (70%):", len(train_set))
print("Validation images (10%):", len(val_set))
print("Held-out test images (20%):", len(test_set))
print("Smallest training class:", int(class_counts.min()))
print("Largest training class:", int(class_counts.max()))

# Save the class distribution used in this experiment.
distribution = {
    name: int(np.sum(targets == class_index))
    for class_index, name in enumerate(class_names)
}
(OUT_DIR / "class_distribution.json").write_text(
    json.dumps(distribution, indent=2),
    encoding="utf-8",
)

# -------------------- Model: transfer learning --------------------

# ImageNet pretrained weights are used as a starting point.
# This is transfer learning, not training the entire network from scratch.
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)

in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, len(class_names))

# Freeze the feature extractor for a CPU-friendly first experiment.
for parameter in model.features.parameters():
    parameter.requires_grad = False

model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4,
)

# -------------------- Evaluation helper --------------------

def evaluate(loader):
    model.eval()
    all_true = []
    all_pred = []
    total_loss = 0.0
    total_items = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_items += labels.size(0)

            all_true.extend(labels.cpu().tolist())
            all_pred.extend(logits.argmax(dim=1).cpu().tolist())

    return {
        "loss": total_loss / max(total_items, 1),
        "accuracy": accuracy_score(all_true, all_pred),
        "macro_f1": f1_score(
            all_true, all_pred, average="macro", zero_division=0
        ),
        "y_true": all_true,
        "y_pred": all_pred,
    }

# -------------------- Training loop --------------------

history = []
best_val_f1 = -1.0
start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    seen = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        seen += labels.size(0)

    val_result = evaluate(val_loader)

    epoch_result = {
        "epoch": epoch + 1,
        "train_loss": running_loss / max(seen, 1),
        "val_loss": val_result["loss"],
        "val_accuracy": val_result["accuracy"],
        "val_macro_f1": val_result["macro_f1"],
    }
    history.append(epoch_result)
    print(json.dumps(epoch_result))

    # Save only the best checkpoint based on validation macro-F1.
    if val_result["macro_f1"] > best_val_f1:
        best_val_f1 = val_result["macro_f1"]
        torch.save(
            {
                "state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": IMAGE_SIZE,
                "architecture": "mobilenet_v3_small",
                "seed": SEED,
                "split": {
                    "train": 0.70,
                    "validation": 0.10,
                    "test": 0.20,
                },
            },
            OUT_DIR / "best_model.pth",
        )

# -------------------- Final held-out test evaluation --------------------

checkpoint = torch.load(
    OUT_DIR / "best_model.pth",
    map_location=device,
    weights_only=False,
)
model.load_state_dict(checkpoint["state_dict"])

test_result = evaluate(test_loader)

metrics = {
    "experiment": "AgroVision AI Version 2",
    "architecture": "MobileNetV3-Small",
    "initial_weights": "ImageNet pretrained",
    "training_method": "Transfer learning; frozen feature extractor",
    "dataset": "PlantVillage raw/color",
    "seed": SEED,
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "training_images": len(train_set),
    "validation_images": len(val_set),
    "test_images": len(test_set),
    "test_accuracy": test_result["accuracy"],
    "test_macro_f1": test_result["macro_f1"],
    "test_loss": test_result["loss"],
    "elapsed_seconds": time.time() - start_time,
    "class_names": class_names,
    "history": history,
}

(OUT_DIR / "metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8",
)

report = classification_report(
    test_result["y_true"],
    test_result["y_pred"],
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
)
(OUT_DIR / "classification_report.txt").write_text(
    report,
    encoding="utf-8",
)

cm = confusion_matrix(
    test_result["y_true"],
    test_result["y_pred"],
    labels=list(range(len(class_names))),
)

fig, ax = plt.subplots(figsize=(18, 16))
image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
ax.set_title("AgroVision AI V2 - Held-out Test Confusion Matrix")
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_xticks(range(len(class_names)))
ax.set_yticks(range(len(class_names)))
ax.set_xticklabels(class_names, rotation=90, fontsize=6)
ax.set_yticklabels(class_names, fontsize=6)
fig.colorbar(image, ax=ax)
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=160)
plt.close(fig)

print("\nVERSION 2 TRAINING COMPLETE")
print("Test accuracy:", round(test_result["accuracy"], 4))
print("Test macro-F1:", round(test_result["macro_f1"], 4))
print("Saved checkpoint:", OUT_DIR / "best_model.pth")
print("Saved metrics:", OUT_DIR / "metrics.json")
print("Saved report:", OUT_DIR / "classification_report.txt")
print("Saved confusion matrix:", OUT_DIR / "confusion_matrix.png")
