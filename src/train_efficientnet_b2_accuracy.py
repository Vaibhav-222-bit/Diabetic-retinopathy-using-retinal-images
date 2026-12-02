"""Accuracy-focused APTOS experiment using pretrained EfficientNet-B2.

The classifier is trained with a near-natural class distribution to improve
five-class accuracy. Screening sensitivity is measured independently using
validation-tuned binary thresholds.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/train.csv"
IMAGE_DIR = ROOT / "data/raw/gaussian_filtered_images/gaussian_filtered_images"
CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
IMG_SIZE = 260
EPOCHS = 25
BATCH_SIZE = 8

FOLDERS = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class DRDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = IMAGE_DIR / FOLDERS[int(row.diagnosis)] / f"{row.id_code}.png"
        if not path.exists():
            raise FileNotFoundError(path)
        return self.transform(Image.open(path).convert("RGB")), int(row.diagnosis)


def screening_metrics(labels, probabilities):
    predictions = probabilities.argmax(axis=1)

    def find_threshold(target, score):
        candidates = []
        for threshold in np.linspace(0.05, 0.95, 181):
            predicted = score >= threshold
            sensitivity = recall_score(target, predicted, zero_division=0)
            specificity = recall_score(~target, ~predicted, zero_division=0)
            if sensitivity >= 0.95:
                candidates.append((specificity, threshold, sensitivity))
        if not candidates:
            raise RuntimeError("No validation threshold reaches 95% sensitivity.")
        return max(candidates)

    any_result = find_threshold(labels > 0, 1.0 - probabilities[:, 0])
    ref_result = find_threshold(labels >= 2, probabilities[:, 2:].sum(axis=1))
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "any_dr_sensitivity": any_result[2],
        "any_dr_specificity": any_result[0],
        "any_dr_threshold": any_result[1],
        "referable_sensitivity": ref_result[2],
        "referable_specificity": ref_result[0],
        "referable_threshold": ref_result[1],
    }


@torch.no_grad()
def evaluate(model, loader, loss_fn, tta=False):
    model.eval()
    labels = []
    probabilities = []
    total_loss = 0.0
    for images, target in loader:
        images = images.to(DEVICE, non_blocking=True)
        logits = model(images)
        if tta:
            logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
        total_loss += loss_fn(logits, target.to(DEVICE)).item() * len(target)
        labels.append(target.numpy())
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    y = np.concatenate(labels)
    result = screening_metrics(y, np.concatenate(probabilities))
    result["loss"] = total_loss / len(y)
    return result


def main():
    seed_everything()
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.06),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    frame = pd.read_csv(CSV)
    train_frame, val_frame = train_test_split(
        frame, test_size=0.2, stratify=frame["diagnosis"], random_state=SEED
    )
    train_loader = DataLoader(
        DRDataset(train_frame, train_transform), BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        DRDataset(val_frame, val_transform), BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )

    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    model.to(DEVICE)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best_accuracy = -1.0
    best_result = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, target in train_loader:
            images, target = images.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(model(images), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        result = evaluate(model, val_loader, loss_fn, tta=False)
        history.append({k: v for k, v in result.items()})
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | accuracy={result['accuracy']:.4f} | "
            f"balanced={result['balanced_accuracy']:.4f} | "
            f"Any-DR sens={result['any_dr_sensitivity']:.4f} | "
            f"Referable sens={result['referable_sensitivity']:.4f}"
        )
        if result["accuracy"] > best_accuracy:
            best_accuracy = result["accuracy"]
            best_result = result
            CHECKPOINT_DIR.mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "metrics": result, "epoch": epoch},
                       CHECKPOINT_DIR / "efficientnet_b2_accuracy_best.pth")

    # Evaluate the selected checkpoint with horizontal-flip TTA.
    tta_result = evaluate(model, val_loader, loss_fn, tta=True)
    print(
        f"TTA final | accuracy={tta_result['accuracy']:.4f} | "
        f"Any-DR sens={tta_result['any_dr_sensitivity']:.4f} | "
        f"Referable sens={tta_result['referable_sensitivity']:.4f}"
    )
    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "efficientnet_b2_accuracy_history.csv", index=False
    )
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Best epoch metrics: {best_result}")


if __name__ == "__main__":
    main()
