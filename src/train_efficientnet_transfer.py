"""Pretrained transfer-learning baseline for APTOS DR classification.

This experiment is intentionally separate from the RMT-T training script.
It preserves the natural validation distribution for accuracy and reports
screening thresholds separately for Any-DR and referable DR.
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
IMG_SIZE = 224
EPOCHS = 20
BATCH_SIZE = 32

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
        image = self.transform(Image.open(path).convert("RGB"))
        return image, int(row.diagnosis)


def metrics(labels, probabilities):
    predictions = probabilities.argmax(axis=1)
    recalls = recall_score(labels, predictions, labels=range(5), average=None, zero_division=0)
    any_score = 1.0 - probabilities[:, 0]
    ref_score = probabilities[:, 2:].sum(axis=1)

    def best_threshold(target, scores, minimum_sensitivity=0.95):
        choices = []
        for threshold in np.linspace(0.05, 0.95, 181):
            predicted = scores >= threshold
            sensitivity = recall_score(target, predicted, zero_division=0)
            specificity = recall_score(~target, ~predicted, zero_division=0)
            if sensitivity >= minimum_sensitivity:
                choices.append((specificity, threshold, sensitivity))
        if choices:
            return max(choices)
        return max(
            (recall_score(target, scores >= threshold, zero_division=0), threshold,
             recall_score(target, scores >= threshold, zero_division=0))
            for threshold in np.linspace(0.05, 0.95, 181)
        )

    any_result = best_threshold(labels > 0, any_score)
    ref_result = best_threshold(labels >= 2, ref_score)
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
        "recalls": recalls,
    }


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    losses = []
    labels = []
    probabilities = []
    for images, target in loader:
        images = images.to(DEVICE, non_blocking=True)
        logits = model(images)
        losses.append(loss_fn(logits, target.to(DEVICE)).item() * len(target))
        labels.append(target.numpy())
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    y = np.concatenate(labels)
    p = np.concatenate(probabilities)
    result = metrics(y, p)
    result["loss"] = sum(losses) / len(y)
    return result


def main():
    seed_everything()
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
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
    train_loader = DataLoader(DRDataset(train_frame, train_transform), BATCH_SIZE,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(DRDataset(val_frame, val_transform), BATCH_SIZE,
                            shuffle=False, num_workers=4, pin_memory=True)

    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    model.to(DEVICE)

    # Mild weighting improves minority recall without the extreme distribution
    # shift caused by inverse-frequency oversampling.
    class_weights = torch.tensor([1.0, 1.1, 1.15, 1.25, 1.25], device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best_accuracy = -1.0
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
        result = evaluate(model, val_loader, loss_fn)
        history.append({k: v for k, v in result.items() if k != "recalls"})
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | accuracy={result['accuracy']:.4f} | "
            f"balanced={result['balanced_accuracy']:.4f} | "
            f"Any-DR sens={result['any_dr_sensitivity']:.4f} | "
            f"Referable sens={result['referable_sensitivity']:.4f}"
        )
        if result["accuracy"] > best_accuracy:
            best_accuracy = result["accuracy"]
            CHECKPOINT_DIR.mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "metrics": result, "epoch": epoch},
                       CHECKPOINT_DIR / "efficientnet_b0_transfer_best.pth")

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "efficientnet_b0_transfer_history.csv", index=False)
    print(f"Best validation accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()
