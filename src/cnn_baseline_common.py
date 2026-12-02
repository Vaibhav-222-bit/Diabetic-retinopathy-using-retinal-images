"""Shared, non-deployed CNN baseline training utilities."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
APTOS_CSV = ROOT / "data/raw/train.csv"
APTOS_IMAGES = ROOT / "data/raw/gaussian_filtered_images/gaussian_filtered_images"
EXTERNAL_MANIFEST = ROOT / "data/processed/idrid_minority/manifest.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
IMG_SIZE = 224
EPOCHS = 20
BATCH_SIZE = 32
FOLDERS = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class MixedDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = Path(row.image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        return self.transform(Image.open(path).convert("RGB")), int(row.diagnosis)


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def _aptos_path(row):
    return str(
        APTOS_IMAGES / FOLDERS[int(row.diagnosis)] / f"{row.id_code}.png"
    )


def build_data():
    aptos = pd.read_csv(APTOS_CSV)
    train_aptos, holdout = train_test_split(
        aptos, test_size=0.2, stratify=aptos["diagnosis"], random_state=SEED
    )
    train_aptos = train_aptos.copy()
    holdout = holdout.copy()
    train_aptos["image_path"] = train_aptos.apply(_aptos_path, axis=1)
    holdout["image_path"] = holdout.apply(_aptos_path, axis=1)

    external = pd.read_csv(EXTERNAL_MANIFEST).copy()
    external["image_path"] = external.apply(
        lambda row: str(
            ROOT / "data/processed/idrid_minority" / row.class_name
            / f"{row.id_code}.jpg"
        ),
        axis=1,
    )
    train_frame = pd.concat(
        [
            train_aptos[["id_code", "diagnosis", "image_path"]],
            external[["id_code", "diagnosis", "image_path"]],
        ],
        ignore_index=True,
    )
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.12, contrast=0.12, saturation=0.08
            ),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    counts = (
        train_frame["diagnosis"].value_counts().reindex(range(5), fill_value=0)
        .to_numpy()
    )
    weights = train_frame["diagnosis"].map(
        lambda label: 1.0 / counts[int(label)]
    ).to_numpy(dtype=np.float64, copy=True)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        len(weights),
        replacement=True,
    )
    train_loader = DataLoader(
        MixedDataset(train_frame, train_transform),
        BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )
    holdout_loader = DataLoader(
        MixedDataset(holdout, val_transform),
        BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )
    return train_loader, holdout_loader, len(train_frame), len(holdout)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    labels, probabilities = [], []
    for images, target in loader:
        labels.append(target.numpy())
        probabilities.append(
            torch.softmax(model(images.to(DEVICE)).float(), dim=1)
            .cpu().numpy()
        )
    y_true = np.concatenate(labels)
    y_prob = np.concatenate(probabilities)
    y_pred = y_prob.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, y_pred, weights="quadratic")
        ),
        "recalls": recall_score(
            y_true, y_pred, labels=range(5), average=None, zero_division=0
        ).round(6).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(5)).tolist(),
    }


def train_baseline(model_name, model, checkpoint_name):
    seed_everything()
    train_loader, holdout_loader, train_size, holdout_size = build_data()
    model = model.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    root = Path(__file__).resolve().parents[1]
    checkpoint_path = root / "checkpoints" / checkpoint_name
    history_path = root / "outputs" / f"{model_name}_history.csv"
    best = None
    history = []
    print(f"Device={DEVICE} | train={train_size} | holdout={holdout_size}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, target in train_loader:
            images, target = images.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"
            ):
                loss = loss_fn(model(images), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        result = evaluate(model, holdout_loader)
        result["epoch"] = epoch
        history.append(result)
        print(
            f"{model_name} epoch {epoch:02d}/{EPOCHS} | "
            f"accuracy={result['accuracy']:.4f} | "
            f"balanced={result['balanced_accuracy']:.4f}"
        )
        if best is None or result["balanced_accuracy"] > best["balanced_accuracy"]:
            best = result
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "architecture": model_name,
                    "metrics": result,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
    history_path.parent.mkdir(exist_ok=True)
    pd.DataFrame(
        [{k: v for k, v in row.items() if k not in {"recalls", "confusion_matrix"}}
         for row in history]
    ).to_csv(history_path, index=False)
    comparison_path = root / "outputs" / f"{model_name}_comparison.json"
    comparison_path.write_text(
        json.dumps({"architecture": model_name, "best": best, "holdout_size": holdout_size}, indent=2),
        encoding="utf-8",
    )
    print(f"Best metrics: {best}")
