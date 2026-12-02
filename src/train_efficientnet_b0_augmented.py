"""Train EfficientNet-B0 with APTOS plus validated IDRiD minority images.

The APTOS holdout is fixed before adding external data and is never augmented.
External IDRiD images are used only in the training set.
"""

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
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
APTOS_CSV = ROOT / "data/raw/train.csv"
APTOS_IMAGES = ROOT / "data/raw/gaussian_filtered_images/gaussian_filtered_images"
EXTERNAL_MANIFEST = ROOT / "data/processed/idrid_minority/manifest.csv"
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


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class MixedDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        path = Path(row.image_path)
        if not path.exists():
            raise FileNotFoundError(f"Training image is missing: {path}")
        return self.transform(Image.open(path).convert("RGB")), int(row.diagnosis)


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(labels, predictions, weights="quadratic")
        ),
        "recalls": recall_score(
            labels, predictions, labels=range(5), average=None
        ).round(6).tolist(),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=range(5)
        ).tolist(),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    labels = []
    probabilities = []
    for images, target in loader:
        logits = model(images.to(DEVICE))
        labels.append(target.numpy())
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return metrics(np.concatenate(labels), np.concatenate(probabilities))


def main() -> None:
    seed_everything()
    if not EXTERNAL_MANIFEST.exists():
        raise FileNotFoundError(
            f"Run prepare_external_idrid.py first: {EXTERNAL_MANIFEST}"
        )

    aptos = pd.read_csv(APTOS_CSV)
    train_frame, holdout = train_test_split(
        aptos,
        test_size=0.2,
        stratify=aptos["diagnosis"],
        random_state=SEED,
    )
    train_frame = train_frame.copy()
    train_frame["image_path"] = train_frame.apply(
        lambda row: str(
            APTOS_IMAGES / FOLDERS[int(row.diagnosis)] / f"{row.id_code}.png"
        ),
        axis=1,
    )

    external = pd.read_csv(EXTERNAL_MANIFEST)
    external["image_path"] = external.apply(
        lambda row: str(
            ROOT / "data/processed/idrid_minority" / row.class_name
            / f"{row.id_code}.jpg"
        ),
        axis=1,
    )
    combined = pd.concat(
        [train_frame[["id_code", "diagnosis", "image_path"]], external],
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
    holdout = holdout.copy()
    holdout["image_path"] = holdout.apply(
        lambda row: str(
            APTOS_IMAGES / FOLDERS[int(row.diagnosis)] / f"{row.id_code}.png"
        ),
        axis=1,
    )
    train_loader = DataLoader(
        MixedDataset(combined, train_transform),
        BATCH_SIZE,
        shuffle=True,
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

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    model.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best = None
    history = []

    print(
        f"Device={DEVICE} | APTOS train={len(train_frame)} | "
        f"external={len(external)} | holdout={len(holdout)}"
    )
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
            f"Epoch {epoch:02d}/{EPOCHS} | accuracy={result['accuracy']:.4f} | "
            f"balanced={result['balanced_accuracy']:.4f} | "
            f"macro_f1={result['macro_f1']:.4f} | "
            f"qwk={result['quadratic_weighted_kappa']:.4f}"
        )
        if best is None or result["balanced_accuracy"] > best["balanced_accuracy"]:
            best = result
            CHECKPOINT_DIR.mkdir(exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "metrics": result,
                    "epoch": epoch,
                    "external_manifest": str(EXTERNAL_MANIFEST),
                },
                CHECKPOINT_DIR / "efficientnet_b0_augmented_best.pth",
            )

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(
        [
            {
                key: value
                for key, value in result.items()
                if key not in {"recalls", "confusion_matrix"}
            }
            for result in history
        ]
    ).to_csv(
        OUTPUT_DIR / "efficientnet_b0_augmented_history.csv", index=False
    )
    print(f"Best holdout metrics: {best}")


if __name__ == "__main__":
    main()
