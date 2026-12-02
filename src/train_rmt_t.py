"""
Self-contained RMT-T training script for APTOS diabetic retinopathy.

Project layout expected:
DR_Project/
├── data/raw/train.csv
├── data/raw/gaussian_filtered_images/gaussian_filtered_images/
└── external/RMT/classfication_release/RMT.py

Run from project root:
    python src/train_rmt_t.py

Features:
- RMT-T (official RMT implementation; source calls this configuration RMT_T3)
- 224x224 images
- 5-class APTOS DR classification
- Stratified 80/20 train/validation split
- Class-balanced WeightedRandomSampler for training
- Batch size 16
- FP16 mixed precision
- AdamW
- Cosine learning-rate schedule
- Checkpointing
- Accuracy, macro F1, balanced accuracy
- Per-class recall
- Confusion matrix
- Quadratic Weighted Kappa (QWK)
"""

import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    cohen_kappa_score,
)

# CONFIG


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = PROJECT_ROOT / "data/raw/train.csv"
IMAGE_DIR = (
    PROJECT_ROOT
    / "data/raw/gaussian_filtered_images/gaussian_filtered_images"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMG_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 5
NUM_WORKERS = 4

VAL_SIZE = 0.20
SEED = 42

EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05

CLASS_NAMES = [
    "No_DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferate_DR",
]

LABEL_TO_FOLDER = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferate_DR",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility is useful for the experiment record.
    # benchmark/performance can be slightly affected.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET
# ============================================================

class DRDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True).copy()
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image_id = str(row["id_code"])
        label = int(row["diagnosis"])

        folder = LABEL_TO_FOLDER[label]
        image_path = self.image_dir / folder / f"{image_id}.png"

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ============================================================
# TRANSFORMS
# ============================================================

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10,
        hue=0.02,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# RMT-T MODEL
# ============================================================

RMT_PATH = PROJECT_ROOT / "external/RMT/classfication_release"
sys.path.insert(0, str(RMT_PATH))

from RMT import VisRetNet


def create_rmt_t(num_classes=5):
    """
    Official RMT-T configuration.

    The repository source exposes this architecture through
    the RMT_T3 configuration rather than the README's RMT-T name.
    """
    return VisRetNet(
        embed_dims=[64, 128, 256, 512],
        depths=[2, 2, 8, 2],
        num_heads=[4, 4, 8, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[4, 4, 6, 6],
        mlp_ratios=[3, 3, 3, 3],
        drop_path_rate=0.1,
        chunkwise_recurrents=[True, True, False, False],
        layerscales=[False, False, False, False],
        num_classes=num_classes,
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    recalls = recall_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
    )

    qwk = cohen_kappa_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        weights="quadratic",
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "recalls": recalls,
        "confusion_matrix": cm,
        "qwk": qwk,
    }


def print_metrics(metrics, epoch, loss, prefix="Validation"):
    print(f"\n{prefix} — Epoch {epoch}")
    print("-" * 65)
    print(f"Loss:              {loss:.4f}")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"QWK:               {metrics['qwk']:.4f}")

    print("\nPer-class recall:")
    for class_name, recall in zip(CLASS_NAMES, metrics["recalls"]):
        print(f"  {class_name:<20} {recall:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
):
    model.train()

    running_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / total_samples


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    running_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(images)
            loss = criterion(logits, labels)

        predictions = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

    val_loss = running_loss / total_samples

    metrics = calculate_metrics(
        np.asarray(all_labels),
        np.asarray(all_predictions),
    )

    return val_loss, metrics


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    metrics,
    train_loss,
    val_loss,
    train_indices,
    val_indices,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "metrics": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "qwk": metrics["qwk"],
            "recalls": metrics["recalls"].tolist(),
            "confusion_matrix": metrics["confusion_matrix"].tolist(),
        },
        "class_names": CLASS_NAMES,
        "seed": SEED,
        "train_indices": train_indices,
        "val_indices": val_indices,
    }

    torch.save(checkpoint, path)


# ============================================================
# MAIN
# ============================================================

def main():
    seed_everything(SEED)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("RMT-T — APTOS DIABETIC RETINOPATHY TRAINING")
    print("=" * 75)

    print(f"Device:       {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU:          {torch.cuda.get_device_name(0)}")
        print(f"CUDA:         {torch.version.cuda}")

    print(f"Dataset CSV:  {CSV_PATH}")
    print(f"Image folder: {IMAGE_DIR}")
    print(f"Batch size:   {BATCH_SIZE}")
    print(f"Epochs:       {EPOCHS}")
    print(f"FP16 AMP:     {DEVICE.type == 'cuda'}")
    print()

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    df = pd.read_csv(CSV_PATH)

    required_columns = {"id_code", "diagnosis"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required CSV columns: {sorted(missing_columns)}"
        )

    df["diagnosis"] = df["diagnosis"].astype(int)

    print(f"Total images: {len(df)}")

    # --------------------------------------------------------
    # Stratified validation split
    # --------------------------------------------------------

    train_df, val_df = train_test_split(
        df,
        test_size=VAL_SIZE,
        stratify=df["diagnosis"],
        random_state=SEED,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    print(f"Training:     {len(train_df)}")
    print(f"Validation:   {len(val_df)}")

    print("\nTraining class distribution:")
    print(train_df["diagnosis"].value_counts().sort_index())

    print("\nValidation class distribution:")
    print(val_df["diagnosis"].value_counts().sort_index())

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = DRDataset(
        train_df,
        IMAGE_DIR,
        transform=TRAIN_TRANSFORM,
    )

    val_dataset = DRDataset(
        val_df,
        IMAGE_DIR,
        transform=VAL_TRANSFORM,
    )

    # --------------------------------------------------------
    # Class-balanced sampler
    #
    # Weight each training sample by inverse frequency of its
    # class. This changes sampling probability without changing
    # the validation distribution.
    # --------------------------------------------------------

    class_counts = (
        train_df["diagnosis"]
        .value_counts()
        .sort_index()
        .reindex(range(NUM_CLASSES), fill_value=0)
        .to_numpy()
    )

    if np.any(class_counts == 0):
        raise ValueError(
            f"At least one class is missing from training split: {class_counts}"
        )

    class_weights = 1.0 / class_counts
    sample_weights = train_df["diagnosis"].map(
        lambda label: class_weights[int(label)]
    ).to_numpy(dtype=np.float64)

    sample_weights = torch.DoubleTensor(sample_weights.copy())

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_rmt_t(NUM_CLASSES).to(DEVICE)

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print(f"\nRMT-T parameters: {parameter_count / 1e6:.2f}M")

    # --------------------------------------------------------
    # Loss / optimizer / scheduler
    #
    # We use class-balanced sampling, so we deliberately do
    # NOT also apply inverse-frequency class weights to CE.
    # Doing both would over-correct the minority classes.
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda"),
    )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_macro_f1 = -float("inf")
    best_epoch = -1

    history = []

    train_indices = train_df.index.tolist()
    val_indices = val_df.index.tolist()

    print("\nStarting training...")
    print("=" * 75)

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            DEVICE,
        )

        val_loss, metrics = validate(
            model,
            val_loader,
            criterion,
            DEVICE,
        )

        scheduler.step()

        epoch_time = time.perf_counter() - epoch_start

        print(
            f"\nEpoch {epoch:02d}/{EPOCHS} | "
            f"LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Macro F1 {metrics['macro_f1']:.4f} | "
            f"Bal Acc {metrics['balanced_accuracy']:.4f} | "
            f"QWK {metrics['qwk']:.4f} | "
            f"Time {epoch_time:.1f}s"
        )

        print("Per-class recall:")
        for class_name, recall in zip(
            CLASS_NAMES,
            metrics["recalls"],
        ):
            print(f"  {class_name:<20}: {recall:.4f}")

        print("Confusion matrix:")
        print(metrics["confusion_matrix"])

        # ----------------------------------------------------
        # Save latest checkpoint every epoch
        # ----------------------------------------------------

        latest_path = CHECKPOINT_DIR / "rmt_t_latest.pth"

        save_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            metrics,
            train_loss,
            val_loss,
            train_indices,
            val_indices,
        )

        # ----------------------------------------------------
        # Save best checkpoint based on macro F1
        # ----------------------------------------------------

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_epoch = epoch

            best_path = CHECKPOINT_DIR / "rmt_t_best.pth"

            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                metrics,
                train_loss,
                val_loss,
                train_indices,
                val_indices,
            )

            print(
                f"*** New BEST model saved: "
                f"Macro F1 = {best_macro_f1:.4f} ***"
            )

        history.append({
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "qwk": metrics["qwk"],
            **{
                f"recall_{name}": float(recall)
                for name, recall in zip(CLASS_NAMES, metrics["recalls"])
            },
        })

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)
    history_path = OUTPUT_DIR / "rmt_t_training_history.csv"
    history_df.to_csv(history_path, index=False)

    print("\n" + "=" * 75)
    print("TRAINING COMPLETE")
    print("=" * 75)
    print(f"Best epoch:       {best_epoch}")
    print(f"Best Macro F1:    {best_macro_f1:.4f}")
    print(f"Best checkpoint:  {CHECKPOINT_DIR / 'rmt_t_best.pth'}")
    print(f"Latest checkpoint:{CHECKPOINT_DIR / 'rmt_t_latest.pth'}")
    print(f"History:          {history_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()
