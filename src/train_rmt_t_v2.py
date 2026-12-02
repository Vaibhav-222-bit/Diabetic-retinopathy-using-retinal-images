"""
RMT-T v2 — High-sensitivity training for APTOS DR classification.

Key changes from v1:
────────────────────
• Focal Loss (γ=2.0)       — focuses learning on hard / misclassified examples
• Sensitivity class weights — extra emphasis on Severe (+50%) & Proliferative (+50%)
• Linear warmup (5 ep)      + cosine annealing over 50 total epochs
• Gradient accumulation ×2  → effective batch size 32
• Gradient clipping          max_norm = 1.0
• Training accuracy          + per-class recall tracked every epoch
• Best model selection       by balanced accuracy (= mean per-class recall)
• Stronger augmentation      vertical flip, wider rotation, heavier colour jitter

Run from project root:
    python src/train_rmt_t_v2.py
"""

import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
)


# ============================================================
# CONFIG
# ============================================================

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
ACCUM_STEPS = 2          # effective batch size = 16 × 2 = 32
NUM_CLASSES = 5
NUM_WORKERS = 4

VAL_SIZE = 0.20
SEED = 42

EPOCHS = 50
WARMUP_EPOCHS = 5
LEARNING_RATE = 2e-4      # higher base LR than v1 (1e-4)
WEIGHT_DECAY = 0.05
MAX_GRAD_NORM = 1.0

# Focal-loss hyper-parameters
FOCAL_GAMMA = 2.0

# Extra weight for disease classes to push sensitivity higher.
# No_DR=1.0  Mild=1.2  Moderate=1.2  Severe=1.5  Proliferative=1.5
SENSITIVITY_WEIGHTS = [1.0, 1.2, 1.2, 1.5, 1.5]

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
# TRANSFORMS  (stronger augmentation for v2)
# ============================================================

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.20,
        contrast=0.20,
        saturation=0.15,
        hue=0.03,
    ),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05),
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

from RMT import VisRetNet  # type: ignore[import-not-found]


def create_rmt_t(num_classes=5):
    """Official RMT-T (RMT_T3) configuration."""
    return VisRetNet(
        embed_dims=[64, 128, 256, 512],
        depths=[2, 2, 8, 2],
        num_heads=[4, 4, 8, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[4, 4, 6, 6],
        mlp_ratios=[3, 3, 3, 3],
        drop_path_rate=0.15,          # slightly higher for regularization
        chunkwise_recurrents=[True, True, False, False],
        layerscales=[False, False, False, False],
        num_classes=num_classes,
    )


# ============================================================
# FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):
    """
    Multi-class focal loss (Lin et al., 2017).

    FL(p_t) = -α_t · (1 − p_t)^γ · log(p_t)

    When γ = 0 this reduces to standard weighted cross-entropy.
    Higher γ down-weights easy (well-classified) examples and forces
    the network to focus on hard / minority-class samples.
    """

    def __init__(self, weight=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(self, inputs, targets):
        # Compute pt before applying alpha/class weights. Using weighted CE
        # here changes pt itself and makes the focal modulation inconsistent
        # across classes.
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction="none",
        )

        # p_t = probability assigned to the true class
        pt = torch.exp(-ce_loss)

        # Focal modulation
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.weight is not None:
            focal_loss = focal_loss * self.weight[targets]

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# ============================================================
# LEARNING-RATE SCHEDULE: linear warmup → cosine annealing
# ============================================================

def warmup_cosine_lambda(epoch, warmup_epochs, total_epochs):
    """Returns the LR multiplier for the given epoch."""
    if epoch < warmup_epochs:
        # Linear warmup from 1/warmup_epochs → 1.0
        return (epoch + 1) / warmup_epochs
    # Cosine annealing from 1.0 → ~0
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, probabilities=None):
    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0,
    )

    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    recalls = recall_score(
        y_true, y_pred,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )

    precisions = precision_score(
        y_true, y_pred,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true, y_pred,
        labels=list(range(NUM_CLASSES)),
    )

    qwk = cohen_kappa_score(
        y_true, y_pred,
        labels=list(range(NUM_CLASSES)),
        weights="quadratic",
    )

    # Mean recall of disease classes only (classes 1-4)
    disease_sensitivity = float(np.mean(recalls[1:]))

    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "recalls": recalls,
        "precisions": precisions,
        "confusion_matrix": cm,
        "qwk": qwk,
        "disease_sensitivity": disease_sensitivity,
    }

    if probabilities is not None:
        # Screening metrics are evaluated independently from the five-class
        # argmax. This prevents a mild/moderate prediction from being counted
        # as a missed case when the clinical question is disease detection.
        any_dr_true = y_true > 0
        any_dr_score = 1.0 - probabilities[:, 0]
        referable_true = y_true >= 2
        referable_score = probabilities[:, 2:].sum(axis=1)

        def binary_metrics(targets, scores, threshold=0.5):
            predictions = scores >= threshold
            tp = np.sum(predictions & targets)
            fn = np.sum(~predictions & targets)
            tn = np.sum(~predictions & ~targets)
            fp = np.sum(predictions & ~targets)
            return {
                "sensitivity": float(tp / max(tp + fn, 1)),
                "specificity": float(tn / max(tn + fp, 1)),
            }

        any_metrics = binary_metrics(any_dr_true, any_dr_score)
        referable_metrics = binary_metrics(referable_true, referable_score)
        metrics.update({
            "any_dr_sensitivity": any_metrics["sensitivity"],
            "any_dr_specificity": any_metrics["specificity"],
            "referable_sensitivity": referable_metrics["sensitivity"],
            "referable_specificity": referable_metrics["specificity"],
        })

    return metrics


# ============================================================
# TRAINING — one epoch with gradient accumulation
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    accum_steps=2,
    max_grad_norm=1.0,
):
    model.train()

    running_loss = 0.0
    total_samples = 0
    correct = 0
    all_labels = []
    all_preds = []

    optimizer.zero_grad(set_to_none=True)

    num_batches = len(loader)

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(images)
            loss = criterion(logits, labels) / accum_steps

        scaler.scale(loss).backward()

        # Optimizer step every accum_steps batches, or at end of epoch
        is_accum_step = (batch_idx + 1) % accum_steps == 0
        is_last_batch = (batch_idx + 1) == num_batches

        if is_accum_step or is_last_batch:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=max_grad_norm,
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        # Track metrics (detached, no grad)
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)
            probabilities = torch.softmax(logits.float(), dim=1)
            batch_size = labels.size(0)

            running_loss += loss.item() * accum_steps * batch_size
            correct += (preds == labels).sum().item()
            total_samples += batch_size

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    avg_loss = running_loss / total_samples
    train_acc = correct / total_samples

    train_recalls = recall_score(
        all_labels, all_preds,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )

    return avg_loss, train_acc, train_recalls


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    total_samples = 0
    all_labels = []
    all_preds = []
    all_probabilities = []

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

        preds = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())

    val_loss = running_loss / total_samples

    metrics = calculate_metrics(
        np.asarray(all_labels),
        np.asarray(all_preds),
        np.concatenate(all_probabilities, axis=0),
    )

    return val_loss, metrics


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path, model, optimizer, scheduler, scaler,
    epoch, metrics, train_loss, train_acc, val_loss,
    train_indices, val_indices,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "metrics": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "qwk": metrics["qwk"],
            "disease_sensitivity": metrics["disease_sensitivity"],
            "any_dr_sensitivity": metrics["any_dr_sensitivity"],
            "any_dr_specificity": metrics["any_dr_specificity"],
            "referable_sensitivity": metrics["referable_sensitivity"],
            "referable_specificity": metrics["referable_specificity"],
            "recalls": metrics["recalls"].tolist(),
            "precisions": metrics["precisions"].tolist(),
            "confusion_matrix": metrics["confusion_matrix"].tolist(),
        },
        "class_names": CLASS_NAMES,
        "seed": SEED,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "config": {
            "focal_gamma": FOCAL_GAMMA,
            "sensitivity_weights": SENSITIVITY_WEIGHTS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_epochs": WARMUP_EPOCHS,
            "accum_steps": ACCUM_STEPS,
            "max_grad_norm": MAX_GRAD_NORM,
        },
    }

    torch.save(checkpoint, path)


# ============================================================
# MAIN
# ============================================================

def main():
    seed_everything(SEED)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("RMT-T v2 — HIGH-SENSITIVITY APTOS DR TRAINING")
    print("=" * 80)

    print(f"Device:           {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU:              {torch.cuda.get_device_name(0)}")
        print(f"CUDA:             {torch.version.cuda}")

    print(f"Dataset CSV:      {CSV_PATH}")
    print(f"Image folder:     {IMAGE_DIR}")
    print(f"Batch size:       {BATCH_SIZE}  (effective {BATCH_SIZE * ACCUM_STEPS})")
    print(f"Epochs:           {EPOCHS}  (warmup: {WARMUP_EPOCHS})")
    print(f"Base LR:          {LEARNING_RATE}")
    print(f"Focal γ:          {FOCAL_GAMMA}")
    print(f"Class emphasis:   {SENSITIVITY_WEIGHTS}")
    print(f"Grad accum steps: {ACCUM_STEPS}")
    print(f"Grad clip norm:   {MAX_GRAD_NORM}")
    print(f"FP16 AMP:         {DEVICE.type == 'cuda'}")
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
    train_dist = train_df["diagnosis"].value_counts().sort_index()
    for cls_id, count in train_dist.items():
        pct = count / len(train_df) * 100
        print(f"  {CLASS_NAMES[cls_id]:<20}: {count:>5}  ({pct:.1f}%)")

    print("\nValidation class distribution:")
    val_dist = val_df["diagnosis"].value_counts().sort_index()
    for cls_id, count in val_dist.items():
        pct = count / len(val_df) * 100
        print(f"  {CLASS_NAMES[cls_id]:<20}: {count:>5}  ({pct:.1f}%)")

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = DRDataset(
        train_df, IMAGE_DIR, transform=TRAIN_TRANSFORM,
    )
    val_dataset = DRDataset(
        val_df, IMAGE_DIR, transform=VAL_TRANSFORM,
    )

    # --------------------------------------------------------
    # Class-balanced sampler (inverse-frequency weighting)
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
            f"At least one class missing from training split: {class_counts}"
        )

    inv_freq = 1.0 / class_counts
    sample_weights = train_df["diagnosis"].map(
        lambda label: inv_freq[int(label)]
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

    param_count = sum(p.numel() for p in model.parameters())
    print(f"\nRMT-T parameters: {param_count / 1e6:.2f}M")

    # --------------------------------------------------------
    # Loss — Focal Loss with sensitivity-emphasis weights
    #
    # Balanced sampling equalises class frequency.
    # Focal loss focuses on hard examples (γ = 2).
    # Sensitivity weights give an extra boost to Severe
    # and Proliferative DR classes.
    # --------------------------------------------------------

    class_weight_tensor = torch.tensor(
        SENSITIVITY_WEIGHTS, dtype=torch.float32,
    ).to(DEVICE)

    criterion = FocalLoss(
        weight=class_weight_tensor,
        gamma=FOCAL_GAMMA,
        reduction="mean",
    )

    print(f"Loss:             FocalLoss(γ={FOCAL_GAMMA})")
    print(f"Class weights:    {SENSITIVITY_WEIGHTS}")

    # --------------------------------------------------------
    # Optimizer + LR schedule
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: warmup_cosine_lambda(
            ep, WARMUP_EPOCHS, EPOCHS,
        ),
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(DEVICE.type == "cuda"),
    )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_selection_score = -float("inf")
    best_bal_acc = -float("inf")
    best_disease_sens = -float("inf")
    best_epoch = -1

    history = []

    train_indices = train_df.index.tolist()
    val_indices = val_df.index.tolist()

    print()
    print("=" * 80)
    print("TRAINING STARTS")
    print("=" * 80)

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        # ------ Train ------
        train_loss, train_acc, train_recalls = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            DEVICE,
            accum_steps=ACCUM_STEPS,
            max_grad_norm=MAX_GRAD_NORM,
        )

        # ------ Validate ------
        val_loss, val_metrics = validate(
            model, val_loader, criterion, DEVICE,
        )

        scheduler.step()

        epoch_time = time.perf_counter() - epoch_start

        # ------ Print summary ------
        print(
            f"\nEpoch {epoch:02d}/{EPOCHS} | "
            f"LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} | "
            f"Train Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Val Acc {val_metrics['accuracy']:.4f} | "
            f"Bal Acc {val_metrics['balanced_accuracy']:.4f} | "
            f"Macro F1 {val_metrics['macro_f1']:.4f} | "
            f"QWK {val_metrics['qwk']:.4f} | "
            f"Dis Sens {val_metrics['disease_sensitivity']:.4f} | "
            f"Any-DR Sens {val_metrics['any_dr_sensitivity']:.4f} | "
            f"Ref-DR Sens {val_metrics['referable_sensitivity']:.4f} | "
            f"Time {epoch_time:.1f}s"
        )

        # Training per-class recall
        print("  Train recall: ", end="")
        for name, rec in zip(CLASS_NAMES, train_recalls):
            print(f"{name}={rec:.3f}  ", end="")
        print()

        # Validation per-class recall
        print("  Val   recall: ", end="")
        for name, rec in zip(CLASS_NAMES, val_metrics["recalls"]):
            print(f"{name}={rec:.3f}  ", end="")
        print()

        # Confusion matrix
        print("  Confusion matrix:")
        for row_idx, row in enumerate(val_metrics["confusion_matrix"]):
            print(f"    {CLASS_NAMES[row_idx]:<15}: {row}")

        # ------ Save latest checkpoint ------
        latest_path = CHECKPOINT_DIR / "rmt_t_v2_latest.pth"
        save_checkpoint(
            latest_path, model, optimizer, scheduler, scaler,
            epoch, val_metrics, train_loss, train_acc, val_loss,
            train_indices, val_indices,
        )

        # Select for screening usefulness rather than raw accuracy alone.
        # The binary sensitivity term prioritizes not missing diseased eyes,
        # while balanced accuracy prevents a trivial all-disease classifier.
        selection_score = (
            0.60 * val_metrics["any_dr_sensitivity"]
            + 0.40 * val_metrics["balanced_accuracy"]
        )

        # ------ Save best checkpoint by sensitivity-aware score ------
        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_bal_acc = val_metrics["balanced_accuracy"]
            best_disease_sens = val_metrics["disease_sensitivity"]
            best_epoch = epoch

            best_path = CHECKPOINT_DIR / "rmt_t_v2_best.pth"
            save_checkpoint(
                best_path, model, optimizer, scheduler, scaler,
                epoch, val_metrics, train_loss, train_acc, val_loss,
                train_indices, val_indices,
            )

            print(
                f"  *** NEW BEST — Selection {best_selection_score:.4f} | "
                f"Any-DR Sensitivity {val_metrics['any_dr_sensitivity']:.4f} | "
                f"Bal Acc {best_bal_acc:.4f} ***"
            )

        # ------ History ------
        history.append({
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "balanced_accuracy": val_metrics["balanced_accuracy"],
            "qwk": val_metrics["qwk"],
            "disease_sensitivity": val_metrics["disease_sensitivity"],
            "any_dr_sensitivity": val_metrics["any_dr_sensitivity"],
            "any_dr_specificity": val_metrics["any_dr_specificity"],
            "referable_sensitivity": val_metrics["referable_sensitivity"],
            "referable_specificity": val_metrics["referable_specificity"],
            **{
                f"train_recall_{name}": float(rec)
                for name, rec in zip(CLASS_NAMES, train_recalls)
            },
            **{
                f"val_recall_{name}": float(rec)
                for name, rec in zip(CLASS_NAMES, val_metrics["recalls"])
            },
        })

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)
    history_path = OUTPUT_DIR / "rmt_t_v2_training_history.csv"
    history_df.to_csv(history_path, index=False)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)

    final_train_acc = history[-1]["train_acc"]
    print(f"Final train accuracy:  {final_train_acc:.4f}")
    print(f"Best epoch:            {best_epoch}")
    print(f"Best balanced acc:     {best_bal_acc:.4f}")
    print(f"Best disease sens:     {best_disease_sens:.4f}")
    print(f"Best selection score:   {best_selection_score:.4f}")
    print(f"Best checkpoint:       {CHECKPOINT_DIR / 'rmt_t_v2_best.pth'}")
    print(f"Latest checkpoint:     {CHECKPOINT_DIR / 'rmt_t_v2_latest.pth'}")
    print(f"History:               {history_path}")

    if final_train_acc >= 0.90:
        print("\n✓ Training accuracy target (>90%) ACHIEVED")
    else:
        print(
            f"\n✗ Training accuracy {final_train_acc:.2%} is below 90% target."
            f"  Consider more epochs or tuning hyperparameters."
        )

    print("=" * 80)


if __name__ == "__main__":
    main()
