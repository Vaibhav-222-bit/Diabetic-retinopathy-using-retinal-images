"""Train the official RMT-B-sized configuration on the augmented DR split.

RMT-B corresponds to the repository's 54M-parameter M2 configuration. This
checkpoint is an experiment only; deployment remains explicitly RMT-T until
the RMT-B holdout metrics are reviewed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import create_rmt_b
from train_rmt_t_v2 import (
    ACCUM_STEPS, BATCH_SIZE, CLASS_NAMES, DEVICE, EPOCHS, FOCAL_GAMMA,
    IMAGE_DIR, LABEL_TO_FOLDER, LEARNING_RATE, MAX_GRAD_NORM, NUM_CLASSES,
    NUM_WORKERS, OUTPUT_DIR, SENSITIVITY_WEIGHTS, SEED, TRAIN_TRANSFORM,
    VAL_SIZE, VAL_TRANSFORM, FocalLoss, seed_everything, train_one_epoch,
    validate, warmup_cosine_lambda,
)

APTOS_CSV = ROOT / "data/raw/train.csv"
EXTERNAL_MANIFEST = ROOT / "data/processed/idrid_minority/manifest.csv"
CHECKPOINT = ROOT / "checkpoints/rmt_b_augmented_best.pth"
HISTORY = OUTPUT_DIR / "rmt_b_augmented_training_history.csv"


class MixedDRDataset(Dataset):
    def __init__(self, frame, transform):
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


def aptos_frame(frame):
    frame = frame.copy()
    frame["image_path"] = frame.apply(
        lambda row: str(
            IMAGE_DIR / LABEL_TO_FOLDER[int(row.diagnosis)] / f"{row.id_code}.png"
        ),
        axis=1,
    )
    return frame[["id_code", "diagnosis", "image_path"]]


def main():
    seed_everything(SEED)
    aptos = pd.read_csv(APTOS_CSV)
    train_aptos, holdout = train_test_split(
        aptos, test_size=VAL_SIZE, stratify=aptos["diagnosis"], random_state=SEED
    )
    external = pd.read_csv(EXTERNAL_MANIFEST).copy()
    external["image_path"] = external.apply(
        lambda row: str(
            ROOT / "data/processed/idrid_minority" / row.class_name
            / f"{row.id_code}.jpg"
        ),
        axis=1,
    )
    train_frame = pd.concat(
        [aptos_frame(train_aptos), external[["id_code", "diagnosis", "image_path"]]],
        ignore_index=True,
    )
    holdout = aptos_frame(holdout)
    counts = train_frame["diagnosis"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    weights = train_frame["diagnosis"].map(
        lambda label: 1.0 / counts[int(label)]
    ).to_numpy(dtype=np.float64, copy=True)
    train_loader = DataLoader(
        MixedDRDataset(train_frame, TRAIN_TRANSFORM), BATCH_SIZE,
        sampler=WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                      len(weights), replacement=True),
        num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )
    val_loader = DataLoader(
        MixedDRDataset(holdout, VAL_TRANSFORM), BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )
    model = create_rmt_b(NUM_CLASSES).to(DEVICE)
    criterion = FocalLoss(
        weight=torch.tensor(SENSITIVITY_WEIGHTS, device=DEVICE),
        gamma=FOCAL_GAMMA, reduction="mean",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch: warmup_cosine_lambda(epoch, 5, EPOCHS)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best_score = -1.0
    history = []
    CHECKPOINT.parent.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Device={DEVICE} | train={len(train_frame)} | holdout={len(holdout)}")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, _ = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, DEVICE,
            accum_steps=ACCUM_STEPS, max_grad_norm=MAX_GRAD_NORM,
        )
        val_loss, metrics = validate(model, val_loader, criterion, DEVICE)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss,
               "train_accuracy": train_acc, "val_loss": val_loss,
               **{k: v for k, v in metrics.items() if np.isscalar(v)}}
        history.append(row)
        print(f"Epoch {epoch:02d}/{EPOCHS} | val_acc={metrics['accuracy']:.4f} | "
              f"balanced={metrics['balanced_accuracy']:.4f} | "
              f"macro_f1={metrics['macro_f1']:.4f} | qwk={metrics['qwk']:.4f}")
        if metrics["balanced_accuracy"] > best_score:
            best_score = metrics["balanced_accuracy"]
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "metrics": {k: v.tolist() if isinstance(v, np.ndarray) else v
                            for k, v in metrics.items()},
                "class_names": CLASS_NAMES, "holdout_size": len(holdout),
            }, CHECKPOINT)
    pd.DataFrame(history).to_csv(HISTORY, index=False)
    print(f"Best balanced accuracy: {best_score:.4f}")
    print(f"Checkpoint: {CHECKPOINT}")


if __name__ == "__main__":
    main()
