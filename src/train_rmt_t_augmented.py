"""Train RMT-T with APTOS plus validated IDRiD minority images.

The fixed APTOS holdout is preserved exactly. IDRiD images are training-only.
The resulting checkpoint is compatible with ``src/inference.py`` and the
interactive Gradio/RAG/PDF application.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import create_rmt_t
from train_rmt_t_v2 import (
    ACCUM_STEPS,
    BATCH_SIZE,
    CLASS_NAMES,
    DEVICE,
    EPOCHS,
    FOCAL_GAMMA,
    IMAGE_DIR,
    LABEL_TO_FOLDER,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    NUM_CLASSES,
    NUM_WORKERS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    SENSITIVITY_WEIGHTS,
    SEED,
    TRAIN_TRANSFORM,
    VAL_SIZE,
    VAL_TRANSFORM,
    FocalLoss,
    calculate_metrics,
    seed_everything,
    train_one_epoch,
    validate,
    warmup_cosine_lambda,
)
from PIL import Image
from torch.utils.data import Dataset


APTOS_CSV = ROOT / "data/raw/train.csv"
EXTERNAL_MANIFEST = ROOT / "data/processed/idrid_minority/manifest.csv"
CHECKPOINT_DIR = ROOT / "checkpoints"
AUGMENTED_CHECKPOINT = CHECKPOINT_DIR / "rmt_t_augmented_best.pth"
AUGMENTED_HISTORY = OUTPUT_DIR / "rmt_t_augmented_training_history.csv"


class MixedDRDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = Path(row["image_path"])
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        image = Image.open(path).convert("RGB")
        return self.transform(image), int(row["diagnosis"])


def make_aptos_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["image_path"] = frame.apply(
        lambda row: str(
            IMAGE_DIR
            / LABEL_TO_FOLDER[int(row["diagnosis"])]
            / f"{row['id_code']}.png"
        ),
        axis=1,
    )
    return frame[["id_code", "diagnosis", "image_path"]]


def main():
    seed_everything(SEED)
    if not APTOS_CSV.exists():
        raise FileNotFoundError(APTOS_CSV)
    if not EXTERNAL_MANIFEST.exists():
        raise FileNotFoundError(
            f"Run prepare_external_idrid.py first: {EXTERNAL_MANIFEST}"
        )

    aptos = pd.read_csv(APTOS_CSV)
    train_aptos, holdout_aptos = train_test_split(
        aptos,
        test_size=VAL_SIZE,
        stratify=aptos["diagnosis"],
        random_state=SEED,
    )
    train_aptos = make_aptos_frame(train_aptos)
    holdout = make_aptos_frame(holdout_aptos)

    external = pd.read_csv(EXTERNAL_MANIFEST)
    external["image_path"] = external.apply(
        lambda row: str(
            ROOT / "data/processed/idrid_minority" / row["class_name"]
            / f"{row['id_code']}.jpg"
        ),
        axis=1,
    )
    external = external[["id_code", "diagnosis", "image_path"]]
    train_frame = pd.concat([train_aptos, external], ignore_index=True)

    train_dataset = MixedDRDataset(train_frame, TRAIN_TRANSFORM)
    val_dataset = MixedDRDataset(holdout, VAL_TRANSFORM)
    counts = (
        train_frame["diagnosis"]
        .value_counts()
        .reindex(range(NUM_CLASSES), fill_value=0)
        .to_numpy()
    )
    if np.any(counts == 0):
        raise ValueError(f"Missing class in augmented training data: {counts}")
    weights = train_frame["diagnosis"].map(
        lambda label: 1.0 / counts[int(label)]
    ).to_numpy(dtype=np.float64, copy=True)
    sampler = WeightedRandomSampler(
        torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )

    model = create_rmt_t(NUM_CLASSES).to(DEVICE)
    criterion = FocalLoss(
        weight=torch.tensor(SENSITIVITY_WEIGHTS, device=DEVICE),
        gamma=FOCAL_GAMMA,
        reduction="mean",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.05
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: warmup_cosine_lambda(
            epoch, 5, EPOCHS
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best_score = -1.0
    history = []
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Device={DEVICE} | APTOS train={len(train_aptos)} | "
        f"IDRiD train={len(external)} | holdout={len(holdout)}"
    )
    for epoch in range(1, EPOCHS + 1):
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
        val_loss, metrics = validate(model, val_loader, criterion, DEVICE)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            **{
                key: value
                for key, value in metrics.items()
                if np.isscalar(value)
            },
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | val_acc={metrics['accuracy']:.4f} | "
            f"balanced={metrics['balanced_accuracy']:.4f} | "
            f"macro_f1={metrics['macro_f1']:.4f} | qwk={metrics['qwk']:.4f}"
        )
        if metrics["balanced_accuracy"] > best_score:
            best_score = metrics["balanced_accuracy"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "metrics": {
                        key: (
                            value.tolist()
                            if isinstance(value, np.ndarray)
                            else value
                        )
                        for key, value in metrics.items()
                    },
                    "class_names": CLASS_NAMES,
                    "source_manifest": str(EXTERNAL_MANIFEST),
                    "holdout_size": len(holdout),
                },
                AUGMENTED_CHECKPOINT,
            )

    pd.DataFrame(history).to_csv(AUGMENTED_HISTORY, index=False)
    print(f"Best balanced accuracy: {best_score:.4f}")
    print(f"Checkpoint: {AUGMENTED_CHECKPOINT}")


if __name__ == "__main__":
    main()
