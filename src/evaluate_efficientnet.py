"""Evaluate the validated EfficientNet-B0 DR checkpoint.

The evaluator uses the same fixed stratified holdout as training and reports
both five-class classification metrics and binary screening metrics. It does
not tune thresholds on external or unlabeled images.
"""

import argparse
import json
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
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/train.csv"
IMAGE_DIR = ROOT / "data/raw/gaussian_filtered_images/gaussian_filtered_images"
DEFAULT_CHECKPOINT = ROOT / "checkpoints/efficientnet_b0_transfer_best.pth"
DEFAULT_OUTPUT = ROOT / "outputs/efficientnet_b0_evaluation.json"
FOLDERS = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
SEED = 42
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class DRDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        path = IMAGE_DIR / FOLDERS[int(row.diagnosis)] / f"{row.id_code}.png"
        if not path.exists():
            raise FileNotFoundError(f"Image listed in CSV is missing: {path}")
        image = self.transform(Image.open(path).convert("RGB"))
        return image, int(row.diagnosis)


def _best_screening_threshold(
    target: np.ndarray, scores: np.ndarray, minimum_sensitivity: float = 0.95
) -> dict[str, float]:
    candidates = []
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = scores >= threshold
        sensitivity = recall_score(target, predicted, zero_division=0)
        specificity = recall_score(~target, ~predicted, zero_division=0)
        if sensitivity >= minimum_sensitivity:
            candidates.append((specificity, threshold, sensitivity))
    if not candidates:
        raise RuntimeError(
            "No threshold reached the requested screening sensitivity on the holdout."
        )
    specificity, threshold, sensitivity = max(candidates)
    return {
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    per_class = {}
    recalls = recall_score(
        labels, predictions, labels=range(5), average=None, zero_division=0
    )
    precisions = precision_score(
        labels, predictions, labels=range(5), average=None, zero_division=0
    )
    f1_scores = f1_score(
        labels, predictions, labels=range(5), average=None, zero_division=0
    )
    for index, name in enumerate(FOLDERS):
        per_class[name] = {
            "precision": float(precisions[index]),
            "recall": float(recalls[index]),
            "f1": float(f1_scores[index]),
        }

    any_dr = _best_screening_threshold(labels > 0, 1.0 - probabilities[:, 0])
    referable = _best_screening_threshold(labels >= 2, probabilities[:, 2:].sum(axis=1))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(labels, predictions, weights="quadratic")
        ),
        "any_dr": any_dr,
        "referable_dr": referable,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(5)).tolist(),
        "holdout_size": int(len(labels)),
    }


def evaluate(checkpoint: Path) -> dict:
    frame = pd.read_csv(CSV)
    _, holdout = train_test_split(
        frame,
        test_size=0.2,
        stratify=frame["diagnosis"],
        random_state=SEED,
    )
    transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    loader = DataLoader(
        DRDataset(holdout, transform),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model" not in checkpoint_data:
        raise KeyError(f"Checkpoint does not contain a 'model' state dict: {checkpoint}")
    model.load_state_dict(checkpoint_data["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    labels = []
    probabilities = []
    with torch.no_grad():
        for images, target in loader:
            logits = model(images.to(device))
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            labels.append(target.numpy())
    return calculate_metrics(np.concatenate(labels), np.concatenate(probabilities))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    result = evaluate(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
