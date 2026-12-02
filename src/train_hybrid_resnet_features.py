"""Comparison-only ResNet-18 + FCH/GLCM/LBP + FFNN experiment."""

import sys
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
FOLDERS = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
SEED = 42
EPOCHS = 20
BATCH_SIZE = 16
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def handcrafted_features(image: Image.Image) -> np.ndarray:
    """Extract compact color, GLCM-texture, and uniform LBP descriptors."""
    arr = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32) / 255
    color_hist = np.concatenate(
        [np.histogram(arr[:, :, c], bins=16, range=(0, 1), density=True)[0]
         for c in range(3)]
    ).astype(np.float32)
    gray = np.dot(arr[:, :, :3], [0.299, 0.587, 0.114])
    quant = np.minimum((gray * 16).astype(np.int32), 15)
    texture = []
    for dy, dx in ((0, 1), (1, 0)):
        glcm = np.zeros((16, 16), dtype=np.float64)
        source = quant[: 128 - dy, : 128 - dx]
        target = quant[dy:, dx:]
        np.add.at(glcm, (source.ravel(), target.ravel()), 1)
        glcm = (glcm + glcm.T)
        glcm /= max(glcm.sum(), 1)
        i, j = np.indices(glcm.shape)
        contrast = np.sum(glcm * (i - j) ** 2)
        dissimilarity = np.sum(glcm * np.abs(i - j))
        homogeneity = np.sum(glcm / (1 + (i - j) ** 2))
        energy = np.sqrt(np.sum(glcm ** 2))
        entropy = -np.sum(glcm * np.log2(glcm + 1e-12))
        texture.extend([contrast, dissimilarity, homogeneity, energy, entropy])
    center = gray[1:-1, 1:-1]
    neighbors = [
        gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:],
        gray[1:-1, 2:], gray[2:, 2:], gray[2:, 1:-1],
        gray[2:, :-2], gray[1:-1, :-2],
    ]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    lbp_hist = np.bincount(lbp.ravel(), minlength=256).astype(np.float32)
    lbp_hist /= max(lbp_hist.sum(), 1)
    return np.concatenate([color_hist, np.asarray(texture, dtype=np.float32), lbp_hist])


class HybridDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image = Image.open(row.image_path).convert("RGB")
        return self.transform(image), torch.from_numpy(handcrafted_features(image)), int(row.diagnosis)


class HybridModel(nn.Module):
    def __init__(self, handcrafted_dim):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(feature_dim + handcrafted_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, 5),
        )

    def forward(self, image, handcrafted):
        return self.head(torch.cat([self.backbone(image), handcrafted], dim=1))


def frames():
    aptos = pd.read_csv(APTOS_CSV)
    train, holdout = train_test_split(
        aptos, test_size=0.2, stratify=aptos["diagnosis"], random_state=SEED
    )
    def path(row):
        return str(APTOS_IMAGES / FOLDERS[int(row.diagnosis)] / f"{row.id_code}.png")
    train = train.copy()
    holdout = holdout.copy()
    train["image_path"] = train.apply(path, axis=1)
    holdout["image_path"] = holdout.apply(path, axis=1)
    external = pd.read_csv(EXTERNAL_MANIFEST).copy()
    external["image_path"] = external.apply(
        lambda row: str(ROOT / "data/processed/idrid_minority" / row.class_name / f"{row.id_code}.jpg"),
        axis=1,
    )
    train = pd.concat([train[["id_code", "diagnosis", "image_path"]], external[["id_code", "diagnosis", "image_path"]]])
    return train, holdout[["id_code", "diagnosis", "image_path"]]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    labels, probs = [], []
    for images, features, target in loader:
        logits = model(images.to(DEVICE), features.to(DEVICE))
        labels.append(target.numpy())
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
    y, p = np.concatenate(labels), np.concatenate(probs)
    pred = p.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "recalls": recall_score(y, pred, labels=range(5), average=None, zero_division=0).round(6).tolist(),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(5)).tolist(),
    }


def main():
    seed_everything()
    train, holdout = frames()
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10), transforms.ColorJitter(0.12, 0.12, 0.08),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    feature_dim = len(handcrafted_features(Image.open(train.iloc[0].image_path)))
    counts = train.diagnosis.value_counts().reindex(range(5), fill_value=0).to_numpy()
    weights = train.diagnosis.map(lambda x: 1.0 / counts[int(x)]).to_numpy(dtype=np.float64, copy=True)
    loader = DataLoader(HybridDataset(train, train_transform), BATCH_SIZE,
                        sampler=WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), True))
    val_loader = DataLoader(HybridDataset(holdout, val_transform), BATCH_SIZE, shuffle=False)
    model = HybridModel(feature_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, features, target in loader:
            images, features, target = images.to(DEVICE), features.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(model(images, features), target)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        scheduler.step()
        result = evaluate(model, val_loader); result["epoch"] = epoch
        print(f"hybrid epoch {epoch:02d}/{EPOCHS} | accuracy={result['accuracy']:.4f} | balanced={result['balanced_accuracy']:.4f}")
        if best is None or result["balanced_accuracy"] > best["balanced_accuracy"]:
            best = result
            torch.save({"model": model.state_dict(), "handcrafted_dim": feature_dim, "metrics": result},
                       ROOT / "checkpoints/resnet18_fch_glcm_lbp_best.pth")
    (ROOT / "outputs").mkdir(exist_ok=True)
    pd.DataFrame(
        [{k: v for k, v in best.items() if k not in {"recalls", "confusion_matrix"}}]
    ).to_json(
        ROOT / "outputs/resnet18_fch_glcm_lbp_comparison.json",
        orient="records",
        indent=2,
    )
    print(f"Best hybrid metrics: {best}")


if __name__ == "__main__":
    main()
