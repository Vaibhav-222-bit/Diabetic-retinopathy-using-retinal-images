"""Non-deployed ResNet-18 comparison experiment."""

import sys
from pathlib import Path

from torchvision import models
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_baseline_common import train_baseline


if __name__ == "__main__":
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 5)
    train_baseline("resnet18", model, "resnet18_augmented_best.pth")
