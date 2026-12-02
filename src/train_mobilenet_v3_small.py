"""Non-deployed MobileNetV3-Small comparison experiment."""

import sys
from pathlib import Path

from torchvision import models
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_baseline_common import train_baseline


if __name__ == "__main__":
    model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT
    )
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 5)
    train_baseline(
        "mobilenet_v3_small",
        model,
        "mobilenet_v3_small_augmented_best.pth",
    )
