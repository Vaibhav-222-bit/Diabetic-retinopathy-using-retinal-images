"""Comparison-only from-scratch Swin-Tiny DR experiment.

Pretrained weights are intentionally disabled so the experiment does not
depend on an external download at runtime.
"""

import sys
from pathlib import Path

from torchvision import models
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_baseline_common import train_baseline


if __name__ == "__main__":
    model = models.swin_t(weights=None)
    model.head = nn.Linear(model.head.in_features, 5)
    train_baseline("swin_t", model, "swin_t_augmented_best.pth")
