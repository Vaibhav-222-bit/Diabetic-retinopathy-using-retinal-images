import sys
from pathlib import Path

import torch
import torch.nn as nn


# Add official RMT implementation to Python path
RMT_PATH = Path(__file__).resolve().parents[1] / "external" / "RMT" / "classfication_release"
sys.path.insert(0, str(RMT_PATH))

from RMT import VisRetNet


def create_rmt_t(num_classes=5):
    """
    RMT-T3 configuration from the official RMT implementation,
    adapted for diabetic-retinopathy classification.
    """

    model = VisRetNet(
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

    return model


def create_rmt_b(num_classes=5):
    """Create the official 54M RMT-B/M2 configuration."""
    model = VisRetNet(
        embed_dims=[80, 160, 320, 512],
        depths=[4, 8, 25, 8],
        num_heads=[5, 5, 10, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[5, 5, 6, 6],
        mlp_ratios=[4, 4, 3, 3],
        drop_path_rate=0.4,
        chunkwise_recurrents=[True, True, True, False],
        layerscales=[False, False, True, True],
        layer_init_values=1e-6,
        num_classes=num_classes,
    )
    return model


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model = create_rmt_t(num_classes=5)
    model = model.to(device)

    # Test input
    x = torch.randn(
        2, 3, 224, 224,
        device=device
    )

    print("Input:", x.shape)

    with torch.no_grad():
        y = model(x)

    print("Output:", y.shape)

    params = sum(
        p.numel() for p in model.parameters()
    )

    print(
        f"Parameters: {params / 1e6:.2f}M"
    )

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3

        print(
            f"GPU allocated: {allocated:.2f} GB"
        )

        print(
            f"GPU reserved: {reserved:.2f} GB"
        )

    print("RMT-T model test PASSED")
