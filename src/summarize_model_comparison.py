"""Create a holdout comparison table for deployed and comparison-only models."""

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def checkpoint_metrics(name):
    payload = torch.load(
        ROOT / "checkpoints" / name, map_location="cpu", weights_only=False
    )
    metrics = payload["metrics"]
    return {
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "quadratic_weighted_kappa": metrics.get("qwk", metrics.get("quadratic_weighted_kappa")),
    }


def main():
    efficientnet = json.loads(
        (ROOT / "outputs/efficientnet_b0_augmented_evaluation.json").read_text()
    )
    hybrid = json.loads(
        (ROOT / "outputs/resnet18_fch_glcm_lbp_comparison.json").read_text()
    )[0]
    swin = json.loads((ROOT / "outputs/swin_t_comparison.json").read_text())
    models = {
        "RMT-T (deployed)": checkpoint_metrics("rmt_t_augmented_best.pth"),
        "RMT-B (experiment)": checkpoint_metrics("rmt_b_augmented_best.pth"),
        "EfficientNet-B0": {
            "accuracy": efficientnet["accuracy"],
            "balanced_accuracy": efficientnet["balanced_accuracy"],
            "macro_f1": efficientnet["macro_f1"],
            "quadratic_weighted_kappa": efficientnet["quadratic_weighted_kappa"],
        },
        "ResNet-18 + FCH/GLCM/LBP + FFNN": hybrid,
        "Swin-Tiny (from scratch)": swin["best"],
    }
    output = ROOT / "outputs/model_comparison_summary.json"
    output.write_text(json.dumps(models, indent=2), encoding="utf-8")
    print(output)
    for name, metrics in models.items():
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f}, "
            f"balanced={metrics['balanced_accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, "
            f"qwk={metrics['quadratic_weighted_kappa']:.4f}"
        )


if __name__ == "__main__":
    main()
