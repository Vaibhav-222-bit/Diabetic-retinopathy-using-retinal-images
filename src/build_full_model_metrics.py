"""Consolidate all completed model evaluations into JSON and CSV tables."""

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]


def checkpoint_metrics(filename):
    payload = torch.load(
        ROOT / "checkpoints" / filename,
        map_location="cpu",
        weights_only=False,
    )
    return payload["metrics"]


def load_models():
    efficientnet = json.loads(
        (ROOT / "outputs/efficientnet_b0_augmented_evaluation.json").read_text()
    )
    models = [
        {
            "model": "RMT-T",
            "status": "Deployed",
            "initialization": "Trained",
            "source": "checkpoints/rmt_t_augmented_best.pth",
            "metrics": checkpoint_metrics("rmt_t_augmented_best.pth"),
        },
        {
            "model": "RMT-B",
            "status": "Comparison only",
            "initialization": "Trained",
            "source": "checkpoints/rmt_b_augmented_best.pth",
            "metrics": checkpoint_metrics("rmt_b_augmented_best.pth"),
        },
        {
            "model": "EfficientNet-B0",
            "status": "Comparison only",
            "initialization": "Pretrained transfer learning",
            "source": "outputs/efficientnet_b0_augmented_evaluation.json",
            "metrics": efficientnet,
        },
        {
            "model": "ResNet-18 + FCH/GLCM/LBP + FFNN",
            "status": "Comparison only",
            "initialization": "Pretrained ResNet-18 + trained feature head",
            "source": "checkpoints/resnet18_fch_glcm_lbp_best.pth",
            "metrics": checkpoint_metrics("resnet18_fch_glcm_lbp_best.pth"),
        },
        {
            "model": "Swin-Tiny",
            "status": "Comparison only",
            "initialization": "From scratch",
            "source": "checkpoints/swin_t_augmented_best.pth",
            "metrics": checkpoint_metrics("swin_t_augmented_best.pth"),
        },
    ]
    for entry in models:
        if entry["source"].startswith("checkpoints/"):
            payload = torch.load(
                ROOT / entry["source"], map_location="cpu", weights_only=False
            )
            entry["epoch"] = payload.get("epoch")
        else:
            entry["epoch"] = None
    return models


def normalize_metrics(entry):
    raw = entry["metrics"]
    normalized = {
        "model": entry["model"],
        "status": entry["status"],
        "initialization": entry["initialization"],
        "source": entry["source"],
        "holdout_size": raw.get("holdout_size", 733),
        "best_epoch": entry.get("epoch", raw.get("epoch")),
        "accuracy": raw.get("accuracy"),
        "balanced_accuracy": raw.get("balanced_accuracy"),
        "macro_f1": raw.get("macro_f1"),
        "quadratic_weighted_kappa": raw.get(
            "quadratic_weighted_kappa", raw.get("qwk")
        ),
        "any_dr_sensitivity": raw.get(
            "any_dr_sensitivity", raw.get("any_dr", {}).get("sensitivity")
        ),
        "any_dr_specificity": raw.get(
            "any_dr_specificity", raw.get("any_dr", {}).get("specificity")
        ),
        "referable_sensitivity": raw.get(
            "referable_sensitivity", raw.get("referable_dr", {}).get("sensitivity")
        ),
        "referable_specificity": raw.get(
            "referable_specificity", raw.get("referable_dr", {}).get("specificity")
        ),
        "disease_sensitivity": raw.get("disease_sensitivity"),
    }
    recalls = raw.get("recalls", [])
    precisions = raw.get("precisions", [])
    per_class = raw.get("per_class", {})
    for index, class_name in enumerate(CLASS_NAMES):
        normalized[f"{class_name}_recall"] = (
            recalls[index]
            if index < len(recalls)
            else per_class.get(class_name, {}).get("recall")
        )
        normalized[f"{class_name}_precision"] = (
            precisions[index]
            if index < len(precisions)
            else per_class.get(class_name, {}).get("precision")
        )
    normalized["confusion_matrix"] = raw.get("confusion_matrix")
    return normalized


def main():
    entries = [normalize_metrics(entry) for entry in load_models()]
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    json_path = output_dir / "all_model_metrics.json"
    json_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    import csv

    csv_path = output_dir / "all_model_metrics.csv"
    fields = [
        key for key in entries[0] if key != "confusion_matrix"
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in entries:
            writer.writerow({key: entry[key] for key in fields})

    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
