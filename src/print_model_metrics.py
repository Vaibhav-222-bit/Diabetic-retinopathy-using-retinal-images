"""Print the complete holdout metrics comparison in the terminal."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_FILE = ROOT / "outputs" / "all_model_metrics.json"


def percent(value):
    return "N/A" if value is None else f"{value * 100:.2f}%"


def metric(value):
    return "N/A" if value is None else f"{value:.4f}"


def main():
    if not METRICS_FILE.exists():
        raise FileNotFoundError(
            f"{METRICS_FILE} does not exist. Run build_full_model_metrics.py first."
        )

    models = json.loads(METRICS_FILE.read_text(encoding="utf-8"))

    print("=" * 110)
    print("DIABETIC RETINOPATHY MODEL PERFORMANCE COMPARISON")
    print("Evaluation set: fixed APTOS holdout | Images: 733")
    print("=" * 110)
    print(
        f"{'Model':<42} {'Status':<18} {'Accuracy':>10} "
        f"{'Bal. Acc.':>10} {'Macro-F1':>10} {'QWK':>10}"
    )
    print("-" * 110)
    for model in models:
        print(
            f"{model['model']:<42.42} "
            f"{model['status']:<18.18} "
            f"{percent(model['accuracy']):>10} "
            f"{percent(model['balanced_accuracy']):>10} "
            f"{percent(model['macro_f1']):>10} "
            f"{metric(model['quadratic_weighted_kappa']):>10}"
        )

    print("\nDETAILED METRICS")
    print("-" * 110)
    for model in models:
        print(f"\n{model['model']} [{model['status']}]")
        print(f"  Initialization: {model['initialization']}")
        print(f"  Best epoch: {model['best_epoch'] or 'N/A'}")
        print(f"  Accuracy: {percent(model['accuracy'])}")
        print(f"  Balanced accuracy: {percent(model['balanced_accuracy'])}")
        print(f"  Macro-F1: {percent(model['macro_f1'])}")
        print(f"  Quadratic weighted kappa: {metric(model['quadratic_weighted_kappa'])}")
        print(f"  Any-DR sensitivity: {percent(model['any_dr_sensitivity'])}")
        print(f"  Any-DR specificity: {percent(model['any_dr_specificity'])}")
        print(f"  Referable-DR sensitivity: {percent(model['referable_sensitivity'])}")
        print(f"  Referable-DR specificity: {percent(model['referable_specificity'])}")
        print(f"  Disease sensitivity: {percent(model['disease_sensitivity'])}")
        print("  Per-class recall:")
        for class_name in ("No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"):
            print(f"    {class_name:<18} {percent(model[f'{class_name}_recall'])}")
        print("  Per-class precision:")
        for class_name in ("No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"):
            print(f"    {class_name:<18} {percent(model[f'{class_name}_precision'])}")


if __name__ == "__main__":
    main()
