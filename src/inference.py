"""
Inference Module for Diabetic Retinopathy Severity Classification using RMT-T.

Loads the best trained RMT-T checkpoint and runs deterministic inference on retinal fundus images.
Outputs:
  - 5-class severity prediction (0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: Proliferative)
  - Class probability distribution
  - Primary screening indicators (Any DR detection, Referable DR flag, Risk Category)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RMT_PATH = PROJECT_ROOT / "external" / "RMT" / "classfication_release"
sys.path.insert(0, str(RMT_PATH))

from RMT import VisRetNet


_AUGMENTED_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "rmt_t_augmented_best.pth"
DEFAULT_CHECKPOINT = (
    _AUGMENTED_CHECKPOINT
    if _AUGMENTED_CHECKPOINT.exists()
    else PROJECT_ROOT / "checkpoints" / "rmt_t_v2_best.pth"
)

CLASS_NAMES = [
    "No_DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferate_DR",
]

CLASS_DISPLAY_NAMES = {
    "No_DR": "No Diabetic Retinopathy (Grade 0)",
    "Mild": "Mild Non-Proliferative DR (Grade 1)",
    "Moderate": "Moderate Non-Proliferative DR (Grade 2)",
    "Severe": "Severe Non-Proliferative DR (Grade 3)",
    "Proliferate_DR": "Proliferative Diabetic Retinopathy (Grade 4)",
}

RISK_LEVELS = {
    0: "Low (Normal screening interval)",
    1: "Low-to-Moderate (Annual or 6-12 month follow-up)",
    2: "Moderate (Referral within 2-3 months)",
    3: "High / Urgent (Referral within 2-4 weeks)",
    4: "Critical / Immediate (Emergency retina consultation within 24-48h)",
}


class DRClassifier:
    """
    RMT-T Diabetic Retinopathy inference engine.
    """

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            # Fall back to the original trained checkpoint if the preferred model is absent.
            alt = PROJECT_ROOT / "checkpoints" / "rmt_t_best.pth"
            if alt.exists():
                print(f"[Warning] {self.checkpoint_path} not found, falling back to {alt}")
                self.checkpoint_path = alt
            else:
                raise FileNotFoundError(f"Checkpoint not found at {self.checkpoint_path}")

        print(f"[Inference] Loading RMT-T model from {self.checkpoint_path} onto {self.device}...")
        self.model = self._load_model()

        # Deterministic inference preprocessing transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _load_model(self) -> VisRetNet:
        model = VisRetNet(
            embed_dims=[64, 128, 256, 512],
            depths=[2, 2, 8, 2],
            num_heads=[4, 4, 8, 16],
            init_values=[2, 2, 2, 2],
            heads_ranges=[4, 4, 6, 6],
            mlp_ratios=[3, 3, 3, 3],
            drop_path_rate=0.0,
            chunkwise_recurrents=[True, True, False, False],
            layerscales=[False, False, False, False],
            num_classes=5,
        )

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    @torch.no_grad()
    def predict_image(
        self,
        image_input: Union[str, Path, Image.Image],
    ) -> Dict:
        """
        Runs prediction on a single image.
        Returns detailed prediction dictionary.
        """
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            image = Image.open(img_path).convert("RGB")
            image_id = img_path.stem
        else:
            image = image_input.convert("RGB")
            image_id = "uploaded_image"

        tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        # Screening indicators
        is_dr_detected = bool(pred_idx >= 1)
        is_referable = bool(pred_idx >= 2)
        risk_category = RISK_LEVELS.get(pred_idx, "Unknown")

        # Class probabilities mapping
        class_probabilities = {
            CLASS_NAMES[i]: float(probs[i]) for i in range(5)
        }

        return {
            "image_id": image_id,
            "predicted_class_index": pred_idx,
            "predicted_class_name": pred_class,
            "display_name": CLASS_DISPLAY_NAMES[pred_class],
            "confidence": confidence,
            "probabilities": class_probabilities,
            "screening_indicators": {
                "any_dr_detected": is_dr_detected,
                "referable_dr": is_referable,
                "risk_category": risk_category,
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DR Severity Inference")
    parser.add_argument("--image", type=str, default=None, help="Path to fundus image")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()

    classifier = DRClassifier(checkpoint_path=Path(args.checkpoint))

    if args.image:
        result = classifier.predict_image(args.image)
        print(json.dumps(result, indent=2))
    else:
        # Test on a sample image from the dataset
        sample_img = PROJECT_ROOT / "data/raw/gaussian_filtered_images/gaussian_filtered_images/Moderate"
        samples = list(sample_img.glob("*.png"))
        if samples:
            test_img = samples[0]
            print(f"Testing inference on sample: {test_img}")
            res = classifier.predict_image(test_img)
            print(json.dumps(res, indent=2))
