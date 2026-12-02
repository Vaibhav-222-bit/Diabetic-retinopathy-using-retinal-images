"""
Explainability Module for RMT-T (Grad-CAM and Retinal Attention Visualization).

Implements:
1. Grad-CAM hooked into RMT-T's final projection / spatial normalization layer (nn.BatchNorm2d)
2. Gradient backpropagation for targeted DR class (e.g., predicted class or specific severity)
3. Spatial heatmap generation (bilinear interpolation to 224x224, normalized to [0, 1])
4. Overlay visualization with original retinal fundus image
5. Retinal quadrant and anatomical region localization (Macular center, Quadrants)
6. Quantitative explainability summary for feeding into the LLM/RAG report generator
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RMT_PATH = PROJECT_ROOT / "external" / "RMT" / "classfication_release"
sys.path.insert(0, str(RMT_PATH))

from RMT import VisRetNet


CLASS_NAMES = [
    "No_DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferate_DR",
]


class RMTGradCAM:
    """
    Grad-CAM implementation tailored for VisRetNet / RMT-T architecture.
    Hooks into the final spatial representation layer (self.norm or projection).
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()

        # Target the final BatchNorm2d layer right after proj
        if target_layer is None:
            self.target_layer = self.model.norm
        else:
            self.target_layer = target_layer

        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            # Output of self.norm is (B, 1024, H, W)
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            # Gradient w.r.t norm output
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Computes Grad-CAM heatmap for a given input tensor.
        Returns:
            heatmap: 2D numpy array [0, 1] of shape (H, W) matching input image size
            predicted_class_idx: int
            confidence: float
        """
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=-1)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(logits, dim=1).item())

        score = logits[0, target_class_idx]
        confidence = float(probs[0, target_class_idx].item())

        # Backward pass
        score.backward(retain_graph=False)

        # Gradients: (1, C, H, W), Activations: (1, C, H, W)
        grads = self.gradients[0]       # (C, H, W)
        acts = self.activations[0]     # (C, H, W)

        # Global average pooling of gradients -> channel importance weights alpha_k
        alpha = torch.mean(grads, dim=(1, 2), keepdim=True)  # (C, 1, 1)

        # Weighted combination of forward activation maps
        cam = torch.sum(alpha * acts, dim=0)                 # (H, W)

        # Apply ReLU to retain only positive influence
        cam = F.relu(cam)

        # Convert to numpy and normalize to [0, 1]
        cam_np = cam.cpu().numpy()
        cam_max = np.max(cam_np)
        if cam_max > 1e-8:
            cam_np = cam_np / cam_max
        else:
            cam_np = np.zeros_like(cam_np)

        # Resize to input tensor spatial dimensions (e.g. 224x224)
        _, _, img_h, img_w = input_tensor.shape
        heatmap_resized = cv2.resize(cam_np, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

        return heatmap_resized, target_class_idx, confidence

    def analyze_regions(self, heatmap: np.ndarray) -> Dict:
        """
        Analyzes the distribution of activation across retinal quadrants and central macula.
        """
        h, w = heatmap.shape
        cy, cx = h // 2, w // 2

        # Quadrant definition
        st = heatmap[0:cy, cx:w]    # Superotemporal (or upper right)
        sn = heatmap[0:cy, 0:cx]    # Superonasal (upper left)
        it = heatmap[cy:h, cx:w]    # Inferotemporal (lower right)
        in_ = heatmap[cy:h, 0:cx]   # Inferonasal (lower left)

        # Central macular circle (central 30% area)
        rad = int(min(h, w) * 0.20)
        center_mask = np.zeros((h, w), dtype=bool)
        y, x = np.ogrid[:h, :w]
        center_mask[(x - cx)**2 + (y - cy)**2 <= rad**2] = True
        macular_activation = float(np.mean(heatmap[center_mask]))

        quadrant_means = {
            "Superonasal": float(np.mean(sn)),
            "Superotemporal": float(np.mean(st)),
            "Inferonasal": float(np.mean(in_)),
            "Inferotemporal": float(np.mean(it)),
            "Central Macular Zone": macular_activation,
        }

        # Find predominant active region
        primary_region = max(quadrant_means.items(), key=lambda kv: kv[1])[0]

        # Active lesion coverage percentage (fraction of retina > 40% of max intensity)
        active_area_pct = float(np.sum(heatmap > 0.40) / (h * w) * 100.0)

        return {
            "primary_region": primary_region,
            "regional_activation": quadrant_means,
            "active_area_percentage": round(active_area_pct, 2),
            "max_intensity": float(np.max(heatmap)),
            "mean_intensity": float(np.mean(heatmap)),
        }


def create_heatmap_overlay(
    original_image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlays a colorized Grad-CAM heatmap onto an RGB fundus photograph.
    Returns RGB uint8 image.
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_heatmap_rgb = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = (1.0 - alpha) * original_image_rgb.astype(np.float32) + alpha * colored_heatmap_rgb.astype(np.float32)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def generate_explanation_asset(
    image_path: Path,
    model: nn.Module,
    device: torch.device,
    output_dir: Path,
    target_class_idx: Optional[int] = None,
) -> Dict:
    """
    End-to-end explainability helper for a single image file.
    Saves visual artifacts (raw image, heatmap, overlay, combined comparison)
    and returns analytical metadata.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_pil = Image.open(image_path).convert("RGB")
    original_rgb_resized = np.array(img_pil.resize((224, 224)))

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    input_tensor = transform(img_pil).unsqueeze(0).to(device)

    cam_engine = RMTGradCAM(model)
    heatmap, pred_idx, conf = cam_engine.generate_heatmap(
        input_tensor, target_class_idx=target_class_idx
    )
    analysis = cam_engine.analyze_regions(heatmap)

    overlay_rgb = create_heatmap_overlay(original_rgb_resized, heatmap)

    stem = Path(image_path).stem
    orig_path = output_dir / f"{stem}_original.png"
    heatmap_path = output_dir / f"{stem}_heatmap.png"
    overlay_path = output_dir / f"{stem}_gradcam_overlay.png"
    combined_path = output_dir / f"{stem}_comparison.png"

    # Save original
    Image.fromarray(original_rgb_resized).save(orig_path)

    # Save colored heatmap
    colored_cam = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    cv2.imwrite(str(heatmap_path), colored_cam)

    # Save overlay
    Image.fromarray(overlay_rgb).save(overlay_path)

    # Save side-by-side comparison: [Original | Heatmap | Overlay]
    combined_width = 224 * 3
    combined_img = np.zeros((224, combined_width, 3), dtype=np.uint8)
    combined_img[:, 0:224] = original_rgb_resized
    combined_img[:, 224:448] = cv2.cvtColor(colored_cam, cv2.COLOR_BGR2RGB)
    combined_img[:, 448:672] = overlay_rgb
    Image.fromarray(combined_img).save(combined_path)

    return {
        "predicted_class_idx": pred_idx,
        "predicted_class_name": CLASS_NAMES[pred_idx],
        "confidence": conf,
        "analysis": analysis,
        "paths": {
            "original": orig_path,
            "heatmap": heatmap_path,
            "overlay": overlay_path,
            "combined": combined_path,
        },
    }
