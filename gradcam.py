"""Grad-CAM for the configured PyTorch image classifier.

Important: model construction must happen outside torch.inference_mode(), because
inference tensors cannot be saved for backward. The caller should restart Streamlit
after updating model_utils.py so a previously cached model is not reused.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

from model_utils import preprocess_image


def _last_conv_layer(model: nn.Module):
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, nn.Conv2d)]
    if not layers:
        raise RuntimeError(
            "Grad-CAM needs a model containing at least one torch.nn.Conv2d layer. "
            "The loaded architecture exposes no convolutional target layer."
        )
    return layers[-1]


def generate_gradcam(model: nn.Module, image: Image.Image, class_index: int,
                     opacity: float = 0.45):
    """Return (heatmap PIL image, overlay PIL image, target layer name).

    The heatmap explains spatial features influencing one class score; it is not a
    segmentation mask and does not prove the highlighted tissue is diseased.
    """
    if not isinstance(image, Image.Image):
        raise ValueError("Expected a Pillow image.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    if not 0 <= float(opacity) <= 1:
        raise ValueError("Opacity must be between 0 and 1.")

    target_name, target_layer = _last_conv_layer(model)
    activations = {}
    gradients = {}

    def forward_hook(_module, _inputs, output):
        if not isinstance(output, torch.Tensor):
            raise RuntimeError("The Grad-CAM target layer did not return a tensor.")
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        # Explicitly leave inference mode and create a normal tensor. This avoids
        # inference tensors being passed into autograd after an inference-only path.
        with torch.inference_mode(False):
            with torch.enable_grad():
                inputs = preprocess_image(image).detach().clone()
                inputs.requires_grad_(True)
                logits = model(inputs)
                if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                    raise RuntimeError("Expected model output shaped [batch, classes].")
                if class_index < 0 or class_index >= logits.shape[1]:
                    raise ValueError(
                        f"Class index {class_index} is outside model output range "
                        f"0..{logits.shape[1] - 1}."
                    )
                if "value" not in activations:
                    raise RuntimeError("The target convolutional layer did not activate.")
                score = logits[0, int(class_index)]
                score.backward()

                grad = gradients.get("value")
                act = activations["value"]
                if grad is None:
                    raise RuntimeError("Gradients were not captured for the target layer.")
                if act.ndim != 4 or grad.ndim != 4:
                    raise RuntimeError("Grad-CAM target activations must be 4D feature maps.")

                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
                cam = F.interpolate(
                    cam, size=(image.height, image.width),
                    mode="bilinear", align_corners=False
                )[0, 0]
                cam = cam.detach().cpu().numpy().astype(np.float32)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    cam -= float(cam.min())
    max_value = float(cam.max())
    if max_value > 1e-12:
        cam /= max_value
    else:
        # Flat activation maps are valid output but provide no useful localization.
        cam = np.zeros_like(cam, dtype=np.float32)

    # Use OpenCV's perceptually familiar JET map; fall back to a PIL heatmap if
    # OpenCV is unavailable. Both outputs are derived from the actual Grad-CAM.
    try:
        import cv2
        heat = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        heatmap = Image.fromarray(heat, mode="RGB")
    except ImportError:
        gray = Image.fromarray(np.uint8(np.clip(cam, 0, 1) * 255), mode="L")
        heatmap = Image.merge("RGB", (gray, Image.new("L", gray.size), Image.new("L", gray.size)))

    base = np.asarray(image, dtype=np.float32)
    heat_arr = np.asarray(heatmap, dtype=np.float32)
    blended = np.clip(base * (1.0 - opacity) + heat_arr * opacity, 0, 255).astype(np.uint8)
    overlay = Image.fromarray(blended, mode="RGB")
    return heatmap, overlay, target_name
