"""Grad-CAM for AgroVision AI's locally trained MobileNetV3-Small classifier.

The heatmap is mapped back through the same Resize(256) + CenterCrop(224)
geometry used by model_utils.preprocess_image. Grad-CAM is an explanation of
model evidence, not a disease-segmentation mask.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

from model_utils import preprocess_image


def _last_conv_layer(model: nn.Module):
    """Return the last convolutional layer, suitable for MobileNetV3 features."""
    layers = [
        (name, layer)
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Conv2d)
    ]
    if not layers:
        raise RuntimeError("Grad-CAM could not find a Conv2d layer in the loaded model.")
    return layers[-1]


def _cam_to_original_image(
    cam: torch.Tensor,
    original_size: tuple[int, int]
) -> np.ndarray:
    """Map the CAM back to the original image dimensions."""

    original_w, original_h = original_size

    mapped = F.interpolate(
        cam[None, None],
        size=(original_h, original_w),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    arr = mapped.detach().cpu().numpy().astype(np.float32)

    arr -= float(arr.min())
    max_value = float(arr.max())

    if max_value > 1e-12:
        arr /= max_value

    return arr
def generate_gradcam(
    model: nn.Module,
    image: Image.Image,
    class_index: int,
    opacity: float = 0.45,
):
    """Return (heatmap PIL image, overlay PIL image, target layer name)."""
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
            raise RuntimeError("Grad-CAM target layer did not return a tensor.")
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        # Grad-CAM must run with autograd enabled, even if called from a Streamlit
        # prediction block that otherwise uses inference mode.
        with torch.inference_mode(False), torch.enable_grad():
            inputs = preprocess_image(image).detach().clone()
            inputs.requires_grad_(True)
            logits = model(inputs)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                raise RuntimeError("Expected model output shaped [batch, classes].")
            if not 0 <= int(class_index) < logits.shape[1]:
                raise ValueError(
                    f"Class index {class_index} is outside output range 0..{logits.shape[1]-1}."
                )
            score = logits[0, int(class_index)]
            score.backward()

            grad = gradients.get("value")
            act = activations.get("value")
            if grad is None or act is None:
                raise RuntimeError("Could not capture Grad-CAM activations and gradients.")
            if act.ndim != 4 or grad.ndim != 4:
                raise RuntimeError("Grad-CAM target activations must be 4D feature maps.")

            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam,
                size=(160, 160),
                mode="bilinear",
                align_corners=False
            )[0, 0].detach()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    cam_array = _cam_to_original_image(cam, image.size)

    try:
        import cv2
        heat = cv2.applyColorMap(
            np.uint8(np.clip(cam_array, 0, 1) * 255), cv2.COLORMAP_JET
        )
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        heatmap = Image.fromarray(heat)
    except ImportError:
        gray = Image.fromarray(np.uint8(np.clip(cam_array, 0, 1) * 255), mode="L")
        heatmap = Image.merge(
            "RGB", (gray, Image.new("L", gray.size), Image.new("L", gray.size))
        )

    base = np.asarray(image, dtype=np.float32)
    heat_arr = np.asarray(heatmap, dtype=np.float32)
    blended = np.clip(
        base * (1.0 - opacity) + heat_arr * opacity, 0, 255
    ).astype(np.uint8)
    overlay = Image.fromarray(blended, mode="RGB")
    return heatmap, overlay, target_name
