"""
predict.py
----------
Image validation, simple quality checks (OpenCV) and real model inference.

Command line use (after the model is downloaded):
    python predict.py path\\to\\leaf.jpg
"""
from __future__ import annotations

import io
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, List, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from model_utils import LoadedModel, ParsedLabel, parse_label

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
MAX_FILE_BYTES = 15 * 1024 * 1024      # 15 MB upload limit
MAX_PIXELS = 40_000_000                # reject absurdly large images
MIN_SIDE = 64                          # pixels
HIGH_CONFIDENCE = 0.85
LOW_CONFIDENCE = 0.60
AMBIGUOUS_MARGIN = 0.15                # top1 - top2 below this = ambiguous
BLUR_THRESHOLD = 60.0                  # Laplacian variance (heuristic)
DARK_THRESHOLD = 50                    # mean gray level (heuristic)
BRIGHT_THRESHOLD = 215
MIN_GREEN_FRACTION = 0.10              # heuristic "does it look like foliage?"


class InvalidImageError(ValueError):
    """Raised with a user-friendly message when an image cannot be used."""


@dataclass
class ClassScore:
    class_index: int
    parsed: ParsedLabel
    probability: float


@dataclass
class PredictionResult:
    top: List[ClassScore]
    confidence_level: str            # 'high' | 'moderate' | 'low'
    warnings: List[str]
    quality: dict
    inference_ms: float

    @property
    def best(self) -> ClassScore:
        return self.top[0]


# --------------------------------------------------------------------------- #
# Image loading and validation
# --------------------------------------------------------------------------- #
def load_image(source: Union[str, Path, bytes, BinaryIO]) -> Image.Image:
    """Open an image safely and return an RGB PIL image, or raise InvalidImageError."""
    try:
        if isinstance(source, (str, Path)):
            data = Path(source).read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            data = bytes(source)
        else:
            data = source.read()
            try:
                source.seek(0)
            except Exception:
                pass
    except OSError as exc:
        raise InvalidImageError(f"The file could not be read: {exc}") from exc

    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise InvalidImageError(
            f"The file is too large ({len(data)/1e6:.1f} MB). Maximum is "
            f"{MAX_FILE_BYTES/1e6:.0f} MB."
        )

    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()                       # detects many corrupted files
        img = Image.open(io.BytesIO(data))   # re-open after verify()
        w, h = img.size
        if w * h > MAX_PIXELS:
            raise InvalidImageError(
                f"The image is too large ({w}x{h} pixels). Please resize it first."
            )
        img.seek(0)                          # first frame for GIF/animated files
        img = ImageOps.exif_transpose(img)   # respect phone camera rotation
        img = img.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError,
            SyntaxError, ValueError, EOFError) as exc:
        raise InvalidImageError(
            "This file is not a readable image. Please upload a JPG, PNG, WEBP "
            "or BMP photograph."
        ) from exc

    w, h = img.size
    if min(w, h) < MIN_SIDE:
        raise InvalidImageError(
            f"The image is too small ({w}x{h}). Use at least {MIN_SIDE}x{MIN_SIDE} pixels."
        )
    return img


# --------------------------------------------------------------------------- #
# Simple quality heuristics (OpenCV). These are hints, NOT a leaf detector.
# --------------------------------------------------------------------------- #
def assess_image_quality(img: Image.Image) -> dict:
    arr = np.array(img)
    h, w = arr.shape[:2]
    scale = 512 / max(h, w)
    if scale < 1:
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)  # OpenCV hue range: 0-179
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green_mask = (hue >= 25) & (hue <= 95) & (sat >= 40) & (val >= 40)
    green_fraction = float(green_mask.mean())

    warnings: List[str] = []
    if blur_score < BLUR_THRESHOLD:
        warnings.append("The photo looks blurry. A sharp, close-up photo of one leaf works best.")
    if brightness < DARK_THRESHOLD:
        warnings.append("The photo is very dark. Retake it in daylight.")
    elif brightness > BRIGHT_THRESHOLD:
        warnings.append("The photo is very bright or over-exposed. Avoid direct glare.")
    if green_fraction < MIN_GREEN_FRACTION:
        warnings.append(
            "Little green foliage was found. If this is not a plant leaf, the result "
            "is meaningless (the model has no 'not a leaf' class)."
        )
    return {
        "width": w, "height": h,
        "blur_score": round(blur_score, 1),
        "brightness": round(brightness, 1),
        "green_fraction": round(green_fraction, 3),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def predict_image(img: Image.Image, loaded: LoadedModel, top_k: int = 3) -> PredictionResult:
    """Run the real pretrained model on an RGB PIL image (CPU)."""
    import torch

    quality = assess_image_quality(img)
    warnings = list(quality["warnings"])

    start = time.perf_counter()
    inputs = loaded.processor(images=img, return_tensors="pt")
    with torch.inference_mode():
        logits = loaded.model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1)
    k = min(top_k, probs.shape[0])
    values, indices = torch.topk(probs, k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    top: List[ClassScore] = []
    for p, idx in zip(values.tolist(), indices.tolist()):
        raw = loaded.id2label.get(int(idx), f"class_{idx}")
        top.append(ClassScore(int(idx), parse_label(raw), float(p)))

    best = top[0].probability
    if best >= HIGH_CONFIDENCE:
        level = "high"
    elif best >= LOW_CONFIDENCE:
        level = "moderate"
    else:
        level = "low"
        warnings.append(
            f"Low confidence ({best:.0%}). The result is unreliable: retake the photo "
            "or ask an expert."
        )
    if len(top) > 1 and (top[0].probability - top[1].probability) < AMBIGUOUS_MARGIN:
        warnings.append(
            "The top two predictions are close, so the model is unsure between them."
        )
    return PredictionResult(top, level, warnings, quality, elapsed_ms)


def predict_from_path(path: Union[str, Path], loaded: LoadedModel, top_k: int = 3) -> PredictionResult:
    return predict_image(load_image(path), loaded, top_k)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path\\to\\leaf_image.jpg")
        sys.exit(1)
    from model_utils import ModelLoadError, ModelNotFoundError, load_model
    try:
        lm = load_model()
        res = predict_from_path(sys.argv[1], lm)
    except (ModelNotFoundError, ModelLoadError) as err:
        print(f"MODEL ERROR: {err}\nRun: python model_utils.py  (downloads the model)")
        sys.exit(2)
    except InvalidImageError as err:
        print(f"IMAGE ERROR: {err}")
        sys.exit(3)
    print(f"\nTop predictions ({res.inference_ms:.0f} ms, CPU):")
    for i, s in enumerate(res.top, 1):
        print(f"  {i}. {s.parsed.display:55s} {s.probability:6.1%}")
    for w in res.warnings:
        print(f"  ! {w}")
    print("\nNot a definitive agricultural diagnosis. Consult a local expert.")
