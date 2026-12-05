"""
model_utils.py
--------------
Everything related to *finding, downloading and loading* the pretrained model,
plus label parsing helpers.

Model used (real, publicly accessible, pretrained for plant diseases):
    Hugging Face repo : linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification
    Architecture      : MobileNetV2 (fine-tuned from google/mobilenet_v2_1.0_224)
    Framework/format  : PyTorch weights loaded with Hugging Face `transformers`
    Classes           : 38 (PlantVillage: 14 crops, healthy + diseased)
    Input size        : 224 x 224 RGB

Class labels are NOT hardcoded here: they are read from the model's own
config.json (`id2label`) so they always match the downloaded weights.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# Avoid a noisy (harmless) warning on Windows when symlinks are unavailable.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_REPO_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
# Pinned commit so everyone downloads exactly the same files. If this commit is
# ever unavailable, download_model() automatically falls back to "main".
MODEL_REVISION = "c1861579a670fb6232258805b801cd4137cb7176"
MODEL_PAGE_URL = f"https://huggingface.co/{MODEL_REPO_ID}"

MODEL_DIR = PROJECT_ROOT / "models" / "plant_disease_mobilenetv2"
RESULTS_DIR = PROJECT_ROOT / "results"
EVAL_RESULTS_PATH = RESULTS_DIR / "evaluation_results.json"
LOCAL_DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
REQUIRED_FILES = ("config.json",)  # plus one weight file from WEIGHT_FILES

# Metrics that the model author reports on the Hugging Face model card.
# They are self-reported and NOT reproduced by this project.
MODEL_CARD_REPORTED = {
    "accuracy": 0.9541,
    "cross_entropy_loss": 0.15,
    "source": MODEL_PAGE_URL,
}


class ModelNotFoundError(RuntimeError):
    """Raised when the local model files are missing or incomplete."""


class ModelDownloadError(RuntimeError):
    """Raised when the first-run download fails."""


class ModelLoadError(RuntimeError):
    """Raised when files exist but the model cannot be loaded."""


@dataclass
class LoadedModel:
    model: object
    processor: object
    id2label: Dict[int, str]
    processor_is_fallback: bool = False
    model_dir: Path = MODEL_DIR


# --------------------------------------------------------------------------- #
# File checks
# --------------------------------------------------------------------------- #
def check_model_files(model_dir: Path = MODEL_DIR) -> Tuple[bool, List[str]]:
    """Return (is_complete, list_of_missing_items)."""
    model_dir = Path(model_dir)
    missing: List[str] = []
    for name in REQUIRED_FILES:
        if not (model_dir / name).is_file():
            missing.append(name)
    if not any((model_dir / w).is_file() for w in WEIGHT_FILES):
        missing.append(" or ".join(WEIGHT_FILES))
    return (len(missing) == 0, missing)


def model_is_available(model_dir: Path = MODEL_DIR) -> bool:
    return check_model_files(model_dir)[0]


def read_id2label(model_dir: Path = MODEL_DIR) -> Dict[int, str]:
    """Read class labels directly from the model's config.json."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        raise ModelNotFoundError(f"config.json not found in {model_dir}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    raw = cfg.get("id2label") or {}
    if not raw:
        raise ModelLoadError("config.json has no 'id2label' class list.")
    return {int(k): str(v) for k, v in raw.items()}


# --------------------------------------------------------------------------- #
# Download (first run only; needs internet)
# --------------------------------------------------------------------------- #
def download_model(model_dir: Path = MODEL_DIR) -> Path:
    """
    Download the model files from Hugging Face into `model_dir`.
    Needs internet once; afterwards everything runs offline.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise ModelDownloadError(
            "The 'huggingface_hub' package is not installed. "
            "Run: python -m pip install -r requirements.txt"
        ) from exc

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    patterns = [
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "README.md",
    ]

    last_error: Optional[Exception] = None
    for revision in (MODEL_REVISION, None):  # pinned commit first, then main
        try:
            snapshot_download(
                repo_id=MODEL_REPO_ID,
                revision=revision,
                local_dir=str(model_dir),
                allow_patterns=patterns,
            )
            ok, missing = check_model_files(model_dir)
            if ok:
                return model_dir
            last_error = ModelDownloadError(
                "Download finished but these files are missing: " + ", ".join(missing)
            )
        except Exception as exc:  # network errors, revision not found, etc.
            last_error = exc

    raise ModelDownloadError(
        "Could not download the model. Check your internet connection, "
        "firewall/VPN, and free disk space, then try again.\n"
        f"Details: {last_error}"
    )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_model(model_dir: Path = MODEL_DIR) -> LoadedModel:
    """Load the model + image processor strictly from local files (offline)."""
    ok, missing = check_model_files(model_dir)
    if not ok:
        raise ModelNotFoundError(
            "Model files are missing: " + ", ".join(missing)
            + f". Expected folder: {model_dir}"
        )
    try:
        import torch  # noqa: F401
        from transformers import (
            AutoImageProcessor,
            AutoModelForImageClassification,
            MobileNetV2ImageProcessor,
        )
    except ImportError as exc:
        raise ModelLoadError(
            "Missing Python packages (torch / transformers). "
            "Run: python -m pip install -r requirements.txt"
        ) from exc

    try:
        model = AutoModelForImageClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )
        model.eval()
    except Exception as exc:
        raise ModelLoadError(
            "The model files exist but could not be loaded. The download may be "
            "corrupted - delete the folder 'models/plant_disease_mobilenetv2' and "
            f"download again.\nDetails: {exc}"
        ) from exc

    processor_is_fallback = False
    try:
        processor = AutoImageProcessor.from_pretrained(
            str(model_dir), local_files_only=True
        )
    except Exception:
        # preprocessor_config.json missing: fall back to MobileNetV2 defaults.
        processor = MobileNetV2ImageProcessor()
        processor_is_fallback = True

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    return LoadedModel(
        model=model,
        processor=processor,
        id2label=id2label,
        processor_is_fallback=processor_is_fallback,
        model_dir=Path(model_dir),
    )


# --------------------------------------------------------------------------- #
# Label parsing (works for both 'Apple___Apple_scab' and 'Apple Apple scab')
# --------------------------------------------------------------------------- #
def normalize(text: str) -> str:
    """Lowercase, replace every non-alphanumeric run with one space."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


_CROP_PREFIXES = [
    "cherry including sour",
    "pepper bell",
    "corn maize",
    "apple", "blueberry", "cherry", "corn", "grape", "orange", "peach",
    "pepper", "potato", "raspberry", "soybean", "squash", "strawberry",
    "tomato",
]
_CROP_DISPLAY = {
    "cherry including sour": "Cherry (incl. sour)",
    "pepper bell": "Pepper (bell)",
    "corn maize": "Corn (maize)",
    "pepper": "Pepper (bell)",
    "corn": "Corn (maize)",
}


def _display_crop(crop_norm: str) -> str:
    return _CROP_DISPLAY.get(crop_norm, crop_norm.title())


def _tidy_condition(text: str) -> str:
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip(" _-")
    return text[:1].upper() + text[1:] if text else text


@dataclass
class ParsedLabel:
    raw: str
    crop: str
    condition: str
    is_healthy: bool

    @property
    def display(self) -> str:
        return f"{self.crop} - {self.condition}"


def parse_label(raw: str) -> ParsedLabel:
    """Split a raw class label into crop + condition."""
    raw = str(raw)
    if "___" in raw:
        crop_raw, cond_raw = raw.split("___", 1)
        crop = _display_crop(normalize(crop_raw))
        condition = _tidy_condition(cond_raw)
    else:
        norm = normalize(raw)
        crop_key = next(
            (p for p in _CROP_PREFIXES if norm == p or norm.startswith(p + " ")), None
        )
        if crop_key:
            n_words = len(crop_key.split())
            words = raw.replace("_", " ").split()
            condition = _tidy_condition(" ".join(words[n_words:]))
            crop = _display_crop(crop_key)
        else:
            words = raw.replace("_", " ").split()
            crop = words[0].title() if words else "Unknown"
            condition = _tidy_condition(" ".join(words[1:]))
    is_healthy = "healthy" in normalize(condition)
    return ParsedLabel(raw=raw, crop=crop, condition=condition or "Unknown",
                       is_healthy=is_healthy)


# --------------------------------------------------------------------------- #
# Optional evaluation results (produced by evaluate_local.py)
# --------------------------------------------------------------------------- #
def load_evaluation_results() -> Optional[dict]:
    """Return measured results if evaluate_local.py has been run, else None."""
    if not EVAL_RESULTS_PATH.is_file():
        return None
    try:
        with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


if __name__ == "__main__":
    # `python model_utils.py` downloads the model (first run) and checks it.
    ok, missing = check_model_files()
    if ok:
        print(f"Model already present in: {MODEL_DIR}")
    else:
        print("Downloading model (needs internet, one time only)...")
        path = download_model()
        print(f"Done. Files saved to: {path}")
    lm = load_model()
    print(f"Loaded OK. {len(lm.id2label)} classes. First 3 labels:")
    for i in range(min(3, len(lm.id2label))):
        print(f"  {i}: {lm.id2label[i]} -> {parse_label(lm.id2label[i]).display}")
