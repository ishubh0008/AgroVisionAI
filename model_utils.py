"""CPU-friendly loader for a published PlantVillage classifier.

Model: Khawajaa/plant-disease-detector (MIT listed on model card).
The checkpoint architecture is defined in the publisher's repository. The first
run downloads the checkpoint and architecture source; subsequent runs use cache.
"""
import os
from pathlib import Path
import urllib.request
import torch
from PIL import Image, ImageOps
from torchvision import models, transforms
from huggingface_hub import hf_hub_download

REPO_ID = "Khawajaa/plant-disease-detector"
CACHE_DIR = Path.home() / ".cache" / "agrovision_ai"
MODEL_SOURCE_URL = "https://raw.githubusercontent.com/khawaja1447/plant-disease-detector/main/src/model.py"
CLASS_NAMES = [
"Apple___Apple_scab","Apple___Black_rot","Apple___Cedar_apple_rust","Apple___healthy",
"Blueberry___healthy","Cherry_(including_sour)___Powdery_mildew","Cherry_(including_sour)___healthy",
"Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot","Corn_(maize)___Common_rust_","Corn_(maize)___Northern_Leaf_Blight","Corn_(maize)___healthy",
"Grape___Black_rot","Grape___Esca_(Black_Measles)","Grape___Leaf_blight_(Isariopsis_Leaf_Spot)","Grape___healthy",
"Orange___Haunglongbing_(Citrus_greening)","Peach___Bacterial_spot","Peach___healthy",
"Pepper,_bell___Bacterial_spot","Pepper,_bell___healthy","Potato___Early_blight","Potato___Late_blight","Potato___healthy",
"Raspberry___healthy","Soybean___healthy","Squash___Powdery_mildew","Strawberry___Leaf_scorch","Strawberry___healthy",
"Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___Late_blight","Tomato___Leaf_Mold",
"Tomato___Septoria_leaf_spot","Tomato___Spider_mites Two-spotted_spider_mite",
"Tomato___Target_Spot","Tomato___Tomato_Yellow_Leaf_Curl_Virus",
"Tomato___Tomato_mosaic_virus","Tomato___healthy"
]
class ModelLoadError(RuntimeError):
    pass

def _build_model():
    """Build model using the publisher's architecture module."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    source_path = CACHE_DIR / "publisher_model.py"
    try:
        if not source_path.exists():
            urllib.request.urlretrieve(MODEL_SOURCE_URL, source_path)
        # Load source from cache as a module; do not execute arbitrary user files.
        import importlib.util
        spec = importlib.util.spec_from_file_location("agrovision_publisher_model", source_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls = getattr(module, "EfficientNetB4Classifier")
        model = cls(num_classes=38, pretrained=False)
        checkpoint_path = hf_hub_download(repo_id=REPO_ID, filename="best_model.pth", cache_dir=str(CACHE_DIR))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state, strict=True)
        model.eval()
        return model
    except Exception as exc:
        raise ModelLoadError(
            "Could not load the published crop-disease model. Check your internet connection, "
            "then try again. If this persists, see README.md → Troubleshooting. "
            f"Technical detail: {exc}"
        ) from exc

_MODEL = None
def load_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = _build_model()
    return _MODEL

_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
def preprocess_image(image):
    if not isinstance(image, Image.Image):
        raise ValueError("Expected a Pillow image.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    return _TRANSFORM(image).unsqueeze(0)
