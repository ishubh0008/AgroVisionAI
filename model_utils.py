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
    """Load the locally trained AgroVision MobileNetV3 model."""
    from pathlib import Path
    import torch
    import torch.nn as nn
    from torchvision import models

    project_dir = Path(__file__).resolve().parent
    checkpoint_path = (
        project_dir / "models" / "agrovision_mobilenetv3_v2" / "best_model.pth"
    )

    if not checkpoint_path.is_file():
        raise ModelLoadError(
            f"Trained model not found: {checkpoint_path}"
        )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        class_names = checkpoint.get("class_names")
        if not class_names:
            raise ValueError("Checkpoint has no class_names.")

        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(
            in_features, len(class_names)
        )

        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model.agrovision_class_names = class_names
        return model

    except Exception as exc:
        raise ModelLoadError(
            f"Could not load trained AgroVision model: {exc}"
        ) from exc

_MODEL = None
def load_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = _build_model()
    return _MODEL

_TRANSFORM = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])
def preprocess_image(image):
    if not isinstance(image, Image.Image):
        raise ValueError("Expected a Pillow image.")

    image = ImageOps.exif_transpose(image).convert("RGB")
    return _TRANSFORM(image).unsqueeze(0)