"""
selftest.py - checks everything that does NOT need the downloaded model:
label parsing, disease lookup, image validation, quality checks.
Run:  python selftest.py
"""
import io

import numpy as np
from PIL import Image

from disease_information import DISEASES, get_disease_info
from model_utils import normalize, parse_label
from predict import InvalidImageError, assess_image_quality, load_image

PV_LABELS_UNDERSCORE = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
# Same classes written with spaces (the other label style seen on Hugging Face).
PV_LABELS_SPACES = [l.replace("___", " ").replace("_", " ") for l in PV_LABELS_UNDERSCORE]


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.astype("uint8")).save(buf, format="PNG")
    return buf.getvalue()


def main():
    assert len(PV_LABELS_UNDERSCORE) == 38
    for style, labels in (("underscore", PV_LABELS_UNDERSCORE), ("spaces", PV_LABELS_SPACES)):
        unmatched, healthy = [], 0
        for raw in labels:
            p = parse_label(raw)
            info = get_disease_info(raw)
            healthy += p.is_healthy
            assert p.crop and p.condition, raw
            if not info["found"]:
                unmatched.append(raw)
        assert not unmatched, f"No info for: {unmatched}"
        assert healthy == 12, f"expected 12 healthy classes, got {healthy} ({style})"
        print(f"[ok] {style}-style labels: 38 parsed, 12 healthy, all have reference info")

    p = parse_label("Tomato___Late_blight")
    assert (p.crop, p.condition) == ("Tomato", "Late blight")
    p = parse_label("Pepper,_bell___Bacterial_spot")
    assert p.crop == "Pepper (bell)", p.crop
    assert get_disease_info("Tomato___Late_blight")["name"] == "Tomato late blight"
    assert get_disease_info("Potato___Late_blight")["name"] == "Potato late blight"
    assert get_disease_info("Pepper bell Bacterial spot")["name"] == "Pepper bacterial spot"
    assert get_disease_info("Totally Unknown Thing")["found"] is False
    print("[ok] parsing and lookup specifics")

    # Image validation
    green = np.zeros((300, 400, 3)); green[..., 1] = 140; green[..., 0] = 40
    noise = np.random.default_rng(0).integers(0, 255, (300, 400, 3))
    img = load_image(png_bytes(noise))
    assert img.size == (400, 300)
    for bad, label in ((b"", "empty"), (b"not an image at all", "garbage"),
                       (png_bytes(noise)[:80], "truncated"), (png_bytes(np.zeros((10, 10, 3))), "tiny")):
        try:
            load_image(bad)
            raise AssertionError(f"{label} should have been rejected")
        except InvalidImageError:
            pass
    print("[ok] invalid / empty / truncated / tiny images rejected with friendly errors")

    q_green = assess_image_quality(load_image(png_bytes(green)))
    q_noise = assess_image_quality(img)
    assert q_green["green_fraction"] > 0.9 and q_noise["green_fraction"] < 0.9
    assert any("blurry" in w for w in q_green["warnings"])  # flat image = no sharpness
    print("[ok] OpenCV quality heuristics respond sensibly")
    print(f"\nAll self-tests passed. {len(DISEASES)} disease entries in library.")


if __name__ == "__main__":
    main()
