
import torch
from collections import defaultdict
from model_utils import load_model, preprocess_image, ModelLoadError


def get_crop_name(class_name):
    return class_name.split("___", 1)[0]


def predict_image(image):
    model = load_model()
    tensor = preprocess_image(image)
    class_names = model.agrovision_class_names

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    crop_scores = defaultdict(float)

    for index, class_name in enumerate(class_names):
        crop_name = get_crop_name(class_name)
        crop_scores[crop_name] += float(probabilities[index])

    selected_crop = max(crop_scores, key=crop_scores.get)

    # Diagnostic 1: highest crop scores
    print("\n--- AGROVISION DIAGNOSTICS ---")
    print(
        "CROP SCORES:",
        sorted(crop_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    )

    crop_confidence = crop_scores[selected_crop]

    crop_indices = [
        i for i, name in enumerate(class_names)
        if get_crop_name(name) == selected_crop
    ]

    selected_index = max(
        crop_indices,
        key=lambda i: float(probabilities[i])
    )

    selected_label = class_names[selected_index]
    raw_confidence = float(probabilities[selected_index])

    # Diagnostic 2: highest individual class scores
    top_indices = torch.topk(probabilities, k=5).indices

    print("SELECTED CLASS:", selected_label)
    print("RAW TOP 5:")
    for i in top_indices:
        index = int(i)
        print(
            class_names[index],
            round(float(probabilities[index]), 4)
        )
    print("--- END DIAGNOSTICS ---\n")

    k = min(3, len(class_names))
    scores, indices = torch.topk(probabilities, k=k)

    top = [
        {
            "label": class_names[int(index)],
            "score": float(score),
        }
        for score, index in zip(scores, indices)
    ]

    disease_confidence = (
        raw_confidence / crop_confidence
        if crop_confidence > 0 else 0.0
    )

    return {
        "crop": selected_crop,
        "crop_confidence": crop_confidence,
        "label": selected_label,
        "confidence": raw_confidence,
        "disease_confidence": disease_confidence,
        "top3": top,
    }
