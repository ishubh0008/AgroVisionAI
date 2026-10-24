"""Cautious, crop-aware guidance for AgroVision AI.

Advice is educational and intentionally avoids prescribing pesticides. Confirm
suspected disease with a local agricultural extension officer before treatment.
"""

def format_label(label):
    return label.replace("___", " — ").replace("_", " ").replace("(", "").replace(")", "").strip()

def get_guidance(label):
    lower = label.lower()
    crop_raw = label.split("___")[0]
    crop = crop_raw.replace("_", " ").replace("(including", "").replace(")", "").strip()
    disease = label.split("___", 1)[1] if "___" in label else label
    disease_text = disease.replace("_", " ").strip()

    if "healthy" in lower:
        return {
            "summary": f"The model ranked this image as a healthy-looking {crop} leaf. This does not rule out early disease or problems elsewhere on the plant.",
            "steps": [
                f"Continue routine scouting of {crop} plants and compare new growth with unaffected plants.",
                "Use clean tools, suitable spacing and crop-appropriate watering; avoid keeping foliage wet longer than necessary.",
                "If symptoms appear or spread, take clear photos of several leaves and confirm with a local agricultural expert."
            ]
        }

    general = [
        f"Inspect several {crop} plants, including both affected and unaffected leaves, and note how quickly symptoms are spreading.",
        "Remove or isolate affected plant material only where appropriate for this crop and local guidance; clean tools between plants.",
        f"Check recent weather, irrigation, drainage and any spray history. The model's leading class is {disease_text}, but look-alike symptoms can have different causes.",
        "Ask a local agricultural extension officer to confirm the diagnosis and recommend locally approved controls before applying any pesticide."
    ]

    if "virus" in lower or "mosaic" in lower or "greening" in lower:
        summary = f"The model's leading class is associated with {disease_text} in {crop}. Viral or greening-like symptoms need careful confirmation because nutrient stress and other problems can look similar."
        general = [
            f"Do not move potentially infected {crop} seedlings or plant material to another field until the cause is assessed.",
            "Check for possible insect vectors without assuming they are responsible; use locally recommended integrated pest-management guidance.",
            "Photograph symptom patterns across multiple plants and seek prompt advice from an agricultural extension officer. Management depends on the crop and region.",
            "Do not apply a pesticide solely because of this model result."
        ]
    elif "rust" in lower:
        summary = f"The model's leading class is consistent with a rust-like disease pattern on {crop}; visual confirmation is needed."
        general = [
            f"Scout nearby {crop} plants for similar orange, brown or rust-coloured pustules and record whether symptoms are spreading.",
            "Avoid unnecessary leaf wetness where practical and maintain crop-appropriate spacing and field hygiene.",
            "Ask a local agricultural expert to confirm the disease and discuss resistant varieties or locally approved controls.",
            "Do not select a fungicide solely from this AI prediction."
        ]
    elif "powdery" in lower or "mildew" in lower:
        summary = f"The model's leading class is associated with {disease_text} on {crop}. Several leaf conditions can resemble mildew in photographs."
        general = [
            f"Check whether a powdery coating is present on more than one {crop} leaf and inspect new growth.",
            "Improve airflow and avoid overcrowding where practical; follow crop-specific advice about irrigation and plant debris.",
            "Confirm the diagnosis with an agricultural expert before choosing any treatment."
        ]
    elif "blight" in lower or "spot" in lower or "scab" in lower:
        summary = f"The model's leading class is associated with {disease_text} on {crop}. Leaf spots and blights can have fungal, bacterial or non-infectious causes."
        general = [
            f"Inspect {crop} leaves, stems and nearby plants for symptom patterns; record when symptoms started and whether they follow leaf veins.",
            "Avoid overhead watering when practical, improve airflow and clean tools; remove plant debris only when appropriate for this crop.",
            "Ask an agricultural expert to distinguish disease from nutrient, weather or chemical injury before treatment."
        ]
    return {"summary": summary if 'summary' in locals() else f"The model's leading class is associated with {disease_text} on {crop}. Similar-looking symptoms can have different causes.",
            "steps": general}
