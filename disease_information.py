
"""Disease-specific educational guidance for AgroVision AI.

Covers all 38 PlantVillage Version 2 classes.
No automatic pesticide doses or fertilizer prescriptions.
Confirm diagnosis and local management with an agricultural expert.
"""


def format_label(label):
    return (
        label.replace("___", " — ")
        .replace("_", " ")
        .replace("(", "")
        .replace(")", "")
        .strip()
    )


# Every class in the Version 2 checkpoint is mapped explicitly.
CLASS_GUIDANCE = {
    "Apple___Apple_scab": "scab",
    "Apple___Black_rot": "fungal_rot",
    "Apple___Cedar_apple_rust": "rust",
    "Apple___healthy": "healthy",

    "Blueberry___healthy": "healthy",

    "Cherry_(including_sour)___Powdery_mildew": "powdery",
    "Cherry_(including_sour)___healthy": "healthy",

    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "leaf_spot",
    "Corn_(maize)___Common_rust_": "rust",
    "Corn_(maize)___Northern_Leaf_Blight": "blight",
    "Corn_(maize)___healthy": "healthy",

    "Grape___Black_rot": "fungal_rot",
    "Grape___Esca_(Black_Measles)": "esca",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "leaf_spot",
    "Grape___healthy": "healthy",

    "Orange___Haunglongbing_(Citrus_greening)": "citrus_greening",

    "Peach___Bacterial_spot": "bacterial",
    "Peach___healthy": "healthy",

    "Pepper,_bell___Bacterial_spot": "bacterial",
    "Pepper,_bell___healthy": "healthy",

    "Potato___Early_blight": "early_blight",
    "Potato___Late_blight": "late_blight",
    "Potato___healthy": "healthy",

    "Raspberry___healthy": "healthy",

    "Soybean___healthy": "healthy",

    "Squash___Powdery_mildew": "powdery",

    "Strawberry___Leaf_scorch": "leaf_scorch",
    "Strawberry___healthy": "healthy",

    "Tomato___Bacterial_spot": "bacterial",
    "Tomato___Early_blight": "early_blight",
    "Tomato___Late_blight": "late_blight",
    "Tomato___Leaf_Mold": "leaf_mold",
    "Tomato___Septoria_leaf_spot": "leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "spider_mites",
    "Tomato___Target_Spot": "leaf_spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "viral",
    "Tomato___Tomato_mosaic_virus": "viral",
    "Tomato___healthy": "healthy",
}


GUIDANCE = {
    "healthy": {
        "summary": (
            "The model classified this image as a healthy-looking leaf. "
            "This does not rule out early disease or problems elsewhere "
            "on the plant."
        ),
        "steps": [
            "Continue regular inspection of leaves, stems and new growth.",
            "Use clean tools, suitable plant spacing and crop-appropriate irrigation.",
            "Monitor for new spots, yellowing, curling or unusual growth.",
        ],
    },

    "scab": {
        "summary": (
            "Apple scab is a fungal disease that can cause olive-coloured "
            "spots on leaves and blemishes on fruit."
        ),
        "steps": [
            "Inspect leaves and fruit for characteristic scab lesions.",
            "Remove fallen infected leaves where practical to reduce sources of infection.",
            "Improve canopy airflow through appropriate orchard management.",
            "Ask a local horticulture expert about resistant varieties and locally approved disease management.",
        ],
    },

    "fungal_rot": {
        "summary": (
            "The predicted condition is associated with fungal infection "
            "and may affect leaves, fruit or other plant tissues."
        ),
        "steps": [
            "Inspect affected fruit, leaves, stems and nearby plants for dark or rotting lesions.",
            "Remove severely affected plant material where appropriate and dispose of it according to local guidance.",
            "Avoid plant injuries and prolonged moisture on susceptible tissues.",
            "Confirm the pathogen before selecting a crop-specific control.",
        ],
    },

    "rust": {
        "summary": (
            "The predicted condition is a rust disease. Rust fungi can "
            "produce orange, yellow or brown pustule-like lesions."
        ),
        "steps": [
            "Inspect both leaf surfaces for rust-coloured pustules.",
            "Check nearby plants for similar symptoms and monitor spread.",
            "Maintain appropriate spacing and avoid unnecessary leaf wetness.",
            "Discuss resistant varieties and locally approved management with an agricultural expert.",
        ],
    },

    "powdery": {
        "summary": (
            "Powdery mildew is a fungal disease commonly associated with "
            "a white or grey powder-like coating on plant surfaces."
        ),
        "steps": [
            "Check several leaves for a powdery coating, especially on young growth.",
            "Improve airflow and avoid overcrowding where practical.",
            "Remove heavily affected material only where appropriate for the crop.",
            "Confirm the disease before choosing a treatment.",
        ],
    },

    "leaf_spot": {
        "summary": (
            "The predicted condition is a leaf-spot disease. Different "
            "fungal and bacterial pathogens can cause similar-looking spots."
        ),
        "steps": [
            "Inspect multiple leaves for spot shape, colour, margins and distribution.",
            "Avoid overhead irrigation where practical and reduce prolonged leaf wetness.",
            "Clean tools and manage infected crop debris according to crop-specific guidance.",
            "Confirm the causal organism before choosing disease controls.",
        ],
    },

    "blight": {
        "summary": (
            "The predicted condition is a leaf blight associated with "
            "progressive tissue damage. Confirmation is important because "
            "other stresses can resemble blight."
        ),
        "steps": [
            "Inspect lower and upper leaves for expanding lesions and damaged tissue.",
            "Monitor neighbouring plants for similar symptoms.",
            "Use crop rotation and appropriate field sanitation where applicable.",
            "Seek local advice about resistant varieties and disease management.",
        ],
    },

    "early_blight": {
        "summary": (
            "Early blight commonly produces brown lesions, often with "
            "concentric rings, particularly on older leaves."
        ),
        "steps": [
            "Look for target-like brown lesions, often beginning on older leaves.",
            "Avoid splashing soil onto foliage and avoid unnecessary overhead watering.",
            "Remove affected lower leaves where appropriate and maintain good plant spacing.",
            "Use crop rotation and confirm the diagnosis before treatment.",
        ],
    },

    "late_blight": {
        "summary": (
            "Late blight can spread rapidly in favourable conditions and "
            "may cause water-soaked lesions followed by brown or dark tissue."
        ),
        "steps": [
            "Inspect leaves, stems and nearby plants promptly for rapidly expanding lesions.",
            "Avoid moving potentially infected plant material between fields.",
            "Seek prompt agricultural advice, particularly after cool, wet weather.",
            "Do not delay confirmation if symptoms are spreading quickly.",
        ],
    },

    "leaf_mold": {
        "summary": (
            "Tomato leaf mold is commonly associated with pale or yellow "
            "patches on upper leaf surfaces and fungal growth underneath."
        ),
        "steps": [
            "Inspect the underside of leaves for olive-green or grey fungal growth.",
            "Improve ventilation and reduce excessive humidity around plants.",
            "Avoid prolonged leaf wetness and remove affected debris appropriately.",
            "Confirm the condition before choosing a treatment.",
        ],
    },

    "bacterial": {
        "summary": (
            "The predicted condition is bacterial spot. Bacterial diseases "
            "can cause dark, water-soaked or angular lesions on leaves and fruit."
        ),
        "steps": [
            "Inspect several plants for water-soaked spots and possible fruit lesions.",
            "Avoid handling wet plants and clean tools between affected and healthy areas.",
            "Use clean planting material and avoid overhead irrigation where practical.",
            "Ask an agricultural expert to confirm the bacterial cause and locally appropriate controls.",
        ],
    },

    "viral": {
        "summary": (
            "The predicted condition is associated with a plant virus. "
            "Mosaic patterns, leaf curling and yellowing can also have "
            "other causes, so confirmation is essential."
        ),
        "steps": [
            "Inspect new growth for mosaic patterns, curling, yellowing or stunting.",
            "Do not move potentially infected seedlings or planting material to other fields.",
            "Check for insect vectors and seek locally appropriate integrated pest-management advice.",
            "Ask an agricultural expert about removing confirmed infected plants and preventing further spread.",
            "Remember that pesticides do not cure a virus-infected plant.",
        ],
    },

    "citrus_greening": {
        "summary": (
            "The predicted condition is citrus greening, also called "
            "Huanglongbing. It is a serious bacterial disease associated "
            "with uneven leaf mottling and declining tree health."
        ),
        "steps": [
            "Inspect leaves for uneven blotchy mottling and check fruit for abnormal development.",
            "Seek prompt confirmation from a citrus specialist or agricultural extension officer.",
            "Check for Asian citrus psyllid under local integrated pest-management guidance.",
            "Use certified healthy planting material and follow local disease-management regulations.",
            "Do not assume fertilizer alone can cure an infected tree.",
        ],
    },

    "esca": {
        "summary": (
            "Grape Esca is a complex grapevine trunk disease associated "
            "with leaf symptoms, wood damage and possible vine decline."
        ),
        "steps": [
            "Inspect leaves for characteristic interveinal discoloration and look for vine decline.",
            "Check trunks and pruning wounds for signs of wood damage.",
            "Avoid unnecessary injuries during pruning and use clean tools.",
            "Consult a grape-production specialist about affected vines and local management practices.",
        ],
    },

    "leaf_scorch": {
        "summary": (
            "The predicted condition is strawberry leaf scorch, which can "
            "produce reddish-purple spots and dry or scorched leaf tissue."
        ),
        "steps": [
            "Inspect older leaves for small purple or reddish spots and dry margins.",
            "Remove severely affected leaves where appropriate.",
            "Maintain suitable plant spacing and avoid prolonged leaf wetness.",
            "Check irrigation and root health because drought and other stresses can also cause scorching.",
        ],
    },

    "spider_mites": {
        "summary": (
            "The predicted condition is spider-mite damage. Feeding can "
            "cause fine stippling, bronzing and sometimes webbing."
        ),
        "steps": [
            "Inspect leaf undersides with a magnifier for mites, eggs and fine webbing.",
            "Check several plants to understand the extent of infestation.",
            "Avoid unnecessary broad-spectrum insecticide use that may harm beneficial predators.",
            "Ask a local expert about integrated mite management and locally approved controls.",
        ],
    },
}


def get_guidance(label):
    """Return educational guidance for a Version 2 model class."""

    category = CLASS_GUIDANCE.get(label)

    if category is None:
        crop_raw = label.split("___")[0]
        crop = crop_raw.replace("_", " ").strip()
        disease = label.split("___", 1)[-1].replace("_", " ").strip()

        return {
            "summary": (
                f"The model returned {disease} for {crop}, but this label "
                "does not yet have verified disease-specific guidance."
            ),
            "steps": [
                "Do not apply pesticide or fertilizer based only on this prediction.",
                "Take clear photographs of affected and healthy plant parts.",
                "Ask a local agricultural extension officer to confirm the problem.",
            ],
        }

    return GUIDANCE[category]
