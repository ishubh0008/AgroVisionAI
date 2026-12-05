"""
disease_information.py
----------------------
General, educational information about the conditions the model can name.

IMPORTANT
* This is general reference text written for a college project. It is NOT
  verified agronomic advice for any specific field, region or crop variety.
* No pesticide names or doses are given on purpose. Always follow the advice
  of a qualified local agricultural expert and the product label.

Lookup is done by *keywords* on the normalised class label, so it works whether
the model's labels look like 'Tomato___Late_blight' or 'Tomato Late blight'.
"""
from __future__ import annotations

from typing import Dict, List

from model_utils import normalize, parse_label

GENERAL_NEXT_STEPS: List[str] = [
    "Photograph several affected leaves (top and underside) in daylight, plus the whole plant.",
    "Compare your plant with trusted reference photos from an agricultural university or extension service.",
    "Contact a local agricultural expert (for example an extension officer or Krishi Vigyan Kendra in India) before spraying anything.",
    "Never apply chemicals only because an app suggested a disease; follow local advice and the product label.",
    "Avoid moving between healthy and affected plants with the same tools or wet hands.",
]

HEALTHY_INFO = {
    "name": "No disease pattern detected",
    "category": "Healthy",
    "cause": "The model did not find a pattern matching any disease class it knows.",
    "symptoms": "Leaf looks like the healthy examples the model saw during training.",
    "favoured_by": "-",
    "prevention": [
        "Keep good airflow and avoid leaving leaves wet for long periods.",
        "Water at the base of the plant rather than over the leaves where practical.",
        "Scout regularly (weekly) and remove fallen debris.",
        "Use certified, disease-free seed or planting material.",
    ],
    "next_steps": [
        "A 'healthy' result does NOT rule out nutrient problems, pests, early infection or diseases outside the model's 38 classes.",
        "If the plant still looks unwell, ask a local expert.",
    ],
}

# Each entry: match = list of substrings that must ALL appear in the normalised label.
DISEASES: List[Dict] = [
    {
        "match": ["apple", "scab"], "name": "Apple scab", "category": "Fungal",
        "cause": "Fungus Venturia inaequalis.",
        "symptoms": "Olive-green to brown, velvety spots on leaves; rough, scabby patches on fruit; early leaf drop in severe cases.",
        "favoured_by": "Cool, wet spring weather and long periods of leaf wetness.",
        "prevention": ["Rake and remove (or shred/compost properly) fallen leaves in autumn.",
                       "Prune to open the canopy so leaves dry faster.",
                       "Choose scab-resistant varieties when planting."],
        "next_steps": ["Monitor new leaves and fruit for spread.",
                       "Ask local experts about suitable protection timing for your region."],
    },
    {
        "match": ["apple", "black rot"], "name": "Apple black rot (frogeye leaf spot)", "category": "Fungal",
        "cause": "Fungus Botryosphaeria obtusa.",
        "symptoms": "Small purple-edged leaf spots with tan centres ('frogeye'), rotting fruit and cankers on branches.",
        "favoured_by": "Warm, humid weather; stressed trees; dead wood and mummified fruit left in the orchard.",
        "prevention": ["Prune out dead wood and cankers.",
                       "Remove mummified fruit from trees and ground.",
                       "Avoid wounding trees and keep them well nourished."],
        "next_steps": ["Check branches and fruit for cankers or rot.",
                       "Consult an orchard specialist about management."],
    },
    {
        "match": ["cedar", "rust"], "name": "Cedar apple rust", "category": "Fungal",
        "cause": "Fungus Gymnosporangium juniperi-virginianae, which needs both apple and juniper/red cedar to complete its life cycle.",
        "symptoms": "Bright yellow-orange spots on leaves, sometimes with small tube-like structures underneath.",
        "favoured_by": "Wet spring weather and nearby juniper/cedar hosts.",
        "prevention": ["Where practical, remove nearby juniper/cedar hosts.",
                       "Plant resistant apple varieties.",
                       "Improve airflow through pruning."],
        "next_steps": ["Check nearby junipers for galls.",
                       "Ask local experts whether treatment is needed in your area."],
    },
    {
        "match": ["cherry", "powdery mildew"], "name": "Cherry powdery mildew", "category": "Fungal",
        "cause": "Powdery mildew fungus (e.g. Podosphaera species).",
        "symptoms": "White, powdery growth on leaves; leaves may curl or distort.",
        "favoured_by": "Warm days, cool nights, moderate humidity and crowded canopies.",
        "prevention": ["Prune for light and airflow.",
                       "Avoid excess nitrogen fertiliser that causes soft new growth.",
                       "Remove badly affected shoots."],
        "next_steps": ["Check young leaves and shoots, which are usually hit first.",
                       "Seek local guidance on control options."],
    },
    {
        "match": ["corn", "gray leaf spot"], "name": "Corn gray leaf spot", "category": "Fungal",
        "cause": "Fungus Cercospora zeae-maydis (and related species).",
        "symptoms": "Narrow, rectangular tan to gray lesions running parallel to the leaf veins.",
        "favoured_by": "Warm, humid weather and crop residue left on the field.",
        "prevention": ["Rotate crops (avoid corn after corn).",
                       "Manage crop residue.",
                       "Use hybrids with better tolerance."],
        "next_steps": ["Check how far up the plant the lesions have spread.",
                       "Ask a local expert whether the level of infection needs action."],
    },
    {
        "match": ["corn", "common rust"], "name": "Corn common rust", "category": "Fungal",
        "cause": "Fungus Puccinia sorghi.",
        "symptoms": "Small, round to elongated brick-red or brown pustules on both leaf surfaces that release powdery spores.",
        "favoured_by": "Cool to moderate temperatures and high humidity or dew.",
        "prevention": ["Plant resistant hybrids.",
                       "Plant at recommended times.",
                       "Scout fields regularly during humid periods."],
        "next_steps": ["Check pustule density on upper leaves.",
                       "Consult local experts, as impact varies with timing and severity."],
    },
    {
        "match": ["corn", "northern leaf blight"], "name": "Corn northern leaf blight", "category": "Fungal",
        "cause": "Fungus Exserohilum turcicum.",
        "symptoms": "Long, cigar-shaped gray-green to tan lesions on leaves.",
        "favoured_by": "Moderate temperatures, long leaf-wet periods and residue-borne inoculum.",
        "prevention": ["Rotate crops.",
                       "Manage residue.",
                       "Choose resistant hybrids."],
        "next_steps": ["Note how early lesions appeared (early infection is more damaging).",
                       "Ask local experts about options."],
    },
    {
        "match": ["grape", "black rot"], "name": "Grape black rot", "category": "Fungal",
        "cause": "Fungus Guignardia bidwellii.",
        "symptoms": "Small brown circular leaf spots with dark borders; berries shrivel into hard black 'mummies'.",
        "favoured_by": "Warm, wet weather; mummified berries and infected canes left in the vineyard.",
        "prevention": ["Remove mummified berries and infected material.",
                       "Open the canopy for airflow and sun.",
                       "Keep weeds and grass under control."],
        "next_steps": ["Inspect clusters, since infection can damage fruit quickly.",
                       "Consult local viticulture experts about a protection programme."],
    },
    {
        "match": ["grape", "esca"], "name": "Grape esca (black measles)", "category": "Fungal (wood disease)",
        "cause": "A complex of wood-rotting fungi that infects pruning wounds and trunks.",
        "symptoms": "'Tiger-stripe' yellow/red discolouration between leaf veins; spotted berries; sudden vine decline in severe cases.",
        "favoured_by": "Pruning wounds, older vines and stress.",
        "prevention": ["Protect pruning wounds and avoid pruning in wet weather.",
                       "Remove and destroy badly affected wood.",
                       "Use clean planting material."],
        "next_steps": ["Mark affected vines and track them over the season.",
                       "Ask a vineyard specialist; trunk diseases are hard to treat."],
    },
    {
        "match": ["grape", "leaf blight"], "name": "Grape leaf blight (Isariopsis leaf spot)", "category": "Fungal",
        "cause": "Fungus Pseudocercospora vitis (Isariopsis).",
        "symptoms": "Dark brown, irregular spots on leaves, often on older leaves later in the season.",
        "favoured_by": "Warm, humid conditions and dense canopies.",
        "prevention": ["Improve canopy airflow.",
                       "Remove fallen leaves.",
                       "Avoid prolonged leaf wetness."],
        "next_steps": ["Check whether younger leaves are also affected.",
                       "Seek local advice if spread is rapid."],
    },
    {
        "match": ["orange", "haunglongbing"], "name": "Citrus greening (Huanglongbing, HLB)", "category": "Bacterial (insect-spread)",
        "cause": "Bacterium Candidatus Liberibacter spp., spread by citrus psyllids and infected plant material.",
        "symptoms": "Blotchy, asymmetrical yellow mottling of leaves; small, lopsided, poorly coloured fruit.",
        "favoured_by": "Presence of psyllid insects and movement of infected plants.",
        "prevention": ["Buy certified disease-free nursery trees.",
                       "Monitor and manage psyllids.",
                       "Follow local plant-health rules."],
        "next_steps": ["This is a serious disease with no cure. Many regions require reporting; contact local plant-health or agriculture authorities promptly.",
                       "Nutrient deficiencies can look similar, so expert confirmation (often lab testing) is important."],
    },
    {
        "match": ["peach", "bacterial spot"], "name": "Peach bacterial spot", "category": "Bacterial",
        "cause": "Bacterium Xanthomonas arboricola pv. pruni.",
        "symptoms": "Small angular water-soaked leaf spots that turn brown and may drop out ('shot-hole'); spots on fruit.",
        "favoured_by": "Warm, wet, windy weather.",
        "prevention": ["Choose less susceptible varieties.",
                       "Avoid excessive nitrogen.",
                       "Maintain good orchard airflow."],
        "next_steps": ["Check fruit and twigs for symptoms.",
                       "Ask local orchard experts about management."],
    },
    {
        "match": ["pepper", "bacterial spot"], "name": "Pepper bacterial spot", "category": "Bacterial",
        "cause": "Bacteria of the genus Xanthomonas; often seed-borne.",
        "symptoms": "Small water-soaked leaf spots turning brown, sometimes with yellow halos; raised scabby spots on fruit.",
        "favoured_by": "Warm, wet, humid weather; splashing water; working with wet plants.",
        "prevention": ["Use certified or treated seed and healthy transplants.",
                       "Rotate away from peppers/tomatoes for 2-3 years.",
                       "Avoid overhead irrigation and handling wet plants."],
        "next_steps": ["Remove and bag badly affected plant parts if advised locally.",
                       "Ask a local expert about control options."],
    },
    {
        "match": ["potato", "early blight"], "name": "Potato early blight", "category": "Fungal",
        "cause": "Fungus Alternaria solani.",
        "symptoms": "Dark brown lesions with concentric rings ('target' pattern), usually on older leaves first.",
        "favoured_by": "Warm weather alternating wet/dry, plant stress and low nitrogen.",
        "prevention": ["Rotate crops.",
                       "Use certified seed tubers.",
                       "Keep plants well nourished and watered."],
        "next_steps": ["Check whether lesions are moving up the plant.",
                       "Consult local experts if spread is rapid."],
    },
    {
        "match": ["potato", "late blight"], "name": "Potato late blight", "category": "Oomycete (water mould)",
        "cause": "Phytophthora infestans.",
        "symptoms": "Dark, water-soaked blotches on leaves; white fuzzy growth underneath in humid weather; tuber rot.",
        "favoured_by": "Cool, wet, humid weather. It can spread very fast.",
        "prevention": ["Use certified seed and destroy cull piles and volunteer plants.",
                       "Avoid prolonged leaf wetness.",
                       "Scout frequently in cool, wet weather."],
        "next_steps": ["Treat as time-sensitive: contact a local expert soon, because late blight can destroy a crop quickly.",
                       "Follow local guidance on removing infected plants (do not compost them)."],
    },
    {
        "match": ["squash", "powdery mildew"], "name": "Squash powdery mildew", "category": "Fungal",
        "cause": "Powdery mildew fungi (e.g. Podosphaera xanthii).",
        "symptoms": "White powdery patches on leaf surfaces; leaves yellow and dry out.",
        "favoured_by": "Warm days, high humidity, crowded or shaded plants.",
        "prevention": ["Give plants space and sunlight.",
                       "Choose resistant varieties.",
                       "Remove heavily infected leaves."],
        "next_steps": ["Check both leaf surfaces and the stems.",
                       "Ask local experts about control timing."],
    },
    {
        "match": ["strawberry", "leaf scorch"], "name": "Strawberry leaf scorch", "category": "Fungal",
        "cause": "Fungus Diplocarpon earlianum.",
        "symptoms": "Many small purple spots that merge, giving leaves a scorched look.",
        "favoured_by": "Wet weather, dense plantings and old infected leaves.",
        "prevention": ["Remove old infected leaves after harvest.",
                       "Plant resistant varieties and give adequate spacing.",
                       "Avoid overhead irrigation."],
        "next_steps": ["Check how many leaves are affected.",
                       "Ask local experts about management."],
    },
    {
        "match": ["tomato", "bacterial spot"], "name": "Tomato bacterial spot", "category": "Bacterial",
        "cause": "Bacteria of the genus Xanthomonas; often seed-borne.",
        "symptoms": "Small dark water-soaked spots with yellow halos on leaves; rough scabby spots on fruit.",
        "favoured_by": "Warm, wet weather and splashing water.",
        "prevention": ["Use clean seed and healthy transplants.",
                       "Rotate crops and avoid overhead irrigation.",
                       "Do not handle plants when wet."],
        "next_steps": ["Remove severely affected plants if local experts advise.",
                       "Disinfect tools between plants."],
    },
    {
        "match": ["tomato", "early blight"], "name": "Tomato early blight", "category": "Fungal",
        "cause": "Fungi of the genus Alternaria.",
        "symptoms": "Brown spots with concentric rings and yellow surroundings, starting on lower leaves.",
        "favoured_by": "Warm, humid weather and stressed plants.",
        "prevention": ["Rotate crops.", "Mulch and stake plants to limit soil splash.",
                       "Water at the base."],
        "next_steps": ["Remove lowest affected leaves if advised.",
                       "Monitor upward spread."],
    },
    {
        "match": ["tomato", "late blight"], "name": "Tomato late blight", "category": "Oomycete (water mould)",
        "cause": "Phytophthora infestans.",
        "symptoms": "Greasy gray-green blotches on leaves, white fuzzy growth underneath in humid weather, dark stem lesions, firm brown fruit rot.",
        "favoured_by": "Cool, wet, humid weather. It can spread very fast.",
        "prevention": ["Use healthy transplants.", "Avoid prolonged leaf wetness.",
                       "Scout frequently in cool, wet weather."],
        "next_steps": ["Treat as time-sensitive: contact a local expert soon.",
                       "Follow local guidance on removing infected plants (do not compost them)."],
    },
    {
        "match": ["tomato", "leaf mold"], "name": "Tomato leaf mold", "category": "Fungal",
        "cause": "Fungus Passalora fulva (Fulvia fulva).",
        "symptoms": "Pale green/yellow patches on upper leaf surfaces with olive-green to brown mold underneath.",
        "favoured_by": "High humidity, poor ventilation (common in greenhouses and tunnels).",
        "prevention": ["Increase ventilation and reduce humidity.",
                       "Avoid wetting leaves.", "Use resistant varieties where available."],
        "next_steps": ["Check the underside of leaves.", "Improve airflow right away."],
    },
    {
        "match": ["tomato", "septoria"], "name": "Tomato Septoria leaf spot", "category": "Fungal",
        "cause": "Fungus Septoria lycopersici.",
        "symptoms": "Many small circular spots with gray-white centres and dark borders, often with tiny black specks; lower leaves first.",
        "favoured_by": "Warm, wet weather and splashing water.",
        "prevention": ["Rotate crops.", "Mulch and stake plants.",
                       "Remove infected lower leaves and avoid overhead watering."],
        "next_steps": ["Monitor upward spread.", "Ask local experts about options."],
    },
    {
        "match": ["tomato", "spider mite"], "name": "Tomato spider mite damage", "category": "Pest (not a disease)",
        "cause": "Two-spotted spider mites (Tetranychus urticae), tiny sap-sucking pests.",
        "symptoms": "Fine yellow stippling, bronzing of leaves, and sometimes fine webbing on the underside.",
        "favoured_by": "Hot, dry, dusty conditions and water-stressed plants.",
        "prevention": ["Check leaf undersides regularly with a hand lens.",
                       "Avoid plant stress and dust.", "Protect natural predators of mites."],
        "next_steps": ["Confirm mites with a hand lens or by tapping a leaf over white paper.",
                       "Ask local experts before using any miticide, since misuse can worsen outbreaks."],
    },
    {
        "match": ["tomato", "target spot"], "name": "Tomato target spot", "category": "Fungal",
        "cause": "Fungus Corynespora cassiicola.",
        "symptoms": "Brown spots with concentric rings and yellow halos on leaves; spots on stems and fruit.",
        "favoured_by": "Warm, humid weather and dense canopies.",
        "prevention": ["Improve airflow.", "Rotate crops.", "Remove plant debris."],
        "next_steps": ["Check stems and fruit.", "Consult local experts."],
    },
    {
        "match": ["tomato", "yellow leaf curl"], "name": "Tomato yellow leaf curl virus", "category": "Viral (whitefly-spread)",
        "cause": "Begomovirus transmitted by the whitefly Bemisia tabaci.",
        "symptoms": "Upward curling and yellowing of leaves, stunted plants, flower drop and poor fruit set.",
        "favoured_by": "High whitefly populations, warm weather and nearby infected plants or weeds.",
        "prevention": ["Control whiteflies and weeds.", "Use insect-proof nets for nurseries.",
                       "Use tolerant varieties where available and remove infected plants early."],
        "next_steps": ["There is no cure for infected plants; confirm with a local expert.",
                       "Check for whiteflies on leaf undersides."],
    },
    {
        "match": ["tomato", "mosaic virus"], "name": "Tomato mosaic virus", "category": "Viral",
        "cause": "A tobamovirus that spreads through hands, tools, seed and plant contact.",
        "symptoms": "Mottled light/dark green mosaic patterns, distorted or fern-like leaves, poor growth.",
        "favoured_by": "Contaminated tools, hands and seed; handling plants frequently.",
        "prevention": ["Use certified seed and resistant varieties.",
                       "Wash hands and disinfect tools between plants.",
                       "Remove infected plants."],
        "next_steps": ["There is no cure for infected plants; confirm with a local expert.",
                       "Avoid touching healthy plants after handling infected ones."],
    },
]

GENERIC_INFO = {
    "name": "Condition not in the reference library",
    "category": "Unknown",
    "cause": "No reference entry exists for this class label in this project.",
    "symptoms": "Not available.",
    "favoured_by": "Not available.",
    "prevention": ["Practise good field hygiene and scout regularly.",
                   "Use certified seed or planting material."],
    "next_steps": ["Ask a local agricultural expert to identify the problem."],
}


def get_disease_info(raw_label: str) -> Dict:
    """Return the info dict for a raw class label (always returns something)."""
    norm = normalize(raw_label)
    parsed = parse_label(raw_label)

    for entry in DISEASES:
        if all(k in norm for k in entry["match"]):
            return {**entry, "found": True}

    if parsed.is_healthy:
        info = dict(HEALTHY_INFO)
        info["name"] = f"{parsed.crop}: no disease pattern detected"
        info["found"] = True
        return info

    info = dict(GENERIC_INFO)
    info["found"] = False
    return info
