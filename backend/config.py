"""Shared constants for the AI Waste Sorting backend."""

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "waste_classifier_best.pth"
CLASSES_JSON_PATH = PROJECT_ROOT / "ml" / "models" / "classes.json"

# Raw RealWaste class -> (category_id, UI label)
RAW_TO_UI = {
    "Plastic": ("plastic", "Plastic"),
    "Paper": ("paper", "Paper"),
    "Cardboard": ("paper", "Paper"),
    "Metal": ("metal", "Metal"),
    "Glass": ("glass", "Glass"),
    "Food Organics": ("organic", "Organic"),
    "Vegetation": ("organic", "Organic"),
    "Miscellaneous Trash": ("residual", "Residual"),
    "Textile Trash": ("residual", "Residual"),
}

# UI category_id -> disposal recommendation
DISPOSAL_RECOMMENDATIONS = {
    "plastic": "Clean and place in the recyclable collection stream.",
    "paper": "Keep dry; flatten cardboard and separate from contaminated paper.",
    "metal": "Rinse cans; separate recyclable metal containers.",
    "glass": "Handle carefully; rinse and follow local glass collection rules.",
    "organic": "Separate biodegradable food scraps for composting.",
    "residual": "Dispose of via general waste collection.",
    "ewaste": "Take to authorized e-waste collection points.",
    "hazardous": "Follow hazardous-waste disposal procedures; never mix with regular trash.",
}

# Low-confidence predictions are returned as uncertain to avoid presenting a
# weak guess as a reliable category. Calibrated on the six-class validation split.
UNCERTAINTY_THRESHOLD = 60.0

UI_CATEGORY_LABELS = {
    "plastic": "Plastic",
    "paper": "Paper",
    "metal": "Metal",
    "glass": "Glass",
    "organic": "Organic",
    "residual": "Residual",
}

# Image preprocessing
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Exact origins (kept for clarity) + a regex so any localhost / 127.0.0.1 port works —
# needed for production PWA verification served on arbitrary ports (e.g. :8080).
CORS_ORIGINS = ["http://localhost:4200", "http://127.0.0.1:4200"]
CORS_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
