"""AI Waste Sorting API - real MobileNetV2 inference on uploaded waste images."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms

from config import (
    CORS_ORIGINS,
    CORS_ORIGIN_REGEX,
    DISPOSAL_RECOMMENDATIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODEL_PATH,
    RAW_TO_UI,
    UI_CATEGORY_LABELS,
    UNCERTAINTY_THRESHOLD,
)

model: nn.Module | None = None
class_names: list[str] = []
model_loaded = False

_preprocess = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def _load_model() -> None:
    """Load the trained checkpoint if present; leave model_loaded=False otherwise."""
    global model, class_names, model_loaded
    if not MODEL_PATH.exists():
        print(f"[startup] No checkpoint at {MODEL_PATH} - /classify returns 503 until trained.")
        return
    try:
        checkpoint = torch.load(MODEL_PATH, map_location="cpu")
        names = checkpoint.get("class_names")
        if not names:
            raise ValueError("checkpoint is missing 'class_names'")
        class_names = [str(n) for n in names]
        net = models.mobilenet_v2(weights=None)  # architecture only; weights come from the checkpoint
        net.classifier[1] = nn.Linear(1280, len(class_names))
        net.load_state_dict(checkpoint["model_state_dict"])
        net.eval()
        model = net
        model_loaded = True
        print(
            f"[startup] Loaded waste classifier: {len(class_names)} classes, "
            f"val_acc={checkpoint.get('val_acc')} (epoch {checkpoint.get('epoch')})"
        )
    except Exception as exc:  # noqa: BLE001 - never crash the API over a bad checkpoint
        model = None
        class_names = []
        model_loaded = False
        print(f"[startup] FAILED to load model checkpoint: {exc}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_model()
    yield


app = FastAPI(title="AI Waste Sorting Classifier", version="2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Routes are mounted at both /health,/classify (direct) and /api/health,/api/classify
# (dev-proxy path: Angular's Vite dev server proxies /api/* to :8000 without a rewrite).

@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": model_loaded, "classes": class_names if model_loaded else []}


@app.post("/classify")
@app.post("/api/classify")
async def classify(file: UploadFile = File(...)) -> dict[str, Any]:
    if not model_loaded or model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not trained yet. Run ml/train_realwaste.py first.",
        )

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    tensor = _preprocess(image).unsqueeze(0)
    with torch.inference_mode():
        logits = model(tensor)[0]
    probs = torch.softmax(logits, dim=0)

    # Aggregate legacy raw-class scores (e.g. Cardboard + Paper) into the
    # six categories the app presents. New checkpoints already predict these
    # categories directly, so the same mapping also works for both formats.
    category_scores: dict[str, float] = {}
    category_raw_class: dict[str, str] = {}
    for index, probability in enumerate(probs.tolist()):
        raw_name = class_names[index]
        category_id, _ = RAW_TO_UI.get(
            raw_name,
            (raw_name, UI_CATEGORY_LABELS.get(raw_name, raw_name.title())),
        )
        category_scores[category_id] = category_scores.get(category_id, 0.0) + probability
        category_raw_class.setdefault(category_id, raw_name)

    ranked_categories = sorted(category_scores.items(), key=lambda item: item[1], reverse=True)
    top_predictions = [
        {
            "class": UI_CATEGORY_LABELS.get(category_id, category_id.title()),
            "confidence": round(score * 100.0, 1),
        }
        for category_id, score in ranked_categories[:3]
    ]
    category_id, top_score = ranked_categories[0]
    category_label = UI_CATEGORY_LABELS.get(category_id, category_id.title())
    raw_class = category_raw_class[category_id]
    confidence = round(top_score * 100.0, 1)

    if confidence < UNCERTAINTY_THRESHOLD:
        return {
            "status": "uncertain",
            "predicted_class": "Uncertain",
            "category_id": "uncertain",
            "raw_class": raw_class,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "disposal_recommendation": "Could not identify this item confidently. Try a clearer, well-lit photo.",
        }

    return {
        "status": "success",
        "predicted_class": category_label,
        "category_id": category_id,
        "raw_class": raw_class,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "disposal_recommendation": DISPOSAL_RECOMMENDATIONS.get(
            category_id, DISPOSAL_RECOMMENDATIONS["residual"]
        ),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
