"""Export the latest category model to ONNX for in-browser inference.

The exported model is bundled with the Angular PWA and runs client-side via
onnxruntime-web, so the deployed app classifies photos fully offline.

Outputs:
  ml/models/waste-classifier-v5.onnx and Angular public/models/waste-classifier-v5.onnx

Usage:
  ml/.venv-export/Scripts/python.exe ml/export_onnx.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "models" / "waste_classifier_categories_candidate.pth"
# Versioned filename busts the CDN / service-worker cache when the model changes.
MODEL_NAME = "waste-classifier-v6.onnx"
# Chosen on the validation split only: slightly penalizes paper so ambiguous
# items are less likely to be labeled paper. Test set stays untouched.
CLASS_LOGIT_BIAS = {"paper": -0.1}
OUTPUT_PATH = ROOT / "models" / MODEL_NAME
APP_MODEL_PATH = ROOT.parent / "angular-app" / "ai-waste-sorting" / "public" / "models" / MODEL_NAME
SAMPLE_IMAGE = ROOT / "data" / "realwaste" / "Metal_15.jpg"
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(class_count: int) -> nn.Module:
    net = models.mobilenet_v2(weights=None)
    net.classifier[1] = nn.Linear(1280, class_count)
    return net


def main() -> None:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    class_names = [str(name) for name in checkpoint["class_names"]]
    print(f"Checkpoint: {CHECKPOINT_PATH.name} (val_acc={checkpoint.get('val_acc')})")
    print(f"Class order: {class_names}")

    model = build_model(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        for index, name in enumerate(class_names):
            if name in CLASS_LOGIT_BIAS:
                model.classifier[1].bias[index] += CLASS_LOGIT_BIAS[name]
    model.eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(OUTPUT_PATH),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    size_mb = OUTPUT_PATH.stat().st_size / 1_048_576
    print(f"Exported: {OUTPUT_PATH.name} ({size_mb:.1f} MB)")

    # --- Verification: ONNX logits must match PyTorch on a real image ---
    if not SAMPLE_IMAGE.exists():
        candidates = sorted(
            path for path in (ROOT / "data" / "realwaste").glob("*.jpg")
            if path.stem.rsplit("_", 1)[0] in class_names
        ) or sorted((ROOT / "data" / "realwaste").glob("*.jpg"))
        if not candidates:
            print("WARNING: no dataset image found, skipping verification")
            return
        sample_path = candidates[0]
    else:
        sample_path = SAMPLE_IMAGE

    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    with Image.open(sample_path) as image:
        tensor = eval_tf(image.convert("RGB")).unsqueeze(0)

    with torch.inference_mode():
        torch_logits = model(tensor)[0].numpy()

    session = ort.InferenceSession(str(OUTPUT_PATH), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"input": tensor.numpy()})[0][0]

    max_diff = float(np.abs(torch_logits - onnx_logits).max())
    same_argmax = int(torch_logits.argmax()) == int(onnx_logits.argmax())
    torch_probs = torch.softmax(torch.from_numpy(torch_logits), dim=0)
    print("Verification on", sample_path.name)
    print(f"  PyTorch : {dict(zip(class_names, np.round(torch_probs.numpy(), 4)))}")
    print(f"  ONNX    : argmax={class_names[int(onnx_logits.argmax())]}")
    print(f"  Max |logit diff| = {max_diff:.2e}  ({'OK' if max_diff < 1e-3 else 'TOO LARGE'})")
    print(f"  Same prediction: {same_argmax}")
    if max_diff >= 1e-3 or not same_argmax:
        raise SystemExit("ONNX export verification FAILED")

    APP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUTPUT_PATH, APP_MODEL_PATH)

    info = {
        "file": OUTPUT_PATH.name,
        "class_names": class_names,
        "input": "float32 [1,3,224,224], RGB, resized 224x224, ImageNet-normalized",
        "output": f"logits [1,{len(class_names)}] — apply softmax client-side",
        "source_checkpoint": CHECKPOINT_PATH.name,
        "val_acc": checkpoint.get("val_acc"),
        "class_logit_bias": CLASS_LOGIT_BIAS,
        "uncertainty_threshold_pct": 92.0,
        "min_confidence_gap_pct": 15.0,
    }
    metadata = json.dumps(info, indent=2)
    metadata_path = ROOT / "models" / f"{OUTPUT_PATH.name}.json"
    metadata_path.write_text(metadata, encoding="utf-8")
    (APP_MODEL_PATH.parent / f"{APP_MODEL_PATH.name}.json").write_text(metadata, encoding="utf-8")
    print(f"Model info saved: {metadata_path}")


if __name__ == "__main__":
    main()
