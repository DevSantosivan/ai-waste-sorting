"""Reproducible accuracy report for the exported ONNX model.

The dataset is split 70/15/15 with a fixed seed. Model/calibration choices
are made on validation; the test split is only measured here.

Usage:
  ml/.venv-export/Scripts/python.exe ml/validate_model.py [path/to/model.onnx]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from train_realwaste_categories import (  # noqa: E402
    classification_metrics,
    gather_dataset,
    stratified_split,
)

DEFAULT_MODEL = ROOT / "models" / "waste-classifier-v6.onnx"


def main() -> None:
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL
    metadata_path = model_path.with_suffix(model_path.suffix + ".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    class_names = metadata.get("class_names", ["metal", "paper", "plastic"])
    threshold = float(metadata.get("uncertainty_threshold_pct", 92.0))
    min_gap = float(metadata.get("min_confidence_gap_pct", 15.0))

    paths, labels, _ = gather_dataset()
    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = stratified_split(paths, labels)
    print(
        f"Model: {model_path.name}\n"
        f"Images: {len(paths)} -> {len(train_paths)} train / "
        f"{len(val_paths)} validation / {len(test_paths)} TEST (held out)\n"
        f"Thresholds from metadata: confidence >= {threshold}%, gap >= {min_gap}%"
    )

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def predict(image_paths: list[Path]):
        probabilities = []
        for path in image_paths:
            with Image.open(path) as image:
                tensor = preprocess(image.convert("RGB")).numpy().astype("float32")
            logits = session.run(["logits"], {"input": tensor[None]})[0][0]
            exponentials = np.exp(logits - logits.max())
            probabilities.append(exponentials / exponentials.sum())
        return np.asarray(probabilities)

    def report(name: str, image_paths: list[Path], targets: list[int]) -> None:
        probabilities = predict(image_paths)
        order = probabilities.argsort(1)[:, ::-1]
        predictions = order[:, 0]
        confidence = probabilities[np.arange(len(probabilities)), predictions]
        gap = confidence - probabilities[np.arange(len(probabilities)), order[:, 1]]
        accepted = (confidence >= threshold / 100) & (gap >= min_gap / 100)
        y = np.asarray(targets)

        print(f"\n--- {name} ---")
        print(f"Raw accuracy: {(predictions == y).mean():.2%}")
        per_class, matrix = classification_metrics(y.tolist(), predictions.tolist(), class_names)
        print(f"{'class':<12}{'precision':>11}{'recall':>9}{'f1':>8}")
        for category, values in per_class.items():
            print(
                f"{category:<12}{values['precision']:>11.3f}"
                f"{values['recall']:>9.3f}{values['f1-score']:>8.3f}"
            )
        print("Confusion matrix (rows = actual, cols = predicted):")
        print("             " + "".join(f"{name[:6]:>8}" for name in class_names))
        for index, row in enumerate(matrix):
            print(f"{class_names[index]:<13}" + "".join(f"{value:>8}" for value in row))
        if accepted.any():
            accepted_accuracy = (predictions[accepted] == y[accepted]).mean()
            print(
                f"Strict labels: {accepted.mean():.1%} coverage, "
                f"{accepted_accuracy:.2%} accuracy "
                f"({int((predictions[accepted] != y[accepted]).sum())} wrong)"
            )
        else:
            print("Strict labels: none accepted")

    report("VALIDATION (used for selection)", val_paths, val_labels)
    report("TEST (untouched, final proof)", test_paths, test_labels)


if __name__ == "__main__":
    main()
