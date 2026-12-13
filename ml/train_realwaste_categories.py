"""Train and evaluate a six-category RealWaste classifier.

Uses a stratified train/validation/test split. The test split is held out from
model selection and is evaluated once after early stopping.

Usage: python ml/train_realwaste_categories.py [--epochs 10]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "realwaste"
OUTPUT_DIR = ROOT / "models"
SEED = 42
RAW_TO_CATEGORY = {
    "Cardboard": "paper",
    "Paper": "paper",
    "Food Organics": "organic",
    "Vegetation": "organic",
    "Glass": "glass",
    "Metal": "metal",
    "Miscellaneous Trash": "residual",
    "Textile Trash": "residual",
    "Plastic": "plastic",
}
CATEGORIES = ["glass", "metal", "organic", "paper", "plastic", "residual"]


class WasteDataset(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.labels[index]


def gather_dataset():
    paths, labels = [], []
    category_to_index = {name: index for index, name in enumerate(CATEGORIES)}
    for path in sorted(DATA_DIR.glob("*.jpg")):
        raw_class = path.stem.rsplit("_", 1)[0]
        category = RAW_TO_CATEGORY.get(raw_class)
        if category is not None:
            paths.append(path)
            labels.append(category_to_index[category])
    if not paths:
        raise RuntimeError(f"No RealWaste JPGs found in {DATA_DIR}")
    return paths, labels


def accuracy(model, loader, device):
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.tolist())
    return accuracy_score(targets, predictions), targets, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--resume-candidate", action="store_true", help="continue from the previously saved six-category candidate")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, labels = gather_dataset()
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        paths, labels, test_size=0.15, random_state=SEED, stratify=labels
    )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=0.1765,
        random_state=SEED,
        stratify=train_val_labels,
    )
    counts = Counter(train_labels)
    print(f"Device: {device}; split: {len(train_paths)} train / {len(val_paths)} validation / {len(test_paths)} test")
    print("Train counts:", {CATEGORIES[i]: counts[i] for i in range(len(CATEGORIES))})

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.78, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_loader = DataLoader(WasteDataset(train_paths, train_labels, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(WasteDataset(val_paths, val_labels, eval_tf), batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(WasteDataset(test_paths, test_labels, eval_tf), batch_size=32, shuffle=False, num_workers=0)

    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(1280, len(CATEGORIES))
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.features[-3:].parameters():
        parameter.requires_grad = True
    model.to(device)

    checkpoint_path = OUTPUT_DIR / "waste_classifier_categories_candidate.pth"
    if args.resume_candidate:
        if not checkpoint_path.exists():
            raise RuntimeError(f"Candidate checkpoint not found: {checkpoint_path}")
        initial = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(initial["model_state_dict"])

    frequencies = torch.tensor([counts[i] for i in range(len(CATEGORIES))], dtype=torch.float32)
    weights = torch.sqrt(frequencies.sum() / (len(CATEGORIES) * frequencies)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam([
        {"params": model.classifier.parameters(), "lr": 8e-5 if args.resume_candidate else 3e-4},
        {"params": model.features[-3:].parameters(), "lr": 1.5e-5 if args.resume_candidate else 2e-5},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    best_val, _, _ = accuracy(model, val_loader, device)
    best_epoch, stale, history = 0, 0, []
    torch.save({"model_state_dict": model.state_dict(), "class_names": CATEGORIES, "val_acc": best_val, "epoch": 0, "trained_on": "realwaste_six_ui_categories"}, checkpoint_path)
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        loss_sum = correct = total = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(targets)
            correct += (logits.argmax(1) == targets).sum().item()
            total += len(targets)
        val_acc, _, _ = accuracy(model, val_loader, device)
        scheduler.step(val_acc)
        epoch_info = {"epoch": epoch, "train_loss": round(loss_sum / total, 4), "train_accuracy": round(correct / total, 4), "validation_accuracy": round(val_acc, 4)}
        history.append(epoch_info)
        if val_acc > best_val:
            best_val, best_epoch, stale = val_acc, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "class_names": CATEGORIES, "val_acc": best_val, "epoch": epoch, "trained_on": "realwaste_six_ui_categories"}, checkpoint_path)
        else:
            stale += 1
        print(f"Epoch {epoch}/{args.epochs}: train={correct / total:.3%}, val={val_acc:.3%}, best={best_val:.3%} (epoch {best_epoch}), {time.time() - start:.0f}s", flush=True)
        if stale >= args.patience:
            print("Early stopping: validation accuracy has stopped improving.")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_acc, targets, predictions = accuracy(model, test_loader, device)
    report = classification_report(targets, predictions, labels=list(range(len(CATEGORIES))), target_names=CATEGORIES, output_dict=True, zero_division=0)
    result = {
        "model": checkpoint_path.name,
        "categories": CATEGORIES,
        "dataset_images": len(paths),
        "split_sizes": {"train": len(train_paths), "validation": len(val_paths), "test": len(test_paths)},
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val,
        "held_out_test_accuracy": float(test_acc),
        "per_category_test": {category: {"precision": report[category]["precision"], "recall": report[category]["recall"], "f1": report[category]["f1-score"], "support": int(report[category]["support"])} for category in CATEGORIES},
        "confusion_matrix": confusion_matrix(targets, predictions, labels=list(range(len(CATEGORIES)))).tolist(),
        "history": history,
        "note": "E-waste and hazardous are absent from the RealWaste dataset and are not supported by this classifier.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "categories_candidate_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Held-out test accuracy: {test_acc:.3%}")
    print(classification_report(targets, predictions, labels=list(range(len(CATEGORIES))), target_names=CATEGORIES, zero_division=0))
    print(f"Candidate saved to {checkpoint_path}")
    print(f"Metrics saved to {OUTPUT_DIR / 'categories_candidate_metrics.json'}")


if __name__ == "__main__":
    main()
