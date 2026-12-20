"""Train and evaluate a three-category RealWaste classifier.

Only metal, paper and plastic are included. Every other material is excluded
from training, so the exported model can only ever return one of these three
classes.

Uses a stratified train/validation/test split. The test split is held out from
model selection and is evaluated once after early stopping.

Add optional phone photos to ml/data/category-collection/<category>/, then run:
python ml/.venv-export/Scripts/python.exe ml/train_realwaste_categories.py [--epochs 10]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "realwaste"
CATEGORY_COLLECTION_DIR = ROOT / "data" / "category-collection"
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
# The only classes the app is allowed to scan. Everything else is ignored.
CATEGORIES = ["metal", "paper", "plastic"]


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
    CATEGORY_COLLECTION_DIR.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        (CATEGORY_COLLECTION_DIR / category).mkdir(exist_ok=True)

    by_category = {name: [] for name in CATEGORIES}
    for path in sorted(DATA_DIR.glob("*.jpg")):
        raw_class = path.stem.rsplit("_", 1)[0]
        category = RAW_TO_CATEGORY.get(raw_class)
        if category:
            by_category[category].append(path)

    aliases = {"e-waste": "ewaste", "e_waste": "ewaste"}
    if CATEGORY_COLLECTION_DIR.exists():
        for folder in CATEGORY_COLLECTION_DIR.iterdir():
            if not folder.is_dir():
                continue
            category = aliases.get(folder.name.lower(), folder.name.lower())
            if category not in by_category:
                print(f"Skipping unknown collection folder: {folder.name}")
                continue
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    by_category[category].append(path)

    active_categories = [name for name in CATEGORIES if by_category[name]]
    if not active_categories:
        raise RuntimeError(f"No RealWaste JPGs found in {DATA_DIR}")
    category_to_index = {name: index for index, name in enumerate(active_categories)}
    paths, labels = [], []
    for category in active_categories:
        for path in by_category[category]:
            paths.append(path)
            labels.append(category_to_index[category])
    return paths, labels, active_categories


def accuracy(model, loader, device):
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.tolist())
    correct = sum(prediction == target for prediction, target in zip(predictions, targets))
    return correct / max(1, len(targets)), targets, predictions


def approximate_class_counts(class_counts, draws, rng):
    continuous = class_counts / class_counts.sum() * draws
    allocated = np.floor(continuous).astype(int)
    remainder = continuous - allocated
    missing = draws - allocated.sum()
    for value in np.sort(np.unique(remainder))[::-1]:
        candidates = np.flatnonzero(remainder == value)
        add_count = min(len(candidates), missing)
        if add_count:
            chosen = rng.choice(candidates, size=add_count, replace=False)
            allocated[chosen] += 1
            missing -= add_count
        if missing == 0:
            break
    return allocated


def stratified_shuffle_split(labels, test_fraction, seed=SEED):
    """Match sklearn StratifiedShuffleSplit's allocation without requiring sklearn."""
    labels = np.asarray(labels)
    classes, encoded = np.unique(labels, return_inverse=True)
    class_indices = [np.flatnonzero(encoded == index) for index in range(len(classes))]
    class_counts = np.asarray([len(indices) for indices in class_indices])
    if class_counts.min() < 2:
        raise ValueError("Each class needs at least two images for a stratified split.")

    test_count = math.ceil(len(labels) * test_fraction)
    train_count = len(labels) - test_count
    if train_count < len(classes) or test_count < len(classes):
        raise ValueError("Not enough images to represent every class in train and test splits.")

    rng = np.random.RandomState(seed)
    train_per_class = approximate_class_counts(class_counts, train_count, rng)
    test_per_class = approximate_class_counts(class_counts - train_per_class, test_count, rng)
    train_indices, test_indices = [], []
    for index, class_index in enumerate(class_indices):
        shuffled = rng.permutation(class_index)
        split_at = train_per_class[index]
        train_indices.extend(shuffled[:split_at])
        test_indices.extend(shuffled[split_at:split_at + test_per_class[index]])
    return rng.permutation(train_indices), rng.permutation(test_indices)


def stratified_split(paths, labels):
    train_val_idx, test_idx = stratified_shuffle_split(labels, 0.15)
    train_val_paths = [paths[index] for index in train_val_idx]
    train_val_labels = [labels[index] for index in train_val_idx]
    train_idx, val_idx = stratified_shuffle_split(train_val_labels, 0.1765)
    return (
        [train_val_paths[index] for index in train_idx],
        [train_val_paths[index] for index in val_idx],
        [paths[index] for index in test_idx],
        [train_val_labels[index] for index in train_idx],
        [train_val_labels[index] for index in val_idx],
        [labels[index] for index in test_idx],
    )


def classification_metrics(targets, predictions, class_names):
    class_count = len(class_names)
    matrix = [[0 for _ in range(class_count)] for _ in range(class_count)]
    for target, prediction in zip(targets, predictions):
        matrix[target][prediction] += 1

    report = {}
    for index, name in enumerate(class_names):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support,
        }
    return report, matrix


def print_report(report):
    print(f"{'category':<14} {'precision':>10} {'recall':>10} {'f1':>10} {'images':>8}")
    for name, values in report.items():
        print(f"{name:<14} {values['precision']:>10.3f} {values['recall']:>10.3f} {values['f1-score']:>10.3f} {values['support']:>8}")


def init_from_candidate(model: nn.Module, checkpoint_path: Path, class_names: list[str]) -> bool:
    """Reuse a previously trained backbone when its classes overlap.

    Rows for classes that are no longer included are dropped, and rows for the
    kept classes reuse their old weights. This avoids downloading ImageNet
    weights again and makes fine-tuning a reduced class list much faster.
    """
    if not checkpoint_path.exists():
        return False
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    old_names = [str(name) for name in checkpoint.get("class_names", [])]
    backbone_state = {key: value for key, value in state.items() if not key.startswith("classifier.1.")}
    model.load_state_dict(backbone_state, strict=False)
    if "classifier.1.weight" in state and "classifier.1.bias" in state:
        with torch.no_grad():
            for index, name in enumerate(class_names):
                if name in old_names:
                    source = old_names.index(name)
                    model.classifier[1].weight[index] = state["classifier.1.weight"][source]
                    model.classifier[1].bias[index] = state["classifier.1.bias"][source]
    print(f"Initialized from {checkpoint_path.name} (previous classes: {old_names})")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--resume-candidate", action="store_true", help="continue from the saved candidate when the category list matches")
    parser.add_argument("--fresh", action="store_true", help="ignore any existing candidate and start from ImageNet weights")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, labels, class_names = gather_dataset()
    full_counts = Counter(labels)
    too_small = {class_names[index]: full_counts[index] for index in range(len(class_names)) if full_counts[index] < 10}
    if too_small:
        raise RuntimeError(f"Need at least 10 images in each included category before training: {too_small}")
    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = stratified_split(paths, labels)
    counts = Counter(train_labels)
    print(f"Device: {device}; split: {len(train_paths)} train / {len(val_paths)} validation / {len(test_paths)} test")
    print("Train counts:", {class_names[i]: counts[i] for i in range(len(class_names))})
    print("Active classes:", class_names)

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    # Aggressive augmentation simulates the different angles, distances,
    # lighting and partial occlusions of real phone photos.
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.62, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomAffine(
            degrees=25,
            translate=(0.12, 0.12),
            scale=(0.85, 1.15),
            shear=10,
        ),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.4),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_loader = DataLoader(WasteDataset(train_paths, train_labels, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(WasteDataset(val_paths, val_labels, eval_tf), batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(WasteDataset(test_paths, test_labels, eval_tf), batch_size=32, shuffle=False, num_workers=0)

    checkpoint_path = OUTPUT_DIR / "waste_classifier_categories_candidate.pth"
    use_candidate_init = checkpoint_path.exists() and not (args.fresh or args.resume_candidate)
    # Reusing a trained backbone (or an exact resume) avoids downloading
    # ImageNet weights; only --fresh starts from scratch with those weights.
    model = models.mobilenet_v2(
        weights=None if (use_candidate_init or args.resume_candidate) else MobileNet_V2_Weights.DEFAULT
    )
    model.classifier[1] = nn.Linear(1280, len(class_names))
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.features[-3:].parameters():
        parameter.requires_grad = True
    model.to(device)

    if use_candidate_init:
        init_from_candidate(model, checkpoint_path, class_names)
    if args.resume_candidate:
        if not checkpoint_path.exists():
            raise RuntimeError(f"Candidate checkpoint not found: {checkpoint_path}")
        initial = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if initial.get("class_names") != class_names:
            raise RuntimeError("Checkpoint classes do not match the current dataset. Train without --resume-candidate.")
        model.load_state_dict(initial["model_state_dict"])

    frequencies = torch.tensor([counts[i] for i in range(len(class_names))], dtype=torch.float32)
    weights = torch.sqrt(frequencies.sum() / (len(class_names) * frequencies)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam([
        {"params": model.classifier.parameters(), "lr": 8e-5 if args.resume_candidate else 3e-4},
        {"params": model.features[-3:].parameters(), "lr": 1.5e-5 if args.resume_candidate else 2e-5},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    best_val, _, _ = accuracy(model, val_loader, device)
    best_epoch, stale, history = 0, 0, []
    torch.save({"model_state_dict": model.state_dict(), "class_names": class_names, "val_acc": best_val, "epoch": 0, "trained_on": "realwaste_plus_category_collection"}, checkpoint_path)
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
            torch.save({"model_state_dict": model.state_dict(), "class_names": class_names, "val_acc": best_val, "epoch": epoch, "trained_on": "realwaste_plus_category_collection"}, checkpoint_path)
        else:
            stale += 1
        print(f"Epoch {epoch}/{args.epochs}: train={correct / total:.3%}, val={val_acc:.3%}, best={best_val:.3%} (epoch {best_epoch}), {time.time() - start:.0f}s", flush=True)
        if stale >= args.patience:
            print("Early stopping: validation accuracy has stopped improving.")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_acc, targets, predictions = accuracy(model, test_loader, device)
    report, confusion = classification_metrics(targets, predictions, class_names)
    result = {
        "model": checkpoint_path.name,
        "categories": class_names,
        "dataset_images": len(paths),
        "split_sizes": {"train": len(train_paths), "validation": len(val_paths), "test": len(test_paths)},
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val,
        "held_out_test_accuracy": float(test_acc),
        "per_category_test": {category: {"precision": report[category]["precision"], "recall": report[category]["recall"], "f1": report[category]["f1-score"], "support": int(report[category]["support"])} for category in class_names},
        "confusion_matrix": confusion,
        "history": history,
        "note": "A category appears in the model only when its collection folder contains labeled images.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "categories_candidate_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "classes.json").write_text(json.dumps({"class_names": class_names, "val_accuracy": best_val, "test_accuracy": float(test_acc), "trained_on": "realwaste_plus_category_collection"}, indent=2), encoding="utf-8")
    print(f"Held-out test accuracy: {test_acc:.3%}")
    print_report(report)
    print(f"Candidate saved to {checkpoint_path}")
    print(f"Metrics saved to {OUTPUT_DIR / 'categories_candidate_metrics.json'}")


if __name__ == "__main__":
    main()
