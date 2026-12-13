"""Train a MobileNetV2 waste classifier on the RealWaste dataset.

Dataset layout (flat): ml/data/realwaste/<ClassName>_<number>.jpg
Class label = filename with the trailing "_<number>" suffix removed.

Usage:
    python ml/train_realwaste.py                    # full training (device-dependent defaults)
    python ml/train_realwaste.py --limit 20 --epochs 1   # smoke test

Outputs (ml/models/):
    waste_classifier_best.pth  best checkpoint by val accuracy
    classes.json               class names + val accuracy metadata
    history.json               per-epoch train/val metrics
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

BASE_DIR = Path(__file__).resolve().parent  # ml/
DATA_DIR = BASE_DIR / "data" / "realwaste"
MODELS_DIR = BASE_DIR / "models"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEED = 42


# --------------------------------------------------------------------------- data


def scan_dataset(data_dir: Path, limit_per_class: int | None = None):
    """Scan a flat <Class>_<n>.jpg folder and return (paths, labels, class_names)."""
    if not data_dir.is_dir():
        sys.exit(f"ERROR: dataset folder not found: {data_dir}")

    # Top-level glob only: the .cache subfolder and non-jpg files are ignored.
    files = sorted(p for p in data_dir.glob("*.jpg") if p.is_file())

    by_class: dict[str, list[Path]] = {}
    for path in files:
        label = path.stem.rsplit("_", 1)[0]
        if label:
            by_class.setdefault(label, []).append(path)

    class_names = sorted(by_class)
    if len(class_names) < 2:
        sys.exit(f"ERROR: expected 9 RealWaste classes, found {len(class_names)}: {class_names}")

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    paths: list[Path] = []
    labels: list[int] = []
    for name in class_names:
        bucket = by_class[name]
        if limit_per_class is not None:
            bucket = bucket[:limit_per_class]
        for p in bucket:
            paths.append(p)
            labels.append(class_to_idx[name])

    counts = Counter(labels)
    print(f"Scanned {len(paths)} images across {len(class_names)} classes from {data_dir}")
    for name in class_names:
        print(f"  {name:<22} {counts[class_to_idx[name]]}")
    return paths, labels, class_names


class WasteDataset(Dataset):
    """List-based dataset for the flat RealWaste layout (ImageFolder can't be used)."""

    def __init__(self, paths: list[Path], labels: list[int], transform):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path, label = self.paths[idx], self.labels[idx]
        try:
            with Image.open(path) as img:
                return self.transform(img.convert("RGB")), label
        except Exception as exc:  # noqa: BLE001 - keep training alive on a bad file
            print(f"WARNING: skipping unreadable image {path.name}: {exc}")
            return torch.zeros(3, 224, 224), label


def build_transforms():
    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


def stratified_split(paths, labels):
    """80/20 train/val split, stratified; falls back to non-stratified for tiny sets."""
    try:
        return train_test_split(
            paths, labels, test_size=0.2, random_state=SEED, stratify=labels
        )
    except ValueError as exc:
        print(f"WARNING: stratified split failed ({exc}); using a plain random split.")
        return train_test_split(paths, labels, test_size=0.2, random_state=SEED)


# --------------------------------------------------------------------------- model


def build_model(num_classes: int, finetune_last_block: bool) -> nn.Module:
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(1280, num_classes)
    for param in model.features.parameters():
        param.requires_grad = False
    if finetune_last_block:
        for param in model.features[-1].parameters():
            param.requires_grad = True
    return model


def build_optimizer(model: nn.Module, finetune_last_block: bool):
    if finetune_last_block:
        return torch.optim.Adam(
            [
                {"params": list(model.classifier.parameters()), "lr": 3e-4},
                {"params": [p for p in model.features[-1].parameters() if p.requires_grad], "lr": 1e-4},
            ]
        )
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)


# --------------------------------------------------------------------------- train


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, targets)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == targets).sum().item()
            total += images.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def save_metadata(class_names, val_acc, history):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "classes.json").write_text(
        json.dumps(
            {"class_names": class_names, "val_accuracy": val_acc, "trained_on": "realwaste"},
            indent=2,
        ),
        encoding="utf-8",
    )
    (MODELS_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main():
    cuda = torch.cuda.is_available()
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on RealWaste")
    parser.add_argument("--epochs", type=int, default=10 if cuda else 5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="max images per class (smoke tests)")
    args = parser.parse_args()

    device = torch.device("cuda" if cuda else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if cuda else ""))
    torch.manual_seed(SEED)

    paths, labels, class_names = scan_dataset(DATA_DIR, args.limit)
    train_paths, val_paths, train_labels, val_labels = stratified_split(paths, labels)
    print(f"Split: {len(train_paths)} train / {len(val_paths)} val")

    train_tf, val_tf = build_transforms()
    train_ds = WasteDataset(train_paths, train_labels, train_tf)
    val_ds = WasteDataset(val_paths, val_labels, val_tf)

    # num_workers=0 on Windows / CPU avoids multiprocessing overhead and spawn issues.
    num_workers = 0 if (sys.platform == "win32" or not cuda) else 4
    loader_kwargs = {"num_workers": num_workers, "pin_memory": cuda}
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False,
        generator=torch.Generator().manual_seed(SEED), **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    finetune_last_block = cuda  # unfreeze features[-1] only when there is a GPU
    model = build_model(len(class_names), finetune_last_block).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: MobileNetV2 (finetune features[-1]: {finetune_last_block}), trainable params: {trainable:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, finetune_last_block)

    best_path = MODELS_DIR / "waste_classifier_best.pth"
    best_val_acc, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "val_acc": best_val_acc,
                    "epoch": epoch,
                },
                best_path,
            )
            marker = "  <- best (saved)"
        save_metadata(class_names, best_val_acc, history)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"({time.time() - t0:.1f}s) | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}{marker}",
            flush=True,
        )

    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Checkpoint: {best_path}")
    print(f"Metadata:   {MODELS_DIR / 'classes.json'}, {MODELS_DIR / 'history.json'}")


if __name__ == "__main__":
    main()
