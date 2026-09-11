"""
train_idrid.py
----------------
Conservative fine-tuning of the existing APTOS-trained ResNet50 DR
checkpoint on the IDRiD training set, for later evaluation ONLY on the
separate IDRiD testing set.

PROTOTYPE / METHODOLOGY NOTES -- read before trusting any number this
script prints:

1. This is NOT a clinically validated training pipeline. It exists to
produce a candidate checkpoint for comparison against the existing
APTOS-only baseline on IDRiD, nothing more.

2. datasets/IDRiD/Original images/ contains BOTH the official IDRiD
training-split and testing-split images merged into one folder.
Filenames collide in the 001-103 range (each split is independently
numbered), and the testing-split copies were disambiguated with a
"test" suffix (e.g. IDRiD_030.jpg vs IDRiD_030test.jpg -- verified
by hash/visual inspection to be different photographs). This script
loads training images by matching the training CSV's names against
PLAIN filenames only (name + extension, never "<name>test.<ext>"),
which is safe against that collision -- a plain-filename stem can
never equal a "...test" filename's stem. It never reads the testing
CSV or any "...test.*" file.

3. Not every image listed in the training CSV is present on disk in
this repo checkout. Missing entries are skipped with a warning, and
the actually-usable image count is what gets printed and trained on
-- not the nominal CSV row count.

4. No accuracy or improvement is promised or implied anywhere in this
script's output. Only measured epoch-by-epoch numbers are printed.
"""

import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

from model_engine import DR_CLASSES, preprocess as INFERENCE_PREPROCESS

NUM_CLASSES = len(DR_CLASSES)


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# Label loading -- same CSV-column-resolution logic as evaluate.py's
# load_labels(), duplicated (not imported) because this script only
# ever loads the TRAINING csv and constructs plain-filename paths
# directly, rather than evaluate.py's "scan the whole shared folder
# and match by stem" approach, to make the training-vs-testing
# filename collision described above structurally impossible to hit
# by construction rather than relying on it merely not occurring.
# ----------------------------------------------------------------------
def load_training_labels(labels_csv: str) -> dict:
    """Returns {image_name_without_extension: grade:int}."""
    labels = {}
    with open(labels_csv, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        cols = {c.strip().lower(): c for c in fieldnames}
        name_col = cols.get("image_name") or cols.get("image") or fieldnames[0]
        grade_col = (
            cols.get("grade")
            or cols.get("retinopathy grade")
            or cols.get("label")
            or fieldnames[1]
        )
        for row in reader:
            name = row[name_col].strip()
            if not name:
                continue
            labels[name] = int(row[grade_col])
    return labels


def resolve_image_path(images_dir: str, name: str) -> str:
    """
    Plain-filename-only lookup: tries name + each common extension.
    Deliberately does NOT scan the directory or accept a "<name>test.*"
    match -- see the module docstring for why.
    """
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        candidate = os.path.join(images_dir, name + ext)
        if os.path.exists(candidate):
            return candidate
    return None


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
class IDRiDTrainDataset(Dataset):
    def __init__(self, samples, transform):
        """samples: list of (image_path, grade) tuples."""
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, grade = self.samples[idx]
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img)
        return tensor, grade


def build_transforms(image_size: int):
    """
    Training transform: mild augmentation (flip, small rotation, light
    color jitter -- nothing aggressive enough to crop out or wash out
    microaneurysm/exudate-scale lesions) FOLLOWED BY the exact same
    deterministic resize+normalize used at real inference time.

    Validation transform: reuses model_engine.py's `preprocess` object
    directly, unmodified -- so validation numbers during training are
    a faithful proxy for how evaluate.py will score the saved
    checkpoint afterward.
    """
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = INFERENCE_PREPROCESS
    return train_transform, val_transform


# ----------------------------------------------------------------------
# Data loading + stratified train/val split (within training data only)
# ----------------------------------------------------------------------
def load_dataset(images_dir: str, labels_csv: str, val_fraction: float, seed: int):
    labels = load_training_labels(labels_csv)
    print(f"Training CSV: {len(labels)} labeled entries")

    samples = []
    missing = []
    for name, grade in labels.items():
        path = resolve_image_path(images_dir, name)
        if path is None:
            missing.append(name)
        else:
            samples.append((path, grade))

    print(f"Usable training images found on disk: {len(samples)} "
        f"({len(missing)} CSV entries have no matching file and were skipped)")
    if missing:
        preview = ", ".join(missing[:10])
        more = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        print(f"  Missing: {preview}{more}")

    if not samples:
        print("No usable training images found. Aborting.")
        sys.exit(1)

    class_counts = {c: 0 for c in range(NUM_CLASSES)}
    for _, grade in samples:
        class_counts[grade] += 1
    print("Class distribution (usable images):")
    for c in range(NUM_CLASSES):
        print(f"  {c} ({DR_CLASSES[c]}): {class_counts[c]}")

    # Stratified split: shuffle within each class, then carve off val_fraction
    # from each class separately so the split is class-balanced.
    rng = random.Random(seed)
    by_class = {c: [] for c in range(NUM_CLASSES)}
    for sample in samples:
        by_class[sample[1]].append(sample)

    train_samples, val_samples = [], []
    for c, items in by_class.items():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_fraction)) if items else 0
        val_samples.extend(items[:n_val])
        train_samples.extend(items[n_val:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    print(f"Train/validation split: {len(train_samples)} train / {len(val_samples)} val "
        f"(stratified, seed={seed})")

    return train_samples, val_samples, class_counts


# ----------------------------------------------------------------------
# Model setup: load the existing checkpoint, freeze early layers
# ----------------------------------------------------------------------
def load_and_prepare_model(weights_path: str, freeze_until: str, device: str):
    print(f"Loading existing checkpoint: {weights_path}")
    model = torch.load(weights_path, map_location=device, weights_only=False)
    model.to(device)

    freeze_order = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]
    if freeze_until not in freeze_order:
        raise ValueError(f"freeze_until must be one of {freeze_order}")
    freeze_set = set(freeze_order[: freeze_order.index(freeze_until) + 1])

    frozen, trainable = [], []
    for name, module in model.named_children():
        if name in freeze_set:
            for p in module.parameters():
                p.requires_grad = False
            frozen.append(name)
        elif name == "fc":
            trainable.append(name)  # always trainable, handled separately below
        else:
            for p in module.parameters():
                p.requires_grad = True
            trainable.append(name)

    print(f"Frozen layers: {frozen}")
    print(f"Trainable layers: {trainable}")
    return model


def compute_class_weights(class_counts: dict, device: str) -> torch.Tensor:
    total = sum(class_counts.values())
    weights = [
        total / (NUM_CLASSES * max(1, class_counts[c])) for c in range(NUM_CLASSES)
    ]
    print(f"Class weights (inverse-frequency, from actual training distribution): "
        f"{[round(w, 3) for w in weights]}")
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ----------------------------------------------------------------------
# Train / validate for one epoch
# ----------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, grades in loader:
            images = images.to(device)
            grades = grades.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, grades)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == grades).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Conservative fine-tuning of the APTOS ResNet50 checkpoint on IDRiD training data."
    )
    parser.add_argument(
        "--images-dir",
        default=os.path.join("..", "datasets", "IDRiD", "Original images"),
    )
    parser.add_argument(
        "--labels-csv",
        default=os.path.join(
            "..", "datasets", "IDRiD", "labels", "a. IDRiD_Disease Grading_Training Labels.csv"
        ),
    )
    parser.add_argument(
        "--source-weights",
        default=os.path.join("..", "models", "diabetic_retinopathy_full_model.pth"),
        help="Existing APTOS-trained checkpoint to fine-tune from.",
    )
    parser.add_argument(
        "--output-weights",
        default=os.path.join("..", "models", "idrid_finetuned_resnet50.pth"),
        help="Where to save the best fine-tuned checkpoint. Never the source checkpoint.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30, help="Upper bound; early stopping will likely stop sooner.")
    parser.add_argument("--patience", type=int, default=6, help="Early-stopping patience, in epochs of no val-loss improvement.")
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--lr-fc", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--freeze-until", default="layer2",
        choices=["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
        help="Freeze all layers up to and including this one; fine-tune the rest.",
    )
    parser.add_argument("--no-class-weights", action="store_true", help="Disable inverse-frequency class weighting.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if os.path.abspath(args.output_weights) == os.path.abspath(args.source_weights):
        print("ERROR: --output-weights must not equal --source-weights (refusing to overwrite the original checkpoint).")
        sys.exit(1)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_samples, val_samples, class_counts = load_dataset(
        args.images_dir, args.labels_csv, args.val_fraction, args.seed
    )

    train_transform, val_transform = build_transforms(args.image_size)
    print(f"Train transform: RandomHorizontalFlip, RandomRotation(15), "
        f"ColorJitter(brightness=0.1, contrast=0.1), Resize({args.image_size}), "
        f"ToTensor, Normalize(ImageNet)")
    print(f"Validation transform: model_engine.preprocess "
        f"(Resize({args.image_size}), ToTensor, Normalize(ImageNet)) -- "
        f"identical to real inference, not reimplemented")

    train_ds = IDRiDTrainDataset(train_samples, train_transform)
    val_ds = IDRiDTrainDataset(val_samples, val_transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = load_and_prepare_model(args.source_weights, args.freeze_until, device)

    if args.no_class_weights:
        class_weights = None
        print("Class weighting: disabled (--no-class-weights)")
    else:
        class_weights = compute_class_weights(class_counts, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    backbone_params, fc_params = [], []
    for name, module in model.named_children():
        params = [p for p in module.parameters() if p.requires_grad]
        if not params:
            continue
        if name == "fc":
            fc_params.extend(params)
        else:
            backbone_params.extend(params)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr_backbone})
    if fc_params:
        param_groups.append({"params": fc_params, "lr": args.lr_fc})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    print("\nTraining configuration:")
    print(f"  epochs (max):       {args.epochs}")
    print(f"  early-stop patience: {args.patience} epochs")
    print(f"  batch size:         {args.batch_size}")
    print(f"  freeze up to:       {args.freeze_until}")
    print(f"  lr (backbone):      {args.lr_backbone}")
    print(f"  lr (fc):            {args.lr_fc}")
    print(f"  weight decay:       {args.weight_decay}")
    print(f"  seed:               {args.seed}")
    print(f"  source checkpoint:  {args.source_weights}")
    print(f"  output checkpoint:  {args.output_weights}\n")

    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    os.makedirs(os.path.dirname(args.output_weights) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        elapsed = time.time() - t0

        print(f"Epoch {epoch:3d}/{args.epochs}  "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2%}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2%}  "
            f"({elapsed:.1f}s)")

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model, args.output_weights)
            print(f"  -> new best (val_loss={val_loss:.4f}), saved to {args.output_weights}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"\nEarly stopping: no val_loss improvement for {args.patience} epochs.")
                break

    print(f"\nBest epoch: {best_epoch} (val_loss={best_val_loss:.4f})")
    print(f"Best checkpoint saved to: {args.output_weights}")
    print("This checkpoint has NOT been evaluated on the held-out IDRiD testing set. "
        "Run evaluate.py against it separately before drawing any conclusions.")

    history_path = os.path.join(os.path.dirname(args.output_weights) or ".", "idrid_finetune_history.json")
    with open(history_path, "w") as f:
        json.dump({
            "args": vars(args),
            "class_distribution": class_counts,
            "history": history,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        }, f, indent=2)
    print(f"Training history written to: {history_path}")


if __name__ == "__main__":
    main()
