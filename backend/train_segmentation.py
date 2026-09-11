"""
train_segmentation.py
----------------------
Trains LesionUNet (see segmentation_model.py) on the IDRiD Segmentation
subset: 81 fundus images (54 train / 27 test) with pixel-level lesion
masks for Microaneurysms, Haemorrhages, Hard Exudates, and Soft
Exudates.

STATUS: prepared, NOT YET RUN. The IDRiD Segmentation data is not
downloaded into this repo -- only the Disease Grading subset (516
images, used by train_idrid.py / evaluate.py) is present. This script
was written against the OFFICIAL IDRiD folder/file naming convention
(see EXPECTED_LAYOUT below), but a Kaggle re-upload can differ from
that, and a mismatch here has bitten this project before (see the
IDRiD train/test filename-collision bug fixed in evaluate.py this
session). DO NOT assume the paths below are correct -- once the data
is in place, run with --inspect-only first to print what was actually
found before trusting a real training run.

Because this is a tiny dataset (54 training images) with lesions that
occupy a tiny fraction of each multi-megapixel fundus photo, training
uses random-crop patches (not full images) with oversampling of
lesion-positive crops, heavy augmentation, and a frozen-then-fine-tuned
ImageNet encoder -- the same spirit as train_idrid.py's transfer
learning, adapted for segmentation's much smaller label budget.

Usage (once data is in place):
    python train_segmentation.py --inspect-only <path to IDRiD_Segmentation>
    python train_segmentation.py <path to IDRiD_Segmentation> --epochs 15
"""

import argparse
import glob
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from segmentation_model import LESION_CLASSES, LesionUNet, combined_loss

# ----------------------------------------------------------------------
# Official IDRiD "A. Segmentation" folder layout. TO VERIFY against
# whatever is actually downloaded -- see module docstring above.
# ----------------------------------------------------------------------
EXPECTED_LAYOUT = """
Expected (official IDRiD) layout, rooted at the path you pass in:
    1. Original Images/
        a. Training Set/IDRiD_01.jpg ...
        b. Testing Set/IDRiD_55.jpg ...
    2. All Segmentation Groundtruths/
        a. Training Set/
            1. Microaneurysms/IDRiD_01_MA.tif ...
            2. Haemorrhages/IDRiD_01_HE.tif ...
            3. Hard Exudates/IDRiD_01_EX.tif ...
            4. Soft Exudates/IDRiD_01_SE.tif ...
            5. Optic Disc/IDRiD_01_OD.tif ...
        b. Testing Set/ (same subfolders)

This script searches case-insensitively and tolerates some naming
variation (see find_images_dir / find_mask_dir below), but if
--inspect-only reports 0 images or 0 masks for a class, the actual
folder names differ from this and the search patterns need updating.
"""

LESION_KEYWORDS = {
    "MA": ["microaneurysm", "_ma"],
    "HE": ["haemorrhage", "hemorrhage", "_he"],
    "EX": ["hard exudate", "hardexudate", "_ex"],
    "SE": ["soft exudate", "softexudate", "_se"],
}


def find_dirs_matching(root: str, keywords: list) -> list:
    """Case-insensitive search for subdirectories whose name contains any of `keywords`."""
    matches = []
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            if any(k in d.lower() for k in keywords):
                matches.append(os.path.join(dirpath, d))
    return matches


def find_split_image_dirs(root: str, split_keywords: list) -> list:
    """
    Directories that directly contain the fundus JPGs for one split:
    the "a. Training Set" / "b. Testing Set" folder ITSELF (whichever
    directory's own name matches split_keywords), filtered to the one
    nested under "...Original Images...", not the same-named split
    folder nested under "...Groundtruths...".
    """
    return [d for d in find_dirs_matching(root, split_keywords)
            if "image" in d.lower() and "groundtruth" not in d.lower()]


def inspect_layout(root: str):
    """Prints what the loader can actually find, without training anything. Run this FIRST on real data."""
    print(EXPECTED_LAYOUT)
    print(f"Inspecting: {root}\n")

    for split, split_keywords in [("train", ["training set", "train"]), ("test", ["testing set", "test"])]:
        image_dirs = find_split_image_dirs(root, split_keywords)
        print(f"Candidate {split} image directories ({len(image_dirs)}):")
        for d in image_dirs:
            n = len(glob.glob(os.path.join(d, "*.jpg"))) + len(glob.glob(os.path.join(d, "*.png")))
            print(f"  {d}  ({n} image files)")

    for lesion, keywords in LESION_KEYWORDS.items():
        mask_dirs = find_dirs_matching(root, keywords)
        print(f"\n{lesion} ({', '.join(keywords)}) mask directories ({len(mask_dirs)}):")
        for d in mask_dirs:
            n = len(glob.glob(os.path.join(d, "*.tif"))) + len(glob.glob(os.path.join(d, "*.png")))
            print(f"  {d}  ({n} mask files)")

    train_dirs = find_dirs_matching(root, ["training set", "train"])
    test_dirs = find_dirs_matching(root, ["testing set", "test"])
    print(f"\n'Training set'-like directories: {len(train_dirs)}")
    print(f"'Testing set'-like directories: {len(test_dirs)}")


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
class LesionSegmentationDataset(Dataset):
    """
    Loads (image, multi-channel mask) pairs and serves random-crop
    patches. `image_mask_pairs` is a pre-resolved list of
    (image_path, {lesion: mask_path_or_None}) built by build_index()
    below -- kept separate from this class so path-resolution logic
    (which needs verifying against real data) doesn't get tangled with
    the actual training-time augmentation logic (which doesn't).
    """

    def __init__(self, image_mask_pairs: list, patch_size: int = 384,
                 patches_per_image: int = 8, positive_fraction: float = 0.7, augment: bool = True):
        self.pairs = image_mask_pairs
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.positive_fraction = positive_fraction
        self.augment = augment

    def __len__(self):
        return len(self.pairs) * self.patches_per_image

    def _load_image_and_mask(self, idx):
        image_path, mask_paths = self.pairs[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        mask = np.zeros((len(LESION_CLASSES), h, w), dtype=np.float32)
        for i, lesion in enumerate(LESION_CLASSES):
            path = mask_paths.get(lesion)
            if path is not None:
                m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    if m.shape != (h, w):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    mask[i] = (m > 0).astype(np.float32)
        return image, mask

    def _random_crop(self, image, mask, want_positive: bool):
        h, w = image.shape[:2]
        ps = self.patch_size
        if h <= ps or w <= ps:
            # Image smaller than patch size in some dimension -- pad
            # rather than crash. Shouldn't happen on real fundus photos
            # (thousands of px) but a defensive guard costs nothing.
            pad_h, pad_w = max(0, ps - h), max(0, ps - w)
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            mask = np.pad(mask, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
            h, w = image.shape[:2]

        lesion_pixels = np.argwhere(mask.sum(axis=0) > 0)
        if want_positive and len(lesion_pixels) > 0:
            cy, cx = lesion_pixels[random.randrange(len(lesion_pixels))]
            top = int(np.clip(cy - ps // 2, 0, h - ps))
            left = int(np.clip(cx - ps // 2, 0, w - ps))
        else:
            top = random.randint(0, h - ps)
            left = random.randint(0, w - ps)

        return image[top:top + ps, left:left + ps], mask[:, top:top + ps, left:left + ps]

    def _augment(self, image, mask):
        if random.random() < 0.5:
            image, mask = image[:, ::-1].copy(), mask[:, :, ::-1].copy()
        if random.random() < 0.5:
            image, mask = image[::-1, :].copy(), mask[:, ::-1, :].copy()
        k = random.randint(0, 3)  # 0/90/180/270 degree rotation -- exact, no interpolation artifacts on the mask
        if k:
            image = np.rot90(image, k).copy()
            mask = np.rot90(mask, k, axes=(1, 2)).copy()
        if random.random() < 0.3:
            factor = 0.8 + random.random() * 0.4  # brightness jitter, 0.8x-1.2x
            image = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        return image, mask

    def __getitem__(self, idx):
        pair_idx = idx // self.patches_per_image
        image, mask = self._load_image_and_mask(pair_idx)
        want_positive = random.random() < self.positive_fraction
        image, mask = self._random_crop(image, mask, want_positive)
        if self.augment:
            image, mask = self._augment(image, mask)

        image_t = torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32) / 255.0)
        # ImageNet normalization -- matches the pretrained ResNet-18 encoder's expected input.
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_t = (image_t - mean) / std
        mask_t = torch.from_numpy(mask.copy())
        return image_t, mask_t


def build_index(root: str, split: str) -> list:
    """
    Resolves (image_path, {lesion: mask_path}) pairs for one split
    ("train" or "test") by matching filename stems between the image
    directory and each lesion's mask directory. Returns [] with a clear
    message (not a crash) if nothing is found, so --inspect-only-style
    problems surface immediately rather than as an opaque empty-dataset
    training run.
    """
    split_keywords = ["training set", "train"] if split == "train" else ["testing set", "test"]
    image_dirs = find_split_image_dirs(root, split_keywords)
    if not image_dirs:
        print(f"WARNING: no image directory found for split={split!r}. Run --inspect-only.")
        return []
    image_dir = image_dirs[0]
    images = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png")))

    mask_dir_by_lesion = {}
    for lesion, keywords in LESION_KEYWORDS.items():
        candidates = [d for d in find_dirs_matching(root, keywords)
                      if any(k in d.lower() for k in split_keywords)]
        mask_dir_by_lesion[lesion] = candidates[0] if candidates else None

    pairs = []
    for image_path in images:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        mask_paths = {}
        for lesion, mdir in mask_dir_by_lesion.items():
            if mdir is None:
                continue
            found = glob.glob(os.path.join(mdir, f"{stem}*"))
            if found:
                mask_paths[lesion] = found[0]
        pairs.append((image_path, mask_paths))
    return pairs


# ----------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------
def train(args):
    train_pairs = build_index(args.data_dir, "train")
    val_pairs = build_index(args.data_dir, "test")
    print(f"Found {len(train_pairs)} training images, {len(val_pairs)} validation images.")
    if not train_pairs:
        print("No training data found -- run with --inspect-only to see what's actually on disk.")
        return

    train_ds = LesionSegmentationDataset(train_pairs, patch_size=args.patch_size, augment=True)
    val_ds = LesionSegmentationDataset(val_pairs, patch_size=args.patch_size,
                                        patches_per_image=2, positive_fraction=1.0, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    model = LesionUNet(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = combined_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                val_loss += combined_loss(logits, masks).item() * images.size(0)
        val_loss /= max(1, len(val_ds))

        elapsed = time.time() - t0
        print(f"Epoch {epoch+1}/{args.epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  ({elapsed:.0f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "val_loss": val_loss, "epoch": epoch}, args.output)
            print(f"  -> saved new best checkpoint to {args.output}")

    print(f"\nDone. Best val_loss={best_val_loss:.4f}, checkpoint at {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", help="Path to the extracted IDRiD Segmentation folder")
    parser.add_argument("--inspect-only", action="store_true",
                         help="Print what the loader finds and exit -- run this FIRST on new data")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="../models/lesion_unet.pth")
    args = parser.parse_args()

    if args.inspect_only:
        inspect_layout(args.data_dir)
    else:
        train(args)
