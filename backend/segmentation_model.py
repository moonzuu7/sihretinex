"""
segmentation_model.py
----------------------
A small U-Net for per-lesion diabetic retinopathy segmentation
(Microaneurysms, Haemorrhages, Hard Exudates, Soft Exudates).

Deliberately hand-rolled with only torch + torchvision (both already
project dependencies) instead of adding segmentation-models-pytorch --
neither it nor albumentations is installed, and the "no unnecessary
dependencies" rule applies here same as everywhere else in this repo.

Encoder: torchvision's ResNet-18, ImageNet-pretrained. With only ~54
training images (see train_segmentation.py), a from-scratch encoder
would have far too little data to learn useful low-level features --
transfer learning matters much more here than for the 5-class grading
model, which had 516+ images to fine-tune on.

Output: 4 independent sigmoid channels (MA, HE, EX, SE), not a softmax
over 5 classes -- lesion types are not mutually exclusive at the pixel
level (a hard exudate can sit adjacent to or over a haemorrhage), so
this is a multi-label segmentation problem, standard for IDRiD-style
lesion segmentation.
"""

import torch
import torch.nn as nn
import torchvision


LESION_CLASSES = ["MA", "HE", "EX", "SE"]
LESION_NAMES = {
    "MA": "Microaneurysms",
    "HE": "Haemorrhages",
    "EX": "Hard Exudates",
    "SE": "Soft Exudates (Cotton Wool Spots)",
}


class DecoderBlock(nn.Module):
    """Upsample + concatenate skip connection + two conv layers."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        # Skip connections from a ResNet encoder can be a pixel or two
        # off in spatial size from the upsampled tensor depending on
        # input resolution -- crop/pad defensively rather than assume
        # exact alignment (a real failure mode with odd input sizes).
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class LesionUNet(nn.Module):
    """
    ResNet-18 encoder (ImageNet-pretrained) + U-Net decoder with skip
    connections, producing one sigmoid probability map per lesion class.
    """

    def __init__(self, num_classes: int = len(LESION_CLASSES), pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)

        # Encoder stages, matching resnet18's own downsampling schedule
        # (stride 2 four times -> 1/32 resolution at the bottleneck).
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)   # 1/2,  64ch
        self.pool = resnet.maxpool                                          # 1/4
        self.layer1 = resnet.layer1                                         # 1/4,  64ch
        self.layer2 = resnet.layer2                                         # 1/8,  128ch
        self.layer3 = resnet.layer3                                         # 1/16, 256ch
        self.layer4 = resnet.layer4                                         # 1/32, 512ch

        self.decoder4 = DecoderBlock(512, 256, 256)   # -> 1/16
        self.decoder3 = DecoderBlock(256, 128, 128)   # -> 1/8
        self.decoder2 = DecoderBlock(128, 64, 64)     # -> 1/4
        self.decoder1 = DecoderBlock(64, 64, 32)      # -> 1/2 (skip = stem output)
        self.final_upsample = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)  # -> 1/1
        self.head = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)          # 1/2
        p0 = self.pool(s0)         # 1/4
        s1 = self.layer1(p0)       # 1/4
        s2 = self.layer2(s1)       # 1/8
        s3 = self.layer3(s2)       # 1/16
        s4 = self.layer4(s3)       # 1/32

        d4 = self.decoder4(s4, s3)
        d3 = self.decoder3(d4, s2)
        d2 = self.decoder2(d3, s1)
        d1 = self.decoder1(d2, s0)
        out = self.final_upsample(d1)
        logits = self.head(out)
        return logits   # raw logits; apply sigmoid at inference/loss time


def dice_loss(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Soft Dice loss, averaged over classes and batch. Standard choice for
    segmentation with severe foreground/background imbalance (a lesion
    can be a few dozen pixels in a multi-megapixel image) -- plain BCE
    alone is dominated by the background class at this imbalance.
    """
    probs = probs.flatten(2)
    targets = targets.flatten(2)
    intersection = (probs * targets).sum(-1)
    union = probs.sum(-1) + targets.sum(-1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def combined_loss(logits: torch.Tensor, targets: torch.Tensor, bce_weight: float = 0.5) -> torch.Tensor:
    """BCE-with-logits (pixel-level) + soft Dice (region-level), a standard, well-tested combination for this problem."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    dice = dice_loss(torch.sigmoid(logits), targets)
    return bce_weight * bce + (1 - bce_weight) * dice
