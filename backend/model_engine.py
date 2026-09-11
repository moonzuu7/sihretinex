
"""
model_engine.py
-----------------
Standalone inference module for Diabetic Retinopathy (DR) severity
classification, using a CNN trained on the APTOS 2019 dataset,
with Grad-CAM heatmap explainability.

Responsibilities:
1. Load a pre-trained ResNet-50 / EfficientNet classifier (5-class DR grading).
2. Predict DR severity grade (0-4) with softmax confidence scores.
3. Generate a Grad-CAM activation heatmap over the retinal image.
4. Return grade, confidence, and a base64-encoded heatmap overlay image.

Author: Member 1 (ML Lead)
"""

import io
import base64
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget



# ----------------------------------------------------------------------
# STEP 1: Define the class labels for APTOS 2019 DR grading
# ----------------------------------------------------------------------
DR_CLASSES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

# Referable DR: the binary screening outcome the official problem
# statement targets (sensitivity >90%, specificity >85%), derived from
# the 5-class grade above rather than a separate model. Grades 0-1
# (No DR, Mild) = non-referable; Grades 2-4 = referable. Single source
# of truth -- both the live API (main.py) and batch evaluation
# (evaluate.py) import this rather than each defining their own
# threshold.
REFERABLE_DR_THRESHOLD = 2


def is_referable(grade: int) -> bool:
    return grade >= REFERABLE_DR_THRESHOLD


# Shown wherever candidate_regions (see DRModelEngine.predict) are
# displayed -- these come from thresholding the Grad-CAM heatmap with
# plain OpenCV, not a trained lesion detector, and must never be
# presented as confirmed lesion findings.
CANDIDATE_REGION_DISCLAIMER = (
    "Candidate regions are derived from where the AI model's attention "
    "(Grad-CAM) concentrates most strongly. They are NOT clinically "
    "confirmed lesions and have not been validated against expert "
    "lesion annotations -- use as a starting point for visual review, "
    "not as a diagnosis."
)


# ----------------------------------------------------------------------
# STEP 2: Image preprocessing pipeline (must match training preprocessing)
# ----------------------------------------------------------------------
IMAGE_SIZE = 224

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # ImageNet stats (standard for transfer learning)
        std=[0.229, 0.224, 0.225],
    ),
])


# ----------------------------------------------------------------------
# STEP 3: Model builder — swap between ResNet-50 and EfficientNet
# ----------------------------------------------------------------------
def build_model(architecture: str = "resnet50", num_classes: int = 5) -> nn.Module:
    """
    Builds the backbone and replaces the final layer for 5-class DR grading.
    """
    if architecture == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    return model


# ----------------------------------------------------------------------
# STEP 4: The main engine class — loads model once, reused for inference
# ----------------------------------------------------------------------
class DRModelEngine:
    def __init__(
        self,
        weights_path: str,
        architecture: str = "resnet50",
        device: str = None,
    ):
        # 4a. Pick device (GPU if available)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 4b. Load the complete pretrained model
        self.model = torch.load(
            weights_path,
            map_location=self.device,
            weights_only=False
        )
        self.model.to(self.device)
        self.model.eval()

        self.architecture = architecture

        # 4c. Identify the final convolutional layer for Grad-CAM
        self.target_layer = self._get_target_layer()

        # 4d. Set up the Grad-CAM object once
        self.cam = GradCAM(model=self.model, target_layers=[self.target_layer])

    def _get_target_layer(self):
        """
        Returns the last convolutional layer, which Grad-CAM uses to
        compute activation gradients (this is where lesion-relevant
        spatial features are strongest).
        """
        if self.architecture == "resnet50":
            return self.model.layer4[-1]          # last block of ResNet-50
        elif self.architecture == "efficientnet_b0":
            return self.model.features[-1]         # last conv block of EfficientNet
        else:
            raise ValueError("No target layer defined for this architecture")

    # --------------------------------------------------------------
    # STEP 5: Preprocess a PIL image into a model-ready tensor
    # --------------------------------------------------------------
    def _prepare_input(self, pil_image: Image.Image):
        tensor = preprocess(pil_image).unsqueeze(0)  # add batch dimension
        return tensor.to(self.device)

    # --------------------------------------------------------------
    # STEP 6: Run classification and get softmax confidence scores
    # --------------------------------------------------------------
    def _classify(self, input_tensor: torch.Tensor):
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze(0)  # shape: [5]

        predicted_grade = int(torch.argmax(probs).item())
        confidence = float(probs[predicted_grade].item()) * 100

        all_scores = {
            DR_CLASSES[i]: round(float(probs[i].item()) * 100, 2)
            for i in range(len(DR_CLASSES))
        }

        return predicted_grade, confidence, all_scores

    # --------------------------------------------------------------
    # STEP 7: Generate the Grad-CAM heatmap overlay
    def _generate_gradcam(
        self,
        input_tensor: torch.Tensor,
        pil_image: Image.Image,
        target_class: int
    ):
        grayscale_cam = self.cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(target_class)]
        )[0]

        original_img = np.array(
            pil_image.convert("RGB")
        ).astype(np.float32) / 255.0

        h, w = original_img.shape[:2]

        grayscale_cam = cv2.resize(
            grayscale_cam,
            (w, h)
        )

        overlay = show_cam_on_image(
            original_img,
            grayscale_cam,
            use_rgb=True
        )

        return overlay, grayscale_cam

    # --------------------------------------------------------------
    # STEP 7b: Candidate suspicious-region extraction from the Grad-CAM
    # heatmap, using plain OpenCV thresholding + contour detection --
    # NOT a separate lesion-detection model. This finds where the
    # classifier's attention concentrates most strongly and reports it
    # as candidate regions for a clinician to look at alongside the
    # heatmap; it does NOT identify what kind of lesion (if any) is
    # there, and must never be presented as confirmed lesion detection.
    # --------------------------------------------------------------
    @staticmethod
    def _extract_candidate_regions(
        grayscale_cam: np.ndarray,
        activation_percentile: float = 80.0,
        min_area_fraction: float = 0.0005,
        max_regions: int = 8,
    ) -> list:
        """
        Thresholds the (already-computed) Grad-CAM heatmap at its own
        activation_percentile-th percentile, finds connected components
        via cv2.findContours, and returns bounding boxes for the
        largest ones (noise-sized specks below min_area_fraction of the
        image are dropped).

        grayscale_cam is expected in [0, 1] (pytorch-grad-cam's own
        normalization), same array already used for the overlay -- no
        extra model inference, no extra Grad-CAM computation.
        """
        try:
            h, w = grayscale_cam.shape[:2]
            threshold_value = np.percentile(grayscale_cam, activation_percentile)
            mask = (grayscale_cam >= threshold_value).astype(np.uint8) * 255

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            image_area = float(h * w)
            min_area_px = min_area_fraction * image_area

            regions = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area_px:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                region_cam = grayscale_cam[y:y + bh, x:x + bw]
                regions.append({
                    "x": int(x), "y": int(y), "width": int(bw), "height": int(bh),
                    "area_pct_of_image": round(area / image_area * 100, 2),
                    "mean_activation": round(float(region_cam.mean()), 3),
                })

            regions.sort(key=lambda r: r["area_pct_of_image"], reverse=True)
            return regions[:max_regions]
        except Exception:
            # Candidate-region extraction is a best-effort add-on -- if
            # it ever fails on some edge-case heatmap, the core
            # prediction/Grad-CAM result must still be returned intact.
            return []

    # --------------------------------------------------------------
    # STEP 8: Encode the heatmap overlay as a base64 PNG string
    # --------------------------------------------------------------
    @staticmethod
    def _encode_image_base64(image_array: np.ndarray) -> str:
        pil_img = Image.fromarray(image_array)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return encoded

    # --------------------------------------------------------------
    # STEP 9: Public method — run the full pipeline on one image
    # --------------------------------------------------------------
    def predict(self, pil_image: Image.Image, skip_gradcam: bool = False) -> dict:
        """
        Full inference pipeline:
    1. Preprocess image
        2. Classify DR severity + confidence
        3. Generate Grad-CAM heatmap (unless skip_gradcam=True)
        4. Encode heatmap as base64
        5. Return a structured result dictionary

        skip_gradcam lets batch callers (e.g. evaluate.py) skip heatmap
        generation, which is unused and comparatively slow over many
        images. Default is False, so the live API path (main.py) is
        unaffected and still always returns a heatmap.
        """
        input_tensor = self._prepare_input(pil_image)

        predicted_grade, confidence, all_scores = self._classify(input_tensor)

        heatmap_base64 = None
        candidate_regions = []
        if not skip_gradcam:
            heatmap_overlay, grayscale_cam = self._generate_gradcam(input_tensor, pil_image, predicted_grade)
            heatmap_base64 = self._encode_image_base64(heatmap_overlay)
            candidate_regions = self._extract_candidate_regions(grayscale_cam)

        return {
            "grade": predicted_grade,
            "grade_label": DR_CLASSES[predicted_grade],
            "confidence": round(confidence, 2),
            "all_class_scores": all_scores,
            "heatmap_base64": heatmap_base64,
            # AI-attention candidate regions derived from the Grad-CAM
            # heatmap above (plain OpenCV thresholding/contours, no
            # separate model). These are NOT clinically confirmed
            # lesions -- see model_engine.CANDIDATE_REGION_DISCLAIMER.
            "candidate_regions": candidate_regions,
        }


# ----------------------------------------------------------------------
# STEP 10: Example usage (only runs when this file is executed directly)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DR severity classification + Grad-CAM")
    parser.add_argument("image", help="Path to a retinal fundus image")
    parser.add_argument("weights", help="Path to trained model weights (.pt/.pth)")
    parser.add_argument(
        "-a", "--architecture", default="resnet50",
        choices=["resnet50", "efficientnet_b0"],
    )
    args = parser.parse_args()

    engine = DRModelEngine(weights_path=args.weights, architecture=args.architecture)
    img = Image.open(args.image).convert("RGB")

    result = engine.predict(img)

    print(f"Predicted Grade: {result['grade']} - {result['grade_label']}")
    print(f"Confidence: {result['confidence']}%")
    print(f"All scores: {result['all_class_scores']}")
    print(f"Heatmap base64 length: {len(result['heatmap_base64'])} chars")
    