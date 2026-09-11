"""
quality_enhancement.py
-----------------------
Standalone image preprocessing & quality-check module.

Responsibilities:
1. Detect blurry images using the Laplacian variance method.
2. Enhance image contrast using CLAHE applied to the green channel.
3. Save the original image, a pass/fail quality report, and the enhanced image.

Author: Member 2 (Image Processing Lead)
"""

import os
import cv2
import numpy as np
from dataclasses import dataclass, asdict
import json


# ----------------------------------------------------------------------
# Prototype-calibrated thresholds.
# blur_threshold was empirically set against the IDRiD fundus corpus
# (455 images): at 15.0, 87.5% (398/455) pass. The previous default of
# 100.0 rejected 100% of that corpus -- fundus photos carry far less
# high-frequency detail than natural photos, so literature-typical
# Laplacian-variance thresholds don't transfer here.
# Brightness/glare bounds are prototype heuristics (mean L-channel
# brightness, % of near-saturated pixels), not clinically validated
# exposure limits.
# ----------------------------------------------------------------------
DEFAULT_BLUR_THRESHOLD = 15.0
DEFAULT_BRIGHTNESS_LOW = 40.0
DEFAULT_BRIGHTNESS_HIGH = 220.0
DEFAULT_MAX_SATURATED_PCT = 5.0

# Field-of-view bounds are ASSUMED, NOT measured like the values above.
# The IDRiD corpus was captured with one camera under a standardized
# protocol, so its 455 images cluster tightly at 69.0-71.6% fundus
# coverage with essentially zero variation -- there is no real
# badly-framed example in this dataset to calibrate against. These
# bounds are set conservatively (well outside that observed range) so
# they cannot change the measured 87.5% first-pass rate on this
# corpus, while still catching genuinely miscentered/zoomed rural
# captures in the field. Revisit with real miscapture examples before
# treating this as calibrated.
DEFAULT_MIN_FOV_COVERAGE = 0.30
DEFAULT_MAX_FOV_COVERAGE = 0.98

# MEASURED: fraction of non-background pixels that fall in the warm
# red/orange/yellow hue band typical of fundus-camera illumination.
# Across all 455 real IDRiD images: min 0.917, p1 0.968, median 0.9999
# -- essentially every real fundus photo scores near 1.0. Set well
# below that (0.85) so this cannot reject a real capture, while still
# catching non-fundus uploads (a document, landscape, or screenshot
# scored 0.0 in ad-hoc testing). This is a colour-profile heuristic,
# NOT a trained fundus/non-fundus classifier -- it can be fooled by
# any other warm-toned subject shot against a dark background (e.g. a
# hand or face closely framed on black), which is a real, known blind
# spot, not a hidden one.
DEFAULT_MIN_FUNDUS_WARM_FRACTION = 0.85


# ----------------------------------------------------------------------
# STEP 1: Define a simple data structure to hold the result of a check
# ----------------------------------------------------------------------
@dataclass
class QualityResult:
    image_path: str
    blur_score: float
    threshold: float
    status: str          # "PASS" or "REJECTED"
    enhanced_path: str = ""
    brightness_score: float = 0.0
    saturated_pct: float = 0.0
    fov_coverage: float = 0.0
    reject_reason: str = ""


# ----------------------------------------------------------------------
# STEP 2: Blur detection using the Laplacian variance method
# ----------------------------------------------------------------------
def compute_blur_score(image: np.ndarray) -> float:
    """
    Converts the image to grayscale and computes the variance of the
    Laplacian. A LOW variance means fewer edges -> blurrier image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    return variance


def is_blurry(image: np.ndarray, threshold: float = DEFAULT_BLUR_THRESHOLD) -> bool:
    """
    Returns True if the image's blur score is below the threshold
    (i.e., the image should be rejected for being too blurry).
    """
    score = compute_blur_score(image)
    return score < threshold


# ----------------------------------------------------------------------
# STEP 2b: Illumination checks -- brightness (under/over-exposure) and
# glare (saturated highlights). Blur detection alone misses the most
# common rural fundus-capture failure mode: bad lighting.
# ----------------------------------------------------------------------
def compute_brightness_score(image: np.ndarray) -> float:
    """
    Mean of the L (lightness) channel in LAB color space, 0-255.
    LAB's L channel isolates illumination from color, so this is a
    more standard exposure measure than averaging raw grayscale.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    return float(l_channel.mean())


def compute_saturated_pct(image: np.ndarray, saturation_value: int = 250) -> float:
    """
    Percentage of near-white pixels (grayscale >= saturation_value),
    used as a simple glare/blown-highlight indicator.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturated = int(np.count_nonzero(gray >= saturation_value))
    return saturated / gray.size * 100.0


def is_poorly_illuminated(
    image: np.ndarray,
    brightness_low: float = DEFAULT_BRIGHTNESS_LOW,
    brightness_high: float = DEFAULT_BRIGHTNESS_HIGH,
    max_saturated_pct: float = DEFAULT_MAX_SATURATED_PCT,
) -> bool:
    """
    Returns True if the image is too dark, too bright, or has too much
    glare (blown-out highlights) to be reliably screened.
    """
    brightness = compute_brightness_score(image)
    saturated_pct = compute_saturated_pct(image)
    return (
        brightness < brightness_low
        or brightness > brightness_high
        or saturated_pct > max_saturated_pct
    )


# ----------------------------------------------------------------------
# STEP 2d: Field-of-view check -- the official requirement lists focus,
# illumination, AND field of view; the two checks above only covered
# the first two. A badly centered/too-far/too-close rural capture
# shows up as an abnormally small (or, less commonly, abnormally large)
# fraction of non-background "content" pixels -- a simple proxy for
# whether the fundus circle is actually framed properly.
# ----------------------------------------------------------------------
def compute_fov_coverage(image: np.ndarray, background_threshold: int = 10) -> float:
    """
    Fraction (0-1) of pixels brighter than background_threshold in
    grayscale -- i.e. not part of the black surround typical of fundus
    photos. A properly framed capture has this cluster in a fairly
    narrow, camera-specific band; a badly miscentered/zoomed capture
    deviates from it.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    content_pixels = int(np.count_nonzero(gray > background_threshold))
    return content_pixels / gray.size


def is_poor_field_of_view(
    image: np.ndarray,
    min_coverage: float = DEFAULT_MIN_FOV_COVERAGE,
    max_coverage: float = DEFAULT_MAX_FOV_COVERAGE,
) -> bool:
    """
    Returns True if the visible fundus content covers too little (camera
    too far / badly centered) or implausibly too much (near-zero black
    surround, an unusual capture) of the frame.
    """
    coverage = compute_fov_coverage(image)
    return coverage < min_coverage or coverage > max_coverage


# ----------------------------------------------------------------------
# STEP 2e: Fundus-image plausibility check -- catches uploads that
# aren't retinal photos at all (a document, a landscape, an unrelated
# photo), which none of the checks above are designed to detect: a
# perfectly sharp, well-lit, centered non-fundus image would otherwise
# sail through every existing check.
# ----------------------------------------------------------------------
def compute_fundus_warm_fraction(
    image: np.ndarray, background_threshold: int = 10, hue_high: int = 45, min_saturation: int = 40
) -> float:
    """
    Fraction (0-1) of non-background pixels whose hue falls in the warm
    red/orange/yellow band with reasonable saturation -- the color
    signature of fundus-camera illumination on retinal tissue. Reuses
    compute_fov_coverage's background_threshold convention so the two
    checks agree on what counts as "background" in the same image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    content_mask = gray > background_threshold
    content_count = int(np.count_nonzero(content_mask))
    if content_count == 0:
        return 0.0

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    # OpenCV hue is 0-179; red wraps around both ends of that range, so
    # the warm band is "near 0" OR "near 179", not a single interval.
    warm_mask = ((hue <= hue_high) | (hue >= 170)) & (saturation >= min_saturation) & content_mask
    return float(np.count_nonzero(warm_mask)) / content_count


def is_unlikely_fundus_image(
    image: np.ndarray, min_warm_fraction: float = DEFAULT_MIN_FUNDUS_WARM_FRACTION
) -> bool:
    """
    Returns True if the image's color profile doesn't look like a
    fundus photograph. A heuristic pre-filter, not a validated
    fundus/non-fundus classifier -- see the DEFAULT_MIN_FUNDUS_WARM_FRACTION
    comment for what it can and can't catch.
    """
    return compute_fundus_warm_fraction(image) < min_warm_fraction


# ----------------------------------------------------------------------
# STEP 2c: Combined quality gate -- the single source of truth for
# blur + illumination checks, used by both the CLI pipeline below and
# the FastAPI endpoint in main.py, so the two can no longer drift out
# of sync (previously main.py hardcoded its own blur threshold).
# ----------------------------------------------------------------------
def check_quality(
    image: np.ndarray,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    brightness_low: float = DEFAULT_BRIGHTNESS_LOW,
    brightness_high: float = DEFAULT_BRIGHTNESS_HIGH,
    max_saturated_pct: float = DEFAULT_MAX_SATURATED_PCT,
    min_fov_coverage: float = DEFAULT_MIN_FOV_COVERAGE,
    max_fov_coverage: float = DEFAULT_MAX_FOV_COVERAGE,
    min_fundus_warm_fraction: float = DEFAULT_MIN_FUNDUS_WARM_FRACTION,
) -> dict:
    """
    Runs the fundus-plausibility, blur, illumination, and field-of-view
    checks and returns a single PASS/REJECTED verdict with the reason
    (first failing check wins). Fundus plausibility runs first: a sharp,
    well-lit, well-framed photo of the wrong subject should be rejected
    for THAT reason, not silently pass because it happens to also be
    sharp and well-lit.
    """
    fundus_warm_fraction = compute_fundus_warm_fraction(image)
    blur_score = compute_blur_score(image)
    brightness_score = compute_brightness_score(image)
    saturated_pct = compute_saturated_pct(image)
    fov_coverage = compute_fov_coverage(image)

    if fundus_warm_fraction < min_fundus_warm_fraction:
        status, reason = "REJECTED", "Does not appear to be a fundus (retina) photograph"
    elif blur_score < blur_threshold:
        status, reason = "REJECTED", "Blur detected"
    elif brightness_score < brightness_low:
        status, reason = "REJECTED", "Image too dark"
    elif brightness_score > brightness_high:
        status, reason = "REJECTED", "Image too bright / overexposed"
    elif saturated_pct > max_saturated_pct:
        status, reason = "REJECTED", "Glare detected"
    elif fov_coverage < min_fov_coverage:
        status, reason = "REJECTED", "Poor field of view -- retina not centered/too far from camera"
    elif fov_coverage > max_fov_coverage:
        status, reason = "REJECTED", "Poor field of view -- unusual capture"
    else:
        status, reason = "PASS", ""

    return {
        "fundus_warm_fraction": round(fundus_warm_fraction, 4),
        "blur_score": round(float(blur_score), 2),
        "brightness_score": round(brightness_score, 2),
        "saturated_pct": round(saturated_pct, 2),
        "fov_coverage": round(fov_coverage, 4),
        "status": status,
        "reason": reason,
    }


# ----------------------------------------------------------------------
# STEP 3: Image enhancement using CLAHE on the green channel
# ----------------------------------------------------------------------
def enhance_image_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple = (8, 8),
) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to the GREEN channel of a BGR image, then merges the channels
    back together.

    Why the green channel? In many biological / plant / retinal images,
    the green channel carries the most contrast-relevant detail.
    """
    # 3a. Split the image into Blue, Green, Red channels
    b_channel, g_channel, r_channel = cv2.split(image)

    # 3b. Create the CLAHE object with the given parameters
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    # 3c. Apply CLAHE only to the green channel
    g_enhanced = clahe.apply(g_channel)

    # 3d. Merge the channels back into a single BGR image
    enhanced_image = cv2.merge((b_channel, g_enhanced, r_channel))

    return enhanced_image


# ----------------------------------------------------------------------
# STEP 4: Full pipeline — check quality, enhance, and save everything
# ----------------------------------------------------------------------
def process_image(
    image_path: str,
    output_dir: str,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    clip_limit: float = 2.0,
    tile_grid_size: tuple = (8, 8),
    brightness_low: float = DEFAULT_BRIGHTNESS_LOW,
    brightness_high: float = DEFAULT_BRIGHTNESS_HIGH,
    max_saturated_pct: float = DEFAULT_MAX_SATURATED_PCT,
) -> QualityResult:
    """
    Runs the full pipeline on a single image:
    1. Load the image
2. Compute blur + illumination checks & pass/fail status
3. Enhance the image using CLAHE
    4. Save the original (copy), enhanced image, and a JSON report
    """
    # 4a. Make sure the output folder exists
    os.makedirs(output_dir, exist_ok=True)

    # 4b. Load the original image from disk
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    filename = os.path.splitext(os.path.basename(image_path))[0]

    # 4c. Blur + illumination checks (shared with the FastAPI endpoint)
    quality = check_quality(
        image,
        blur_threshold=blur_threshold,
        brightness_low=brightness_low,
        brightness_high=brightness_high,
        max_saturated_pct=max_saturated_pct,
    )

    # 4d. Enhance the image (still done even if rejected, so you can inspect it)
    enhanced_image = enhance_image_clahe(
        image, clip_limit=clip_limit, tile_grid_size=tile_grid_size
    )

    # 4e. Save the original image copy
    original_out_path = os.path.join(output_dir, f"{filename}_original.png")
    cv2.imwrite(original_out_path, image)

    # 4f. Save the enhanced image
    enhanced_out_path = os.path.join(output_dir, f"{filename}_enhanced.png")
    cv2.imwrite(enhanced_out_path, enhanced_image)

    # 4g. Build the result object
    result = QualityResult(
        image_path=original_out_path,
        blur_score=quality["blur_score"],
        threshold=blur_threshold,
        status=quality["status"],
        enhanced_path=enhanced_out_path,
        brightness_score=quality["brightness_score"],
        saturated_pct=quality["saturated_pct"],
        fov_coverage=quality["fov_coverage"],
        reject_reason=quality["reason"],
    )

    # 4h. Save the pass/fail report as JSON next to the images
    report_path = os.path.join(output_dir, f"{filename}_report.json")
    with open(report_path, "w") as f:
        json.dump(asdict(result), f, indent=4)

    return result


# ----------------------------------------------------------------------
# STEP 5: Batch helper — run the pipeline on a whole folder of images
# ----------------------------------------------------------------------
def process_folder(
    input_dir: str,
    output_dir: str,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
) -> list:
    """
    Runs process_image() on every image file inside input_dir.
    Returns a list of QualityResult objects.
    """
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    results = []

    for fname in os.listdir(input_dir):
        if fname.lower().endswith(valid_ext):
            full_path = os.path.join(input_dir, fname)
            result = process_image(full_path, output_dir, blur_threshold)
            results.append(result)

    return results


# ----------------------------------------------------------------------
# STEP 6: Example usage (only runs when this file is executed directly)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Blur detection + CLAHE enhancement pipeline"
    )
    parser.add_argument("input", help="Path to a single image OR a folder of images")
    parser.add_argument(
        "-o", "--output", default="output", help="Folder to save results into"
    )
    parser.add_argument(
        "-t", "--threshold", type=float, default=DEFAULT_BLUR_THRESHOLD,
        help="Blur variance threshold (below this = rejected)"
    )
    args = parser.parse_args()

    if os.path.isdir(args.input):
        all_results = process_folder(args.input, args.output, args.threshold)
        for r in all_results:
            print(f"{r.image_path} -> {r.status} (score={r.blur_score})")
    else:
        r = process_image(args.input, args.output, args.threshold)
        print(f"{r.image_path} -> {r.status} (score={r.blur_score})")
        