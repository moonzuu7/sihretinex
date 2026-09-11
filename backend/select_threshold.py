"""
select_threshold.py
--------------------
Fixes the in-sample bias flagged in output/eval_ablation/ABLATION.md:
the 0.35-threshold result (sensitivity 91.7%, specificity 85.7%) was
selected AND evaluated on the same 80 test images, which is
optimistically biased and not a valid claim on its own.

This selects the referable-DR decision threshold on a genuinely
held-out VALIDATION split instead, then reports the final
sensitivity/specificity on the untouched TEST split using that fixed
threshold -- the honest version of the same question.

The validation split is not new data and not a new split invented for
this script: it is the EXACT stratified 15%-of-training split that
train_idrid.py carved out (seed=42, val_fraction=0.15 -- read from
models/idrid_finetune_history.json's recorded args, not re-typed here)
and used ONLY for early-stopping/val-loss monitoring during fine-tuning.
The model's weights were never updated on these images, so scoring them
now is a legitimate holdout, unlike reusing the training images the
model actually learned from.

Reuses evaluate.py's referable_threshold_sweep(), wilson_ci(),
resolve_idrid_test_image(), load_labels() and model_engine.py's
DRModelEngine directly -- no metric is reimplemented here.

Usage:
    python select_threshold.py
"""

import json
import os
import sys

import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_idrid import load_dataset
from model_engine import DRModelEngine, DR_CLASSES, is_referable
from quality_enhancement import check_quality
from evaluate import (
    load_labels, resolve_idrid_test_image, referable_threshold_sweep,
    referable_metrics, wilson_ci, build_confusion_matrix, quadratic_weighted_kappa,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_PATH = os.path.join(BASE_DIR, "..", "models", "idrid_finetune_history.json")
TEST_IMAGES_DIR = os.path.join(BASE_DIR, "..", "datasets", "IDRiD", "Original images")
TEST_LABELS_CSV = os.path.join(BASE_DIR, "..", "datasets", "IDRiD", "labels",
                                "b. IDRiD_Disease Grading_Testing Labels.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output", "eval_val_threshold")


def score_images(engine, image_label_pairs, apply_quality_gate=True):
    """
    Runs the live classifier path (raw images, no CLAHE, skip_gradcam
    for speed -- same configuration main.py actually serves) over a
    list of (path, grade) pairs. Returns y_true, prob_rows, gated_out,
    identical in shape to what evaluate.py's main() produces, so
    referable_threshold_sweep()/referable_metrics() work unmodified.
    """
    y_true, y_pred, prob_rows = [], [], []
    gated_out = []
    for path, true_grade in image_label_pairs:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"  WARNING: could not read {path}, skipping")
            continue
        if apply_quality_gate:
            gate = check_quality(bgr)
            if gate["status"] == "REJECTED":
                gated_out.append({"image": os.path.basename(path), "reason": gate["reason"]})
                continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = engine.predict(Image.fromarray(rgb), skip_gradcam=True)
        y_true.append(true_grade)
        y_pred.append(result["grade"])
        prob_rows.append(result["all_class_scores"])
    return y_true, y_pred, prob_rows, gated_out


def pick_threshold(sweep):
    """
    Same selection rule evaluate.py's own console summary already uses:
    among thresholds meeting BOTH targets, take the one with the best
    sensitivity. If none meet both, fall back to maximizing Youden's J
    (sensitivity + specificity - 1) as the best available compromise,
    and say so plainly rather than silently picking argmax (0.50).
    """
    meeting = [r for r in sweep if r["meets_target"]]
    if meeting:
        best = max(meeting, key=lambda r: r["sensitivity"])
        return best, True
    best = max(sweep, key=lambda r: r["sensitivity"] + r["specificity"])
    return best, False


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(HISTORY_PATH) as f:
        train_args = json.load(f)["args"]
    print(f"Reconstructing the exact validation split train_idrid.py used: "
          f"val_fraction={train_args['val_fraction']}, seed={train_args['seed']}\n")

    images_dir = os.path.normpath(os.path.join(BASE_DIR, train_args["images_dir"]))
    labels_csv = os.path.normpath(os.path.join(BASE_DIR, train_args["labels_csv"]))
    _, val_samples, _ = load_dataset(
        images_dir, labels_csv, train_args["val_fraction"], train_args["seed"]
    )
    print(f"\n{len(val_samples)} validation images reconstructed "
          f"(never used for a gradient update on this checkpoint).\n")

    weights_path = os.path.join(BASE_DIR, "..", "models", "idrid_finetuned_resnet50.pth")
    engine = DRModelEngine(weights_path=weights_path)

    # --- Step 1: score the validation split, sweep, pick a threshold ---
    print("Scoring validation split (quality-gated, matching the live pipeline)...")
    val_y_true, val_y_pred, val_prob_rows, val_gated = score_images(engine, val_samples)
    print(f"  {len(val_y_true)} scored, {len(val_gated)} gated out by the quality check\n")

    val_sweep = referable_threshold_sweep(val_y_true, val_prob_rows)
    chosen, met_target_on_val = pick_threshold(val_sweep)
    print(f"Threshold selected on VALIDATION: {chosen['threshold']:.2f} "
          f"-> sens {chosen['sensitivity']:.2%}, spec {chosen['specificity']:.2%} "
          f"({'meets' if met_target_on_val else 'does NOT meet'} both targets on validation)\n")

    # --- Step 2: score the untouched TEST split with that FIXED threshold ---
    test_labels = load_labels(TEST_LABELS_CSV)
    test_samples = []
    missing = []
    for name, grade in test_labels.items():
        resolved = resolve_idrid_test_image(TEST_IMAGES_DIR, name)
        if resolved:
            test_samples.append((os.path.join(TEST_IMAGES_DIR, resolved), grade))
        else:
            missing.append(name)
    print(f"Test split: {len(test_labels)} CSV entries, {len(test_samples)} images available locally "
          f"({len(missing)} missing)\n")

    print("Scoring test split (quality-gated) with the validation-selected threshold...")
    test_y_true, test_y_pred, test_prob_rows, test_gated = score_images(engine, test_samples)
    print(f"  {len(test_y_true)} scored, {len(test_gated)} gated out\n")

    test_sweep = referable_threshold_sweep(test_y_true, test_prob_rows, thresholds=[chosen["threshold"]])
    final = test_sweep[0]
    argmax_referable = referable_metrics(test_y_true, test_y_pred)
    matrix = build_confusion_matrix(test_y_true, test_y_pred)
    kappa = quadratic_weighted_kappa(test_y_true, test_y_pred)
    accuracy = sum(1 for t, p in zip(test_y_true, test_y_pred) if t == p) / len(test_y_true)

    result = {
        "methodology": (
            "Threshold selected on a held-out validation split (never used for a "
            "gradient update on this checkpoint), then applied UNCHANGED to the "
            "untouched test split. This is the honest version of the in-sample "
            "0.35 threshold result in output/eval_ablation/ABLATION.md."
        ),
        "validation": {
            "n_images": len(val_y_true), "n_gated_out": len(val_gated),
            "threshold_selected": chosen["threshold"],
            "meets_target_on_validation": met_target_on_val,
            "sensitivity": chosen["sensitivity"], "specificity": chosen["specificity"],
            "full_sweep": val_sweep,
        },
        "test_at_selected_threshold": {
            "n_images": len(test_y_true), "n_gated_out": len(test_gated),
            "threshold": chosen["threshold"],
            "sensitivity": final["sensitivity"], "sensitivity_ci95": final["sensitivity_ci95"],
            "specificity": final["specificity"], "specificity_ci95": final["specificity_ci95"],
            "true_positive": final["true_positive"], "false_negative": final["false_negative"],
            "false_positive": final["false_positive"], "true_negative": final["true_negative"],
            "meets_target": final["meets_target"],
        },
        "test_at_argmax_for_comparison": argmax_referable,
        "test_accuracy_argmax": round(accuracy, 4),
        "test_quadratic_weighted_kappa_argmax": round(kappa, 4),
    }

    out_path = os.path.join(OUTPUT_DIR, "threshold_selection_result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print("=" * 70)
    print(f"HONEST RESULT (threshold {chosen['threshold']:.2f} chosen on validation, "
          f"scored on untouched test):")
    s, p = final["sensitivity_ci95"], final["specificity_ci95"]
    print(f"  Sensitivity: {final['sensitivity']:.2%} (95% CI {s[0]:.1%}-{s[1]:.1%})")
    print(f"  Specificity: {final['specificity']:.2%} (95% CI {p[0]:.1%}-{p[1]:.1%})")
    print(f"  Meets >90%/>85% target: {'YES' if final['meets_target'] else 'NO'}")
    print(f"  (for comparison, argmax on the same test images: "
          f"sens {argmax_referable['sensitivity']:.2%}, spec {argmax_referable['specificity']:.2%})")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
