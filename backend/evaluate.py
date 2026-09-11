"""
evaluate.py
------------
Batch evaluation of DRModelEngine against labeled ground-truth data.

Computes accuracy, per-class precision/recall/F1, a confusion matrix,
and quadratic-weighted kappa (the standard metric for ordinal 5-class
DR grading -- it penalizes a Grade-0-predicted-as-Grade-4 error more
than a Grade-3-predicted-as-Grade-4 error, unlike plain accuracy).

PROTOTYPE NOTE: This repository does not ship ground-truth DR grade
labels -- datasets/IDRiD/Original images/ contains only raw images.
Point --labels_csv at a CSV of `image_name,grade` rows, e.g. the
official IDRiD "B. Disease Grading" release (a separate download from
the image set already in this repo; filenames use the same IDRiD_XXX
convention). Metrics produced here are only as trustworthy as the
labels supplied -- this is NOT a clinically validated benchmark until
run against a real, audited ground-truth set.
"""

import argparse
import csv
import json
import math
import os
import sys

import cv2
from PIL import Image, ImageDraw

from model_engine import DRModelEngine, DR_CLASSES, is_referable, REFERABLE_DR_THRESHOLD
from quality_enhancement import enhance_image_clahe, check_quality

NUM_CLASSES = len(DR_CLASSES)


def load_labels(labels_csv: str) -> dict:
    """
    Reads a CSV with an image-name column and a grade column (a few
    common header spellings are accepted). Returns {filename_stem: grade}.
    """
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
            stem = os.path.splitext(row[name_col].strip())[0]
            labels[stem] = int(row[grade_col])
    return labels


def resolve_idrid_test_image(images_dir: str, name: str) -> str:
    """
    IDRiD test-split layout only: datasets/IDRiD/Original images/ holds
    BOTH the official training-split (plain filenames, e.g. IDRiD_030.jpg)
    and testing-split ('<name>test.<ext>', e.g. IDRiD_030test.jpg)
    photographs, which collide on the same base name because each split
    is independently numbered from 1 -- they are different photographs
    (confirmed by hash and visual inspection). This resolves ONLY the
    "<name>test.<ext>" file for a given testing-CSV name and NEVER falls
    back to the plain "<name>.<ext>" file. Unlike the default file-
    matching loop in main() (which scans the directory and matches by
    bare stem), this never even looks at plain filenames, so it cannot
    accidentally select a training-split image -- doing so previously
    invalidated an evaluation run.

    Returns the resolved filename (not a full path), or None if no
    "<name>test.<ext>" file exists on disk.
    """
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        candidate = name + "test" + ext
        if os.path.exists(os.path.join(images_dir, candidate)):
            return candidate
    return None


def build_confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES):
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def wilson_ci(successes: int, n: int, z: float = 1.96) -> list:
    """
    95% Wilson score interval for a binomial proportion.

    Reported alongside sensitivity/specificity because this test split is
    small (see n_referable_true / n_non_referable_true): a bare point
    estimate on a few dozen cases can look like it clears a target when
    the interval says the study cannot resolve that question either way.
    Wilson rather than normal-approximation because it stays valid at
    small n and near 0/1.
    """
    if n == 0:
        return [0.0, 0.0]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def referable_threshold_sweep(y_true, prob_rows, thresholds=None) -> list:
    """
    Sweeps the decision threshold on P(referable) = P(2)+P(3)+P(4)
    instead of taking argmax over the 5 classes.

    Argmax implicitly fixes an operating point; for a screening tool the
    right operating point is usually not argmax, because a missed
    referable case costs far more than a false alarm. This reports the
    whole sensitivity/specificity trade so an operating point can be
    chosen deliberately rather than inherited.

    prob_rows: list of dicts {class_name: percentage}, as returned in
    all_class_scores. No re-inference -- this is a post-hoc re-reading of
    probabilities the model already produced.
    """
    if thresholds is None:
        thresholds = [round(t / 100, 2) for t in range(5, 100, 5)]

    referable_names = [DR_CLASSES[g] for g in range(NUM_CLASSES) if is_referable(g)]
    ref_true = [int(is_referable(g)) for g in y_true]
    p_ref = [sum(row[name] for name in referable_names) / 100.0 for row in prob_rows]

    sweep = []
    for t in thresholds:
        pred = [int(p >= t) for p in p_ref]
        tp = sum(1 for a, b in zip(ref_true, pred) if a == 1 and b == 1)
        fn = sum(1 for a, b in zip(ref_true, pred) if a == 1 and b == 0)
        fp = sum(1 for a, b in zip(ref_true, pred) if a == 0 and b == 1)
        tn = sum(1 for a, b in zip(ref_true, pred) if a == 0 and b == 0)
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        sweep.append({
            "threshold": t,
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "sensitivity_ci95": wilson_ci(tp, tp + fn),
            "specificity_ci95": wilson_ci(tn, tn + fp),
            "true_positive": tp, "false_negative": fn,
            "false_positive": fp, "true_negative": tn,
            "meets_target": bool(sens > 0.90 and spec > 0.85),
        })
    return sweep


def referable_metrics(y_true, y_pred) -> dict:
    """
    Derives the binary referable-DR outcome from 5-class grades and
    computes sensitivity/specificity/precision/recall + a 2x2 confusion
    matrix. This is a DERIVED metric from the existing 5-class
    predictions -- no separate binary model, no re-inference.

    Sensitivity = recall for the referable (positive) class -- of all
    patients who actually need a doctor, what fraction did we catch?
    Specificity = recall for the non-referable (negative) class -- of
    all patients who don't need one, what fraction did we correctly
    clear?

    These are NOT claimed to meet any target (e.g. the official PS's
    >90% sensitivity / >85% specificity) unless the numbers below
    actually show it -- they are computed straight from the held-out
    test results, whatever they turn out to be.
    """
    ref_true = [int(is_referable(g)) for g in y_true]
    ref_pred = [int(is_referable(g)) for g in y_pred]

    tp = sum(1 for t, p in zip(ref_true, ref_pred) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(ref_true, ref_pred) if t == 1 and p == 0)
    fp = sum(1 for t, p in zip(ref_true, ref_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(ref_true, ref_pred) if t == 0 and p == 0)

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = sensitivity  # recall for the positive (referable) class

    return {
        "referable_threshold_grade": REFERABLE_DR_THRESHOLD,
        "n_referable_true": tp + fn,
        "n_non_referable_true": tn + fp,
        "true_positive": tp,
        "false_negative": fn,
        "false_positive": fp,
        "true_negative": tn,
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        # 95% Wilson intervals -- with a test split this small the interval,
        # not the point estimate, is what says whether a target is actually
        # demonstrated. Report both.
        "sensitivity_ci95": wilson_ci(tp, tp + fn),
        "specificity_ci95": wilson_ci(tn, tn + fp),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "confusion_matrix": {
            "labels": ["Non-referable (0-1)", "Referable (2-4)"],
            "matrix": [[tn, fp], [fn, tp]],  # rows=true, cols=predicted
        },
        "meets_who_target": bool(sensitivity > 0.90 and specificity > 0.85),
    }


def precision_recall_f1(matrix, num_classes=NUM_CLASSES):
    per_class = {}
    for c in range(num_classes):
        tp = matrix[c][c]
        fp = sum(matrix[r][c] for r in range(num_classes)) - tp
        fn = sum(matrix[c][r] for r in range(num_classes)) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[DR_CLASSES[c]] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": sum(matrix[c]),
        }
    return per_class


def quadratic_weighted_kappa(y_true, y_pred, num_classes=NUM_CLASSES):
    matrix = build_confusion_matrix(y_true, y_pred, num_classes)
    n = len(y_true)
    if n == 0:
        return 0.0

    hist_true = [sum(matrix[t]) for t in range(num_classes)]
    hist_pred = [sum(matrix[t][p] for t in range(num_classes)) for p in range(num_classes)]
    weights = [
        [((t - p) ** 2) / ((num_classes - 1) ** 2) for p in range(num_classes)]
        for t in range(num_classes)
    ]
    expected = [
        [hist_true[t] * hist_pred[p] / n for p in range(num_classes)]
        for t in range(num_classes)
    ]

    numerator = sum(
        weights[t][p] * matrix[t][p] for t in range(num_classes) for p in range(num_classes)
    )
    denominator = sum(
        weights[t][p] * expected[t][p] for t in range(num_classes) for p in range(num_classes)
    )
    if denominator == 0:
        return 1.0
    return 1 - numerator / denominator


def render_confusion_matrix_png(matrix, out_path, num_classes=NUM_CLASSES):
    """Hand-drawn grid via PIL -- no matplotlib dependency needed."""
    cell = 90
    margin = 140
    size = margin + cell * num_classes
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)

    labels = [DR_CLASSES[i] for i in range(num_classes)]
    max_val = max((max(row) for row in matrix), default=1) or 1

    for t in range(num_classes):
        for p in range(num_classes):
            x0 = margin + p * cell
            y0 = margin + t * cell
            val = matrix[t][p]
            shade = int(255 - (val / max_val) * 200)
            color = (255, shade, shade) if t == p else (shade, shade, 255)
            draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=color, outline="black")
            draw.text((x0 + cell // 2 - 8, y0 + cell // 2 - 6), str(val), fill="black")

    for i, label in enumerate(labels):
        draw.text((margin + i * cell + 5, margin - 30), label[:8], fill="black")
        draw.text((5, margin + i * cell + cell // 2 - 6), label[:14], fill="black")

    draw.text((5, 5), "Predicted ->", fill="black")
    draw.text((5, 20), "(rows = true grade)", fill="black")

    img.save(out_path)


def main():
    parser = argparse.ArgumentParser(
        description="Batch-evaluate DRModelEngine against labeled ground truth."
    )
    parser.add_argument("images_dir", help="Folder of fundus images to evaluate")
    parser.add_argument("labels_csv", help="CSV with an image-name column and a grade column")
    parser.add_argument(
        "--weights",
        default=os.path.join("..", "models", "diabetic_retinopathy_full_model.pth"),
    )
    parser.add_argument(
        "--architecture", default="resnet50", choices=["resnet50", "efficientnet_b0"]
    )
    parser.add_argument("--output-dir", default=os.path.join("..", "output", "eval"))
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Evaluate only the first N labeled images (useful for smoke tests)",
    )
    parser.add_argument(
        "--idrid-test-layout", action="store_true",
        help=(
            "IDRiD-specific mode: images_dir holds BOTH training-split (plain "
            "filenames) and testing-split ('<name>test.<ext>') photographs that "
            "collide on the same base name. When set, each labels_csv entry is "
            "resolved ONLY against '<name>test.<ext>' -- never the plain file -- "
            "so a testing-CSV run can never accidentally score training-split "
            "images. Use this for the official IDRiD testing CSV."
        ),
    )
    parser.add_argument(
        "--clahe", action="store_true",
        help=(
            "Apply green-channel CLAHE before classification. NOT the default, "
            "and NOT what main.py does: this checkpoint was fine-tuned on raw "
            "images, and CLAHE at inference measurably degrades it "
            "(58.75%% -> 25.00%% accuracy; see output/eval_ablation/). Kept so "
            "that result stays reproducible."
        ),
    )
    parser.add_argument(
        "--apply-quality-gate", action="store_true",
        help=(
            "Skip images the live quality gate would reject, so metrics "
            "describe the population the deployed system actually grades. "
            "Without this flag every labeled image is scored, including ones "
            "main.py would refuse to screen."
        ),
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    labels = load_labels(args.labels_csv)
    print(f"Loaded {len(labels)} labels from {args.labels_csv}")

    image_files = []
    if args.idrid_test_layout:
        missing = []
        for name in labels:
            resolved = resolve_idrid_test_image(args.images_dir, name)
            if resolved is not None:
                image_files.append((resolved, labels[name]))
            else:
                missing.append(name)
        image_files.sort(key=lambda x: x[0])
        print(
            f"IDRiD test-split layout: {len(labels)} CSV entries, "
            f"{len(image_files)} matched '<name>test.<ext>' images, "
            f"{len(missing)} missing"
        )
        if missing:
            preview = ", ".join(sorted(missing)[:10])
            more = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            print(f"  Missing testing images: {preview}{more}")
    else:
        for fname in sorted(os.listdir(args.images_dir)):
            stem = os.path.splitext(fname)[0]
            if stem in labels:
                image_files.append((fname, labels[stem]))

    if args.limit:
        image_files = image_files[: args.limit]

    if not image_files:
        print("No images in images_dir matched any label in labels_csv. Nothing to evaluate.")
        sys.exit(1)

    print(f"Evaluating {len(image_files)} labeled images...")
    engine = DRModelEngine(weights_path=args.weights, architecture=args.architecture)

    preprocessing_mode = "clahe" if args.clahe else "raw"
    print(f"Classifier input: {preprocessing_mode.upper()}"
          + (" (matches the live main.py path)" if args.clahe
             else " (raw images -- NOTE: main.py applies CLAHE, so this is not the live config)"))

    y_true, y_pred, confidences, prob_rows, per_image = [], [], [], [], []
    gated_out = []
    for fname, true_grade in image_files:
        path = os.path.join(args.images_dir, fname)
        # Classifier input. With --clahe this mirrors main.py's live path
        # exactly (green-channel CLAHE before inference); without it, raw
        # images are scored. CLAHE measurably shifts predictions toward
        # higher severity on this checkpoint, so which mode produced a
        # given metric matters and is recorded in metrics.json.
        bgr_image = cv2.imread(path)

        if args.apply_quality_gate:
            gate = check_quality(bgr_image)
            if gate["status"] == "REJECTED":
                gated_out.append({"image": fname, "reason": gate["reason"], "true_grade": true_grade})
                print(f"  [GATED] {fname}: {gate['reason']} -- not screened by the live pipeline either")
                continue

        if args.clahe:
            bgr_image = enhance_image_clahe(bgr_image)
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_image)
        result = engine.predict(img, skip_gradcam=True)
        y_true.append(true_grade)
        y_pred.append(result["grade"])
        confidences.append(result["confidence"])
        prob_rows.append(result["all_class_scores"])
        per_image.append({
            "image": fname,
            "true_grade": true_grade,
            "predicted_grade": result["grade"],
            "confidence": result["confidence"],
            # Full 5-class vector, needed for post-hoc threshold sweeping
            # without re-running inference.
            "all_class_scores": result["all_class_scores"],
            "correct": true_grade == result["grade"],
        })
        status = "OK" if true_grade == result["grade"] else "MISS"
        print(f"  [{status}] {fname}: true={true_grade} pred={result['grade']} conf={result['confidence']}%")

    matrix = build_confusion_matrix(y_true, y_pred)
    per_class = precision_recall_f1(matrix)
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    kappa = quadratic_weighted_kappa(y_true, y_pred)
    correctness = [t == p for t, p in zip(y_true, y_pred)]
    correct_conf = [c for c, ok in zip(confidences, correctness) if ok]
    incorrect_conf = [c for c, ok in zip(confidences, correctness) if not ok]
    referable = referable_metrics(y_true, y_pred)
    sweep = referable_threshold_sweep(y_true, prob_rows)

    metrics = {
        "weights_used": args.weights,
        # Which classifier input produced these numbers. "clahe" matches the
        # live main.py path; "raw" does not. Recorded so a metric can never
        # be quoted without its configuration.
        "preprocessing": preprocessing_mode,
        # Whether the live quality gate was applied. When True, n_images is the
        # population the deployed system would actually grade, and
        # n_gated_out counts images it would have refused to screen.
        "quality_gate_applied": bool(args.apply_quality_gate),
        "n_gated_out": len(gated_out),
        "gated_out": gated_out,
        "n_images": len(y_true),
        "accuracy": round(accuracy, 4),
        "quadratic_weighted_kappa": round(kappa, 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
        "confusion_matrix_labels": [DR_CLASSES[i] for i in range(NUM_CLASSES)],
        "mean_confidence_correct": round(sum(correct_conf) / len(correct_conf), 2) if correct_conf else None,
        "mean_confidence_incorrect": round(sum(incorrect_conf) / len(incorrect_conf), 2) if incorrect_conf else None,
        "referable_dr": referable,
        "referable_threshold_sweep": sweep,
    }

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    per_image_path = os.path.join(args.output_dir, "per_image_results.json")
    with open(per_image_path, "w") as f:
        json.dump(per_image, f, indent=2)

    cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
    render_confusion_matrix_png(matrix, cm_path)

    report_path = os.path.join(args.output_dir, "eval_report.md")
    with open(report_path, "w") as f:
        f.write("# Model Evaluation Report (prototype)\n\n")
        f.write(f"Evaluated on {len(y_true)} labeled images from `{args.labels_csv}`.\n\n")
        f.write(
            "**This is a prototype evaluation run, not a clinically validated "
            "benchmark.** Numbers are only as trustworthy as the labels supplied above.\n\n"
        )
        f.write(f"- Weights used: `{args.weights}`\n")
        f.write(
            f"- Classifier input: **{preprocessing_mode.upper()}**"
            + (" (matches the live main.py path)\n" if args.clahe
               else " (raw images -- main.py applies CLAHE, so this is NOT the live configuration)\n")
        )
        f.write(f"- Accuracy: **{accuracy:.2%}**\n")
        f.write(f"- Quadratic-weighted kappa: **{kappa:.4f}** (standard ordinal-agreement metric for DR grading)\n")
        f.write(f"- Mean confidence when correct: {metrics['mean_confidence_correct']}%\n")
        f.write(f"- Mean confidence when incorrect: {metrics['mean_confidence_incorrect']}%\n\n")
        f.write("## Per-class metrics\n\n")
        f.write("| Class | Precision | Recall | F1 | Support |\n|---|---|---|---|---|\n")
        for label, m in per_class.items():
            f.write(f"| {label} | {m['precision']} | {m['recall']} | {m['f1']} | {m['support']} |\n")
        f.write("\n## Referable DR (Grades 0-1 = non-referable, 2-4 = referable)\n\n")
        f.write(
            "**Derived from the same 5-class predictions above -- not a separate "
            "model.** The official problem statement's target is sensitivity >90% "
            "and specificity >85%; the numbers below are whatever this evaluation "
            "run actually produced, not adjusted to meet that target.\n\n"
        )
        sc = referable["sensitivity_ci95"]
        pc = referable["specificity_ci95"]
        f.write(
            f"- Sensitivity (catches referable cases): **{referable['sensitivity']:.2%}** "
            f"(95% CI {sc[0]:.1%}-{sc[1]:.1%}, n={referable['n_referable_true']})\n"
        )
        f.write(
            f"- Specificity (correctly clears non-referable cases): **{referable['specificity']:.2%}** "
            f"(95% CI {pc[0]:.1%}-{pc[1]:.1%}, n={referable['n_non_referable_true']})\n"
        )
        f.write(f"- Precision: {referable['precision']:.2%}\n")
        f.write(
            f"- Meets the >90% sensitivity / >85% specificity target (point estimates): "
            f"**{'YES' if referable['meets_who_target'] else 'NO'}**\n\n"
        )
        f.write(
            "> **Statistical power.** The confidence intervals above are wide because this "
            "test split is small. Where an interval spans a target, this evaluation cannot "
            "demonstrate the target is met *or* missed -- it is underpowered for that claim. "
            "Report the intervals, not just the point estimates.\n\n"
        )
        f.write("| | Predicted non-referable | Predicted referable |\n|---|---|---|\n")
        cm = referable["confusion_matrix"]["matrix"]
        f.write(f"| **Actually non-referable** | {cm[0][0]} (TN) | {cm[0][1]} (FP) |\n")
        f.write(f"| **Actually referable** | {cm[1][0]} (FN) | {cm[1][1]} (TP) |\n")

        f.write("\n## Referable-DR operating point sweep\n\n")
        f.write(
            "Threshold applied to P(referable) = P(Moderate) + P(Severe) + P(Proliferative), "
            "instead of taking argmax over the five classes. Same model, same predictions -- "
            "only the decision rule changes. Lower thresholds buy sensitivity at the cost of "
            "specificity, which is usually the correct trade for screening.\n\n"
        )
        f.write("| Threshold | Sensitivity (95% CI) | Specificity (95% CI) | FN | FP | Meets target |\n")
        f.write("|---|---|---|---|---|---|\n")
        for row in sweep:
            s, p = row["sensitivity_ci95"], row["specificity_ci95"]
            f.write(
                f"| {row['threshold']:.2f} | {row['sensitivity']:.1%} ({s[0]:.0%}-{s[1]:.0%}) | "
                f"{row['specificity']:.1%} ({p[0]:.0%}-{p[1]:.0%}) | {row['false_negative']} | "
                f"{row['false_positive']} | {'YES' if row['meets_target'] else 'no'} |\n"
            )
        f.write("\nSee `confusion_matrix.png` and `metrics.json` for full detail.\n")

    sc, pc = referable["sensitivity_ci95"], referable["specificity_ci95"]
    print(f"\n[{preprocessing_mode.upper()} input] Accuracy: {accuracy:.2%}  |  Quadratic-weighted kappa: {kappa:.4f}")
    print(
        f"Referable DR -- sensitivity: {referable['sensitivity']:.2%} "
        f"(95% CI {sc[0]:.1%}-{sc[1]:.1%}, n={referable['n_referable_true']})  "
        f"specificity: {referable['specificity']:.2%} "
        f"(95% CI {pc[0]:.1%}-{pc[1]:.1%}, n={referable['n_non_referable_true']})  "
        f"(target >90%/>85%: {'MET' if referable['meets_who_target'] else 'NOT MET'})"
    )
    meeting = [r for r in sweep if r["meets_target"]]
    if meeting:
        best = max(meeting, key=lambda r: r["sensitivity"])
        print(
            f"Threshold sweep: {len(meeting)} operating point(s) meet BOTH targets; "
            f"best sensitivity at threshold {best['threshold']:.2f} -> "
            f"sens {best['sensitivity']:.2%}, spec {best['specificity']:.2%}"
        )
    else:
        print("Threshold sweep: NO operating point meets both targets on this test split.")
    print(f"Wrote: {metrics_path}, {per_image_path}, {cm_path}, {report_path}")


if __name__ == "__main__":
    main()
