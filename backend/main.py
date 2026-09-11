"""
main.py
--------
FastAPI backend for the Diabetic Retinopathy screening pipeline.

Responsibilities:
1. Expose POST /api/v1/screen — accepts an uploaded fundus image.
2. Run quality_enhancement.py first (blur check + CLAHE enhancement).
- If quality fails -> return {"quality": "FAIL", "reason": "Blur detected"}.
3. If quality passes -> forward the enhanced image to model_engine.py
for DR grade + confidence + Grad-CAM heatmap.
4. Generate a downloadable PDF summary report (ReportLab) with patient
details, DR grade, and the heatmap image.

Author: Member 3 (Backend Lead)
"""

import io
import os
import re
import json
import base64
import uuid
from datetime import datetime

import cv2
import numpy as np
from PIL import Image as PILImage

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

# ----------------------------------------------------------------------
# STEP 1: Import our two teammates' modules
# ----------------------------------------------------------------------
from quality_enhancement import check_quality
from model_engine import DRModelEngine, is_referable, CANDIDATE_REGION_DISCLAIMER, DR_CLASSES


# ----------------------------------------------------------------------
# STEP 2: App setup + config
# ----------------------------------------------------------------------
app = FastAPI(title="DR Screening API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

MODEL_WEIGHTS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "idrid_finetuned_resnet50.pth"
)

MODEL_ARCH = "resnet50"


# ----------------------------------------------------------------------
# STEP 3: Load the ML model ONCE at startup (not per-request — slow!)
# ----------------------------------------------------------------------
engine: DRModelEngine = None

@app.on_event("startup")
def load_model():
    global engine
    engine = DRModelEngine(weights_path=MODEL_WEIGHTS_PATH, architecture=MODEL_ARCH)
    print("DR model loaded and ready.")


# ----------------------------------------------------------------------
# STEP 4: Helper — read the uploaded file into an OpenCV (BGR) image
# ----------------------------------------------------------------------
def read_uploaded_image(file_bytes: bytes) -> np.ndarray:
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
    return image


# ----------------------------------------------------------------------
# STEP 4b: Helper — downsize an image before embedding it in the PDF.
# The report only ever displays these at 7cm x 7cm; encoding/writing
# them at full camera resolution (often 4000+ px) was measured as the
# dominant cost of PDF generation (~80% of total request time). This
# only changes what gets written to the PDF's own image files -- it
# does not touch Grad-CAM, the API response, or the uploaded image.
# ----------------------------------------------------------------------
PDF_IMAGE_MAX_DIM = 1000  # px, long edge -- ample for a 7cm print/screen display


def resize_for_pdf(pil_image: PILImage.Image, max_dim: int = PDF_IMAGE_MAX_DIM) -> PILImage.Image:
    width, height = pil_image.size
    if max(width, height) <= max_dim:
        return pil_image
    scale = max_dim / float(max(width, height))
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return pil_image.resize(new_size, PILImage.LANCZOS)


# ----------------------------------------------------------------------
# STEP 5: Helper — build the PDF summary report with ReportLab
# ----------------------------------------------------------------------
def generate_pdf_report(
    patient_name: str,
    patient_id: str,
    grade_label: str,
    confidence: float,
    all_scores: dict,
    heatmap_base64: str,
    original_bgr_image: np.ndarray,
    referable: bool,
    candidate_regions: list,
    report_id: str = None,
    review: dict = None,
) -> str:
    """
    Builds a PDF containing patient details, the DR grade/confidence,
    a scores table, and the Grad-CAM heatmap image.
    Returns the path to the saved PDF file.

    report_id: pass an existing id to REGENERATE that report in place
    (same filename, reusing the already-written images). None mints a new one.
    review: optional clinician review dict -- when present, the reviewer's
    confirm/override decision and note are appended to the report, so the
    human-in-the-loop outcome actually reaches the deliverable document.
    """
    # 5a. Create (or reuse) the report id and filename
    if report_id is None:
        report_id = uuid.uuid4().hex[:8]
    pdf_path = os.path.join(REPORT_DIR, f"DR_Report_{report_id}.pdf")

    # 5b. Set up the ReportLab document and default styles
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    # 5c. Title + timestamp
    elements.append(Paragraph("Diabetic Retinopathy Screening Report", styles["Title"]))
    elements.append(Paragraph(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), styles["Normal"]))
    elements.append(Spacer(1, 0.5 * cm))

    # 5d. Patient details table
    patient_table = Table([
        ["Patient Name", patient_name or "N/A"],
        ["Patient ID", patient_id or "N/A"],
    ], colWidths=[5 * cm, 10 * cm])
    patient_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
    ]))
    elements.append(patient_table)
    elements.append(Spacer(1, 0.7 * cm))

    # 5e. DR grade + confidence summary
    elements.append(Paragraph(f"<b>DR Severity Grade:</b> {grade_label}", styles["Heading2"]))
    elements.append(Paragraph(f"<b>Confidence:</b> {confidence}%", styles["Normal"]))
    referable_text = "YES -- refer to doctor" if referable else "No -- routine follow-up"
    referable_color = "red" if referable else "green"
    elements.append(Paragraph(
        f'<b>Referable DR (Grade 2+):</b> <font color="{referable_color}">{referable_text}</font>',
        styles["Normal"],
    ))
    elements.append(Spacer(1, 0.4 * cm))

    # 5f. Full class-score breakdown table
    score_rows = [["Class", "Confidence (%)"]] + [
        [label, f"{score}%"] for label, score in all_scores.items()
    ]
    score_table = Table(score_rows, colWidths=[8 * cm, 5 * cm])
    score_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]))
    elements.append(score_table)
    elements.append(Spacer(1, 0.7 * cm))

    # 5g. Save the original fundus image to a temp file (ReportLab needs a path or
    # buffer), resized to PDF_IMAGE_MAX_DIM first -- see resize_for_pdf() above.
    # This is a local copy for the PDF only; it does not touch original_bgr_image
    # or anything the caller holds.
    original_path = os.path.join(REPORT_DIR, f"{report_id}_original.png")
    if original_bgr_image is not None:
        original_rgb = cv2.cvtColor(original_bgr_image, cv2.COLOR_BGR2RGB)
        original_pil = resize_for_pdf(PILImage.fromarray(original_rgb))
        original_pil.save(original_path)
    # else: regenerating an existing report -- the resized PNG is already on disk.

    # 5h. Decode the base64 heatmap and resize the same way before writing to disk.
    # The full-resolution PNG bytes from model_engine.py are decoded here but never
    # written to disk at full size -- only the downsized copy is. heatmap_base64
    # itself (already captured by the caller for the API response before this
    # function runs) is a separate string and is untouched by this.
    heatmap_path = os.path.join(REPORT_DIR, f"{report_id}_heatmap.png")
    if heatmap_base64 is not None:
        heatmap_bytes = base64.b64decode(heatmap_base64)
        heatmap_pil = resize_for_pdf(PILImage.open(io.BytesIO(heatmap_bytes)))
        heatmap_pil.save(heatmap_path)
    # else: regenerating -- reuse the heatmap PNG already written for this report.

    # 5i. Add both images side by side using a table layout
    elements.append(Paragraph("Fundus Image vs. Grad-CAM Heatmap", styles["Heading3"]))
    image_table = Table([[
        RLImage(original_path, width=7 * cm, height=7 * cm),
        RLImage(heatmap_path, width=7 * cm, height=7 * cm),
    ]])
    elements.append(image_table)
    elements.append(Spacer(1, 0.5 * cm))

    # 5i2. Candidate suspicious regions -- derived from thresholding the
    # Grad-CAM heatmap above (plain OpenCV, no separate lesion model).
    # Explicitly labeled as NOT clinically confirmed lesions.
    if candidate_regions:
        elements.append(Paragraph("AI-Attention Candidate Regions (not confirmed lesions)", styles["Heading3"]))
        elements.append(Paragraph(f"<i>{CANDIDATE_REGION_DISCLAIMER}</i>", styles["Normal"]))
        elements.append(Spacer(1, 0.2 * cm))
        region_rows = [["#", "Area (% of image)", "Mean attention"]] + [
            [str(i + 1), f"{r['area_pct_of_image']}%", f"{r['mean_activation']}"]
            for i, r in enumerate(candidate_regions)
        ]
        region_table = Table(region_rows, colWidths=[2 * cm, 6 * cm, 5 * cm])
        region_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]))
        elements.append(region_table)

    # 5i3. Clinician review outcome. Only present once a reviewer has actually
    # confirmed or overridden the AI result -- the first version of this report
    # is generated at screening time, before any review exists.
    elements.append(Spacer(1, 0.7 * cm))
    elements.append(Paragraph("Clinical Review", styles["Heading3"]))
    if review:
        final_grade = review.get("review_grade")
        final_label = DR_CLASSES.get(final_grade, "Unknown")
        was_override = review.get("review_decision") == "overridden"
        decision_text = "Overridden by reviewer" if was_override else "Confirmed by reviewer"
        review_rows = [
            ["AI result", f"Grade {grade_label}"],
            ["Reviewer decision", decision_text],
            ["Final reviewed grade", f"Grade {final_grade} - {final_label}"],
            ["Urgent specialist referral", "YES" if review.get("urgent_referral") else "No"],
            ["Signed off by", review.get("doctor_name") or "N/A"],
            ["Reviewed at", review.get("reviewed_at", "N/A")],
        ]
        review_table = Table(review_rows, colWidths=[5 * cm, 10 * cm])
        review_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ]))
        elements.append(review_table)
        findings = [f for f in (review.get("clinical_findings") or []) if f and f != "None"]
        if findings:
            elements.append(Spacer(1, 0.2 * cm))
            elements.append(Paragraph(
                f"<b>Observed clinical findings:</b> {', '.join(findings)}", styles["Normal"]))
        if review.get("review_comment"):
            elements.append(Spacer(1, 0.2 * cm))
            elements.append(Paragraph(
                f"<b>Reviewer note:</b> {review['review_comment']}", styles["Normal"]))
    else:
        elements.append(Paragraph(
            "<i>Not yet reviewed. This report records an AI-assisted screening result "
            "only; a qualified clinician must confirm or override it before it is used "
            "for any clinical decision.</i>",
            styles["Normal"],
        ))

    # 5j. Build the PDF file
    doc.build(elements)

    return pdf_path


# ----------------------------------------------------------------------
# STEP 6: The main screening endpoint
# ----------------------------------------------------------------------
@app.post("/api/v1/screen")
async def screen_image(
    file: UploadFile = File(...),
    patient_name: str = Form(None),
    patient_id: str = Form(None),
):
    # 6a. Read the uploaded file bytes and decode into an OpenCV image
    file_bytes = await file.read()
    original_image = read_uploaded_image(file_bytes)

    # 6b. QUALITY CHECK — blur + illumination (shared with quality_enhancement's
    # own CLI, so the two can no longer use different thresholds)
    quality = check_quality(original_image)
    if quality["status"] == "REJECTED":
        return JSONResponse(content={
            "quality": "FAIL",
            "reason": quality["reason"],
            "blur_score": quality["blur_score"],
            "brightness_score": quality["brightness_score"],
            "fov_coverage": quality["fov_coverage"],
        })

    # 6c-6f. Classify + Grad-CAM -> PDF report. Wrapped together so a bad
    # image or model/report failure returns a clean error instead of an
    # unhandled 500 with a raw stack trace during a live demo.
    try:
        # 6c. Convert the RAW image to RGB PIL for the model.
        #
        # Deliberately NOT CLAHE-enhanced. train_idrid.py fine-tuned this
        # checkpoint on raw images, so feeding CLAHE at inference is a
        # train/inference mismatch. Measured on the 80-image IDRiD test
        # split (see output/eval_ablation/):
        #     raw   -> 58.75% accuracy, kappa 0.7582
        #     CLAHE -> 25.00% accuracy, kappa 0.3619
        # CLAHE shifts predictions about a full grade toward higher
        # severity, which inflates sensitivity (96.7%) while collapsing
        # specificity (47.4%). enhance_image_clahe() remains available in
        # quality_enhancement.py for its CLI/visual-enhancement use; it is
        # simply not part of this classifier's input path.
        rgb_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        model_input_pil = PILImage.fromarray(rgb_image)

        # 6e. Run DR classification + Grad-CAM via model_engine
        prediction = engine.predict(model_input_pil)

        # 6e2. Referable DR: derived binary outcome (Grade 2+ = referable),
        # not a separate model -- see model_engine.is_referable().
        referable = is_referable(prediction["grade"])

        # 6f. Generate the downloadable PDF report
        pdf_path = generate_pdf_report(
            patient_name=patient_name,
            patient_id=patient_id,
            grade_label=prediction["grade_label"],
            confidence=prediction["confidence"],
            all_scores=prediction["all_class_scores"],
            heatmap_base64=prediction["heatmap_base64"],
            original_bgr_image=original_image,
            referable=referable,
            candidate_regions=prediction["candidate_regions"],
        )

        # 6f2. Persist the non-image context for this report so the review
        # endpoint can regenerate the PDF later without the caller having to
        # re-upload the image (the resized PNGs are already on disk).
        report_id = os.path.basename(pdf_path).replace("DR_Report_", "").replace(".pdf", "")
        with open(os.path.join(REPORT_DIR, f"{report_id}_context.json"), "w") as f:
            json.dump({
                "patient_name": patient_name,
                "patient_id": patient_id,
                "grade": prediction["grade"],
                "grade_label": prediction["grade_label"],
                "confidence": prediction["confidence"],
                "all_scores": prediction["all_class_scores"],
                "referable": referable,
                "candidate_regions": prediction["candidate_regions"],
                # Added so a Queue/history view can list and sort real past
                # screenings, and a reviewing doctor can pull up any patient
                # by report_id later, not only the one in their own browser
                # session -- these weren't previously persisted, only
                # returned in the original API response.
                "screened_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "blur_score": quality["blur_score"],
                "brightness_score": quality["brightness_score"],
                "fov_coverage": quality["fov_coverage"],
            }, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Screening pipeline failed: {e}")

    # 6g. Return everything the frontend needs, plus a link to fetch the PDF
    return JSONResponse(content={
        "quality": "PASS",
        "blur_score": quality["blur_score"],
        "brightness_score": quality["brightness_score"],
        "grade": prediction["grade"],
        "grade_label": prediction["grade_label"],
        "confidence": prediction["confidence"],
        "referable": referable,
        "all_class_scores": prediction["all_class_scores"],
        "heatmap_base64": prediction["heatmap_base64"],
        "candidate_regions": prediction["candidate_regions"],
        "candidate_regions_disclaimer": CANDIDATE_REGION_DISCLAIMER,
        "report_pdf_url": f"/api/v1/report/{os.path.basename(pdf_path)}",
    })


# ----------------------------------------------------------------------
# STEP 7: Endpoint to download a previously generated PDF report
# ----------------------------------------------------------------------
# Report ids are 8 hex chars (uuid4().hex[:8]). Validating against that
# keeps user-supplied path segments from escaping REPORT_DIR -- without it,
# a crafted filename like "../../models/weights.pth" would be served.
REPORT_ID_RE = re.compile(r"^[0-9a-f]{8}$")


def _validated_report_id(report_id: str) -> str:
    if not REPORT_ID_RE.match(report_id):
        raise HTTPException(status_code=400, detail="Invalid report id.")
    return report_id


@app.get("/api/v1/queue")
def get_queue():
    """
    Lists every past screening this server has a record of, newest first
    -- real data read from the *_context.json files already written by
    screen_image(), never a fabricated or simulated list. Backs the
    frontend's Queue/history page and lets a reviewing doctor find a
    patient to open, rather than only ever seeing the one screening
    already active in their own browser session.
    """
    entries = []
    for fname in os.listdir(REPORT_DIR):
        if not fname.endswith("_context.json"):
            continue
        report_id = fname[: -len("_context.json")]
        if not REPORT_ID_RE.match(report_id):
            continue  # ignore anything that doesn't look like a real report id
        try:
            with open(os.path.join(REPORT_DIR, fname)) as f:
                ctx = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        entries.append({
            "report_id": report_id,
            "patient_name": ctx.get("patient_name"),
            "patient_id": ctx.get("patient_id"),
            "grade": ctx.get("grade"),
            "grade_label": ctx.get("grade_label"),
            "referable": ctx.get("referable"),
            "screened_at": ctx.get("screened_at"),
            "reviewed": ctx.get("review") is not None,
            "review_decision": (ctx.get("review") or {}).get("review_decision"),
            "urgent_referral": (ctx.get("review") or {}).get("urgent_referral", False),
        })
    entries.sort(key=lambda e: e["screened_at"] or "", reverse=True)
    return JSONResponse(content={"count": len(entries), "entries": entries})


@app.get("/api/v1/report/{report_id}/context")
def get_report_context(report_id: str):
    """Full stored context for one report -- lets the Doctor Review page open any past patient by id, not only the current session's."""
    report_id = _validated_report_id(report_id)
    context_path = os.path.join(REPORT_DIR, f"{report_id}_context.json")
    if not os.path.exists(context_path):
        raise HTTPException(status_code=404, detail="No screening context found for that report id.")
    with open(context_path) as f:
        ctx = json.load(f)
    ctx["report_id"] = report_id
    ctx["report_pdf_url"] = f"/api/v1/report/DR_Report_{report_id}.pdf"
    return JSONResponse(content=ctx)


@app.get("/api/v1/report/{report_id}/image/{kind}")
def get_report_image(report_id: str, kind: str):
    """Serves the persisted original/heatmap PNG for a report, so any page can display a past patient's images without re-uploading anything."""
    report_id = _validated_report_id(report_id)
    if kind not in ("original", "heatmap"):
        raise HTTPException(status_code=400, detail="kind must be 'original' or 'heatmap'.")
    file_path = os.path.join(REPORT_DIR, f"{report_id}_{kind}.png")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Image not found for that report id.")
    return FileResponse(file_path, media_type="image/png")


@app.get("/api/v1/report/{filename}")
def get_report(filename: str):
    # Only ever serve DR_Report_<8 hex>.pdf from REPORT_DIR.
    match = re.match(r"^DR_Report_([0-9a-f]{8})\.pdf$", filename)
    if not match:
        raise HTTPException(status_code=400, detail="Invalid report filename.")
    file_path = os.path.join(REPORT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(file_path, media_type="application/pdf", filename=filename)


# ----------------------------------------------------------------------
# STEP 7b: Attach a clinician review to an existing report and regenerate
# its PDF. The screening PDF is produced before any review exists, so
# without this the human-in-the-loop decision never reaches the document.
# Regeneration reuses the images already written for this report -- the
# caller does not re-upload anything and the model is not re-run.
# ----------------------------------------------------------------------
@app.post("/api/v1/report/{report_id}/review")
def attach_review(
    report_id: str,
    review_decision: str = Form(...),
    review_grade: int = Form(...),
    review_comment: str = Form(""),
    doctor_name: str = Form(...),
    urgent_referral: bool = Form(False),
    clinical_findings: str = Form(""),
):
    report_id = _validated_report_id(report_id)

    if review_decision not in ("confirmed", "overridden"):
        raise HTTPException(status_code=400, detail="review_decision must be 'confirmed' or 'overridden'.")
    if review_grade not in DR_CLASSES:
        raise HTTPException(status_code=400, detail=f"review_grade must be one of {sorted(DR_CLASSES)}.")
    # Accountability requirement: a report can only be signed off by a
    # named reviewer, never anonymously -- enforced here too, not just in
    # the frontend, since this endpoint is the actual point of record.
    if not doctor_name.strip():
        raise HTTPException(status_code=400, detail="doctor_name is required to sign off a report.")

    context_path = os.path.join(REPORT_DIR, f"{report_id}_context.json")
    if not os.path.exists(context_path):
        raise HTTPException(status_code=404, detail="No screening context found for that report id.")

    with open(context_path) as f:
        ctx = json.load(f)

    review = {
        "review_decision": review_decision,
        "review_grade": review_grade,
        "review_comment": review_comment,
        "doctor_name": doctor_name.strip(),
        "urgent_referral": urgent_referral,
        # Sent as a "|"-joined string (Form data has no native list type);
        # split back into a list for storage/display.
        "clinical_findings": [f for f in clinical_findings.split("|") if f],
        "reviewed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        pdf_path = generate_pdf_report(
            patient_name=ctx["patient_name"],
            patient_id=ctx["patient_id"],
            grade_label=ctx["grade_label"],
            confidence=ctx["confidence"],
            all_scores=ctx["all_scores"],
            heatmap_base64=None,        # reuse the heatmap PNG already on disk
            original_bgr_image=None,    # reuse the fundus PNG already on disk
            referable=ctx["referable"],
            candidate_regions=ctx["candidate_regions"],
            report_id=report_id,        # regenerate in place, same filename
            review=review,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Report regeneration failed: {e}")

    ctx["review"] = review
    with open(context_path, "w") as f:
        json.dump(ctx, f)

    return JSONResponse(content={
        "status": "ok",
        "report_id": report_id,
        "review": review,
        "report_pdf_url": f"/api/v1/report/{os.path.basename(pdf_path)}",
    })


# ----------------------------------------------------------------------
# STEP 8: Local dev entry point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
    