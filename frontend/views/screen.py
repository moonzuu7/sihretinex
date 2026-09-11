"""
views/screen.py
----------------
"Screen Patient" page: upload a fundus image, run it through the
quality gate + AI classifier, and show the result with its Grad-CAM
explanation. This is the health-worker-facing capture step; clinical
sign-off happens separately on the Doctor Review page, using the
report_id this page hands off via session state.

Backend contract unchanged -- see common.call_screening_api() for the
exact request and the PASS/FAIL branches below for the exact response
fields consumed.
"""

import io

import requests
import streamlit as st
from PIL import Image

from common import (
    COLORS, SEVERITY, tier_colors, icon, card_title,
    call_screening_api, decode_base64_image, quality_tile_status,
    report_id_from_url,
)

st.markdown(card_title("upload", "Screen a patient"), unsafe_allow_html=True)
st.markdown(
    '<div class="dr-muted" style="margin-top:-0.6rem;margin-bottom:1rem;">'
    "Capture step for health-camp staff. A completed screening is handed off "
    "to the Doctor Review page for clinical sign-off &mdash; it is not final here."
    "</div>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# 1. UPLOAD
# ----------------------------------------------------------------------
with st.container(border=True):
    st.markdown(card_title("upload", "Upload a fundus image"), unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        patient_name = st.text_input("Patient name (optional)")
    with col_b:
        patient_id = st.text_input("Patient ID (optional)")

    uploaded_file = st.file_uploader(
        "Drag and drop a retina/fundus image, or browse",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.read()
        try:
            dims = Image.open(io.BytesIO(image_bytes)).size
        except Exception:
            dims = None

        preview_col, info_col = st.columns([1, 1.4])
        with preview_col:
            st.image(image_bytes, width="stretch")
        with info_col:
            size_kb = len(image_bytes) / 1024
            dim_text = f"{dims[0]} x {dims[1]} px" if dims else "unknown dimensions"
            st.markdown(
                f"""
                <div class="dr-muted" style="margin-top:0.4rem;">
                    <b>{uploaded_file.name}</b><br/>
                    {dim_text} &middot; {size_kb:.0f} KB
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            run_clicked = st.button("Run screening", type="primary")

        if run_clicked:
            with st.spinner("Checking image quality and running AI analysis..."):
                try:
                    api_result = call_screening_api(image_bytes, uploaded_file.name, patient_name, patient_id)
                    st.session_state.result = api_result
                    st.session_state.uploaded_image_bytes = image_bytes
                    st.session_state.uploaded_filename = uploaded_file.name
                    st.session_state.uploaded_dims = dims
                    st.session_state.screened_patient_name = patient_name
                    st.session_state.screened_patient_id = patient_id
                    if api_result.get("quality") == "PASS":
                        report_id = report_id_from_url(api_result["report_pdf_url"])
                        st.session_state.last_screened_report_id = report_id
                        st.session_state.review_selected_report_id = report_id
                except requests.exceptions.RequestException as e:
                    st.error(f"Could not reach the backend: {e}")
                    st.session_state.result = None

result = st.session_state.result
has_result = result is not None
quality_passed = has_result and result.get("quality") == "PASS"


# ----------------------------------------------------------------------
# 2. QUALITY CHECK
# ----------------------------------------------------------------------
if has_result:
    reason = result.get("reason", "")
    # The fundus-plausibility check runs before focus/brightness/FOV in the
    # backend gate and, when it fails, those three scores describe a photo
    # that was never a retina to begin with -- showing "FOCUS: sharp" on a
    # photo of a dog is actively misleading. Skip that grid for this one
    # reason; every other rejection still shows it.
    not_a_fundus_image = reason == "Does not appear to be a fundus (retina) photograph"

    focus_status, focus_color, focus_desc = quality_tile_status("focus", reason)
    bright_status, bright_color, bright_desc = quality_tile_status("brightness", reason)
    fov_status, fov_color, fov_desc = quality_tile_status("fov", reason)
    fov_pct = result.get("fov_coverage")
    fov_display = f"{fov_pct * 100:.0f}%" if fov_pct is not None else "n/a"

    with st.container():
        st.markdown('<div class="dr-card">', unsafe_allow_html=True)
        st.markdown(card_title("check", "Image quality check"), unsafe_allow_html=True)
        st.markdown(
            '<div class="dr-muted" style="margin-top:-0.6rem;margin-bottom:0.9rem;">'
            "Screening gate: every image is checked before AI analysis runs. "
            "A failed check blocks screening rather than producing an unreliable result."
            "</div>",
            unsafe_allow_html=True,
        )

        if not_a_fundus_image:
            st.markdown(
                f"""
                <div class="dr-verdict" style="background:{COLORS['urgent_bg']};color:{COLORS['urgent']}">
                    {icon('alert', 18, COLORS['urgent'])} {reason}
                </div>
                <div class="dr-muted" style="margin-top:0.6rem;">
                    <b>AI screening was not run.</b> Focus, brightness, and field-of-view
                    scores aren't shown because this doesn't look like a retinal fundus
                    photograph in the first place &mdash; please upload an actual fundus image.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="dr-quality-grid">
                    <div class="dr-tile">
                        <div class="dr-tile-label">FOCUS</div>
                        <div class="dr-tile-value">{result['blur_score']}</div>
                        <div class="dr-tile-status" style="color:{focus_color}">{focus_status}</div>
                        <div class="dr-tile-desc">{focus_desc}</div>
                    </div>
                    <div class="dr-tile">
                        <div class="dr-tile-label">BRIGHTNESS</div>
                        <div class="dr-tile-value">{result['brightness_score']}</div>
                        <div class="dr-tile-status" style="color:{bright_color}">{bright_status}</div>
                        <div class="dr-tile-desc">{bright_desc}</div>
                    </div>
                    <div class="dr-tile">
                        <div class="dr-tile-label">FIELD OF VIEW</div>
                        <div class="dr-tile-value">{fov_display}</div>
                        <div class="dr-tile-status" style="color:{fov_color}">{fov_status}</div>
                        <div class="dr-tile-desc">{fov_desc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if quality_passed:
                st.markdown(
                    f"""
                    <div class="dr-verdict" style="background:{COLORS['calm_bg']};color:{COLORS['calm']}">
                        {icon('check', 18, COLORS['calm'])} Acceptable for screening
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="dr-verdict" style="background:{COLORS['urgent_bg']};color:{COLORS['urgent']}">
                        {icon('alert', 18, COLORS['urgent'])} Retake required &mdash; {reason}
                    </div>
                    <div class="dr-muted" style="margin-top:0.6rem;">
                        <b>AI screening was not run</b> because this image did not meet the minimum
                        quality bar above. Please recapture: center the retina, hold focus, and
                        avoid glare or uneven lighting, then upload again.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# 3. AI SCREENING RESULT
# ----------------------------------------------------------------------
if quality_passed:
    grade = result["grade"]
    sev = SEVERITY.get(grade, {"name": "Unknown", "tier": "monitor", "tier_label": "Review"})
    colors = tier_colors(sev["tier"])
    referable = result.get("referable")

    ref_colors = tier_colors("urgent") if referable else tier_colors("calm")
    ref_text = "Referable" if referable else "Not referable"
    referral_line = (
        "Ophthalmology referral recommended" if referable
        else "No referral indicated — routine follow-up"
    )

    st.markdown(
        f"""
        <div class="dr-hero" style="--tier-color:{colors['fg']}">
            <div class="dr-hero-top">
                <div>
                    <div class="dr-hero-grade">AI SCREENING RESULT &middot; GRADE {grade}</div>
                    <div class="dr-hero-name">{sev['name']}</div>
                    <div class="dr-muted" style="margin-top:0.15rem; font-size:0.78rem;">
                        5-class ICDR scale: 0 (No DR) &ndash; 4 (Proliferative DR)
                    </div>
                    <div style="margin-top:0.7rem; display:flex; gap:0.5rem; flex-wrap:wrap;">
                        <span class="dr-pill" style="background:{colors['bg']};color:{colors['fg']}">{sev['tier_label']}</span>
                        <span class="dr-pill" style="background:{ref_colors['bg']};color:{ref_colors['fg']}">
                            {icon('alert' if referable else 'check', 14, ref_colors['fg'])} {ref_text}
                        </span>
                    </div>
                </div>
                <div class="dr-confidence">
                    <div class="dr-confidence-num">{result['confidence']:.0f}%</div>
                    <div class="dr-confidence-label">Model probability</div>
                    <div class="dr-muted" style="font-size:0.7rem; margin-top:0.15rem;">not diagnostic certainty</div>
                </div>
            </div>
            <div class="dr-verdict" style="background:{ref_colors['bg']};color:{ref_colors['fg']};margin-top:1rem;">
                {icon('alert' if referable else 'check', 18, ref_colors['fg'])} {referral_line}
                <span class="dr-muted" style="font-weight:400;">&mdash; AI-assisted screening recommendation, not an autonomous diagnosis</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# 4. EXPLAINABILITY
# ----------------------------------------------------------------------
if quality_passed:
    with st.container():
        st.markdown('<div class="dr-card">', unsafe_allow_html=True)
        st.markdown(card_title("eye", "Why the AI reached this result"), unsafe_allow_html=True)
        st.markdown(
            '<div class="dr-muted" style="margin-top:-0.4rem;margin-bottom:0.2rem; font-weight:600;">'
            "Original fundus &rarr; model prediction &rarr; Grad-CAM explanation &rarr; human review"
            "</div>"
            '<div class="dr-muted" style="margin-bottom:0.9rem;">'
            "Highlighted regions indicate areas that contributed most strongly to the model's "
            "prediction. This is not lesion detection or segmentation."
            "</div>",
            unsafe_allow_html=True,
        )

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(st.session_state.uploaded_image_bytes, caption="Original fundus image", width="stretch")
        with img_col2:
            heatmap_image = decode_base64_image(result["heatmap_base64"])
            st.image(heatmap_image, caption="Grad-CAM explanation", width="stretch")

        candidate_regions = result.get("candidate_regions") or []
        if candidate_regions:
            st.markdown(
                f"**{len(candidate_regions)} candidate attention region(s) detected** &mdash; "
                f"largest covers {candidate_regions[0]['area_pct_of_image']}% of the image.",
            )
        st.markdown(
            f"""
            <div class="dr-disclaimer">
                {icon('info', 15, COLORS['muted'])}
                {result.get('candidate_regions_disclaimer',
                    'Candidate regions are NOT clinically confirmed lesions and have not been '
                    'validated against expert lesion annotations.')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.page_link("views/review.py", label="Continue to Doctor Review →", icon="\U0001FA7A")
