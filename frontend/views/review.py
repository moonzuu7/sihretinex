"""
views/review.py
----------------
"Doctor Review" page: a reviewing clinician opens ANY past patient
(not only the one active in their own browser session -- a real PHC
workflow has the health worker screening and the doctor reviewing at
different times, possibly different devices) and signs off on the
official grade.

Source of truth for "has this been reviewed" is the server's persisted
context (GET /api/v1/report/{id}/context), never local session state --
so re-opening a signed-off patient always shows the real recorded
review, even in a fresh browser session.
"""

import streamlit as st

from common import (
    COLORS, SEVERITY, tier_colors, icon, card_title,
    call_review_api, call_queue_api, call_context_api, fetch_report_image_bytes,
    REVIEW_GRADE_LABELS, CLINICAL_FINDINGS_OPTIONS,
)

st.markdown(card_title("review", "Doctor clinical review & sign-off"), unsafe_allow_html=True)
st.markdown(
    '<div class="dr-muted" style="margin-top:-0.6rem;margin-bottom:1rem;">'
    "This report is not final until a named clinician reviews it here. "
    "The AI result is a screening aid only &mdash; it does not sign off on itself."
    "</div>",
    unsafe_allow_html=True,
)

queue = call_queue_api()
if not queue:
    st.info(
        "No screened patients found yet. Screen a patient on the "
        "**Screen Patient** page first, or check that the backend is running.",
        icon="ℹ️",
    )
    st.stop()

# ----------------------------------------------------------------------
# Patient picker -- defaults to whatever was just screened this session,
# else the most recent entry in the real queue.
# ----------------------------------------------------------------------
options = [e["report_id"] for e in queue]
by_id = {e["report_id"]: e for e in queue}


def _format_option(rid: str) -> str:
    e = by_id[rid]
    name = e["patient_name"] or "Unnamed patient"
    status = "reviewed" if e["reviewed"] else "pending review"
    return f"{name} ({e['patient_id'] or 'no ID'}) — {e['grade_label']} — {status} — {rid}"


default_id = st.session_state.get("review_selected_report_id") or options[0]
default_index = options.index(default_id) if default_id in options else 0

selected_id = st.selectbox(
    "Select a patient to review",
    options=options,
    index=default_index,
    format_func=_format_option,
)
st.session_state.review_selected_report_id = selected_id

ctx = call_context_api(selected_id)
if ctx is None:
    st.error("Could not load that patient's record from the backend.")
    st.stop()

original_bytes = fetch_report_image_bytes(selected_id, "original")
heatmap_bytes = fetch_report_image_bytes(selected_id, "heatmap")

grade = ctx["grade"]
sev = SEVERITY.get(grade, {"name": ctx["grade_label"], "tier": "monitor"})
fov_pct = ctx.get("fov_coverage")
fov_display = f"{fov_pct * 100:.0f}%" if fov_pct is not None else "n/a"
existing_review = ctx.get("review")

with st.container(border=True):
    img_col, form_col = st.columns([1, 1])

    with img_col:
        st.markdown('<div class="dr-tile-label" style="margin-bottom:0.3rem;">RETINAL FUNDUS IMAGE</div>', unsafe_allow_html=True)
        if original_bytes:
            st.image(original_bytes, width="stretch")
        else:
            st.warning("Original image not available for this report.")
        st.markdown('<div class="dr-tile-label" style="margin:0.7rem 0 0.3rem;">GRAD-CAM HEATMAP</div>', unsafe_allow_html=True)
        if heatmap_bytes:
            st.image(heatmap_bytes, width="stretch")
        else:
            st.warning("Heatmap not available for this report.")
        st.markdown(
            f"""
            <div class="dr-muted" style="font-size:0.82rem;margin-top:0.6rem;line-height:1.7;">
                <b>Patient:</b> {ctx.get('patient_name') or 'N/A'} &middot; <b>ID:</b> {ctx.get('patient_id') or 'N/A'}<br/>
                <b>AI recommendation:</b> Grade {grade} &middot; {sev['name']}<br/>
                <b>Model probability:</b> {ctx['confidence']:.0f}% (not diagnostic certainty)<br/>
                <b>Image quality:</b> focus {ctx.get('blur_score', 'n/a')}, brightness {ctx.get('brightness_score', 'n/a')}, {fov_display} field of view<br/>
                <b>Screened:</b> {ctx.get('screened_at') or 'unknown time'}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with form_col:
        if existing_review is not None:
            # Server-recorded review is the source of truth -- shown as-is,
            # never reconstructed from local session state.
            final_sev = SEVERITY.get(existing_review["review_grade"], {"tier": "monitor"})
            final_colors = tier_colors(final_sev["tier"])
            st.markdown(
                f"""
                <div class="dr-verdict" style="background:{final_colors['bg']};color:{final_colors['fg']};">
                    {icon('check', 18, final_colors['fg'])}
                    Report signed off and locked &mdash; {REVIEW_GRADE_LABELS.get(existing_review['review_grade'], 'Unknown grade')}
                </div>
                """,
                unsafe_allow_html=True,
            )
            summary = {
                "official_grade": f"{existing_review['review_grade']} - {REVIEW_GRADE_LABELS.get(existing_review['review_grade'])}",
                "ai_grade_matched": existing_review["review_decision"] == "confirmed",
                "urgent_referral": existing_review.get("urgent_referral", False),
                "clinical_findings": existing_review.get("clinical_findings") or ["None recorded"],
                "observations": existing_review.get("review_comment") or "(none)",
                "signed_off_by": existing_review.get("doctor_name"),
                "reviewed_at": existing_review.get("reviewed_at"),
            }
            st.json(summary, expanded=True)
        else:
            grade_options = [-1, 0, 1, 2, 3, 4]
            selected_grade = st.selectbox(
                "Official DR Severity Grade",
                options=grade_options,
                format_func=lambda g: REVIEW_GRADE_LABELS[g],
                index=0,
                key=f"review_grade_select_{selected_id}",
            )
            urgent_referral = st.checkbox(
                "Flag for Urgent Specialist Referral",
                key=f"review_urgent_checkbox_{selected_id}",
            )
            findings = st.multiselect(
                "Observed Clinical Findings",
                options=CLINICAL_FINDINGS_OPTIONS,
                key=f"review_findings_select_{selected_id}",
            )
            observations = st.text_area(
                "Doctor's Observations & Recommendations",
                key=f"review_observations_input_{selected_id}",
            )
            doctor_name = st.text_input(
                "Doctor Name / Medical License Number",
                key=f"review_doctor_name_input_{selected_id}",
                placeholder="e.g. Dr. A. Sharma, MCI-123456",
            )

            if st.button("Approve & Sign-Off Report", type="primary"):
                errors = []
                if selected_grade == -1:
                    errors.append("Select an official DR severity grade.")
                if not doctor_name.strip():
                    errors.append("Enter the reviewing doctor's name / medical license number.")

                if errors:
                    for e in errors:
                        st.error(e)
                else:
                    decision_value = "confirmed" if selected_grade == grade else "overridden"
                    try:
                        call_review_api(
                            selected_id, decision_value, selected_grade, observations,
                            doctor_name.strip(), urgent_referral, findings,
                        )
                        st.success("Report signed off and written to the PDF.")
                    except Exception as e:
                        st.warning(f"Signed off, but the PDF could not be updated on the server: {e}")
                    st.rerun()

st.page_link("views/report.py", label="View report & download PDF →", icon="\U0001F4C4")
