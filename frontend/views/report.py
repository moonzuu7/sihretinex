"""
views/report.py
----------------
Shows the class-probability breakdown and lets a reviewer download the
generated PDF for whichever patient is currently selected (shared with
views/review.py via st.session_state.review_selected_report_id).
"""

import streamlit as st
import requests

from common import (
    COLORS, SEVERITY, icon, card_title, BACKEND_URL,
    call_queue_api, call_context_api,
)

st.markdown(card_title("file", "Screening report"), unsafe_allow_html=True)

queue = call_queue_api()
if not queue:
    st.info("No screened patients found yet. Screen a patient on the **Screen Patient** page first.", icon="ℹ️")
    st.stop()

by_id = {e["report_id"]: e for e in queue}
options = [e["report_id"] for e in queue]
default_id = st.session_state.get("review_selected_report_id") or options[0]
default_index = options.index(default_id) if default_id in options else 0


def _format_option(rid: str) -> str:
    e = by_id[rid]
    return f"{e['patient_name'] or 'Unnamed patient'} ({e['patient_id'] or 'no ID'}) — {e['grade_label']} — {rid}"


selected_id = st.selectbox("Select a report", options=options, index=default_index, format_func=_format_option)
st.session_state.review_selected_report_id = selected_id

ctx = call_context_api(selected_id)
if ctx is None:
    st.error("Could not load that report from the backend.")
    st.stop()

grade = ctx["grade"]
sev = SEVERITY.get(grade, {"name": ctx["grade_label"]})
review = ctx.get("review")
fov_pct = ctx.get("fov_coverage")
fov_display = f"{fov_pct * 100:.0f}%" if fov_pct is not None else "n/a"
referral_line = (
    "Ophthalmology referral recommended" if ctx.get("referable")
    else "No referral indicated — routine follow-up"
)
probs_line = " &middot; ".join(f"{label} {score:.1f}%" for label, score in ctx["all_scores"].items())

with st.container():
    st.markdown('<div class="dr-card">', unsafe_allow_html=True)
    st.markdown(card_title("activity", "Class probabilities"), unsafe_allow_html=True)
    bars_html = ""
    for label, score in ctx["all_scores"].items():
        grade_idx = next((g for g, s in SEVERITY.items() if s["name"] == label), None)
        tier = SEVERITY.get(grade_idx, {"tier": "monitor"})["tier"]
        bar_color = COLORS[tier]
        width = max(float(score), 1.5)
        bars_html += f"""
        <div class="dr-prob-row">
            <div class="dr-prob-label">{label}</div>
            <div class="dr-prob-track"><div class="dr-prob-fill" style="width:{width}%;background:{bar_color};"></div></div>
            <div class="dr-prob-value">{score:.1f}%</div>
        </div>
        """
    st.markdown(bars_html, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="dr-card">', unsafe_allow_html=True)

    if review:
        final_sev = SEVERITY.get(review["review_grade"], {"name": "Unknown"})
        review_line = (
            f"Grade {review['review_grade']} &middot; {final_sev['name']} "
            f"({'overridden' if review['review_decision'] == 'overridden' else 'confirmed'} by {review.get('doctor_name', 'reviewer')})"
        )
        if review.get("review_comment"):
            review_line += f'<br/><span style="font-size:0.82rem;">Reviewer note: {review["review_comment"]}</span>'
    else:
        review_line = "Not yet reviewed"

    st.markdown(
        f"""
        <div style="color:{COLORS['text']}; font-size:0.88rem; line-height:1.85;">
            <b>Screening ID:</b> {selected_id} &middot; <b>Screened:</b> {ctx.get('screened_at') or 'unknown'}<br/>
            <b>Patient:</b> {ctx.get('patient_name') or 'N/A'} &middot; <b>Patient ID:</b> {ctx.get('patient_id') or 'N/A'}<br/>
            <b>Image quality:</b> focus {ctx.get('blur_score', 'n/a')}, brightness {ctx.get('brightness_score', 'n/a')}, field of view {fov_display}<br/>
            <b>AI result:</b> Grade {grade} &middot; {sev['name']} &middot; {ctx['confidence']:.0f}% model probability<br/>
            <b>Class probabilities:</b> {probs_line}<br/>
            <b>Screening recommendation:</b> {referral_line} (AI-assisted, not an autonomous diagnosis)<br/>
            <b>Reviewer decision:</b> {review_line}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="dr-disclaimer" style="margin-top:0.9rem;">
            {icon('info', 15, COLORS['muted'])}
            This is an AI-assisted screening summary, not a clinical diagnosis. Grade,
            probability, and Grad-CAM regions are model outputs and have not been
            independently clinically validated; final clinical decisions rest with the
            reviewing clinician.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div style="margin-top:1rem;"></div>', unsafe_allow_html=True)
    pdf_url = f"{BACKEND_URL}{ctx['report_pdf_url']}"
    try:
        pdf_response = requests.get(pdf_url, timeout=30)
        pdf_response.raise_for_status()
        st.download_button(
            label="Download report (PDF)",
            data=pdf_response.content,
            file_name=f"DR_Screening_Report_{selected_id}.pdf",
            mime="application/pdf",
            type="primary",
        )
    except requests.exceptions.RequestException as e:
        st.warning(f"Report is ready on the server but couldn't be fetched for download: {e}")
    st.markdown("</div>", unsafe_allow_html=True)
