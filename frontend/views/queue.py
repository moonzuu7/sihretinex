"""
views/queue.py
---------------
"Screening & Triage Queue": every patient this backend has actually
screened, real data pulled from GET /api/v1/queue (which reads the
*_context.json files main.py writes at screening time) -- not a
simulated or placeholder list.
"""

import streamlit as st

from common import COLORS, SEVERITY, tier_colors, icon, card_title, call_queue_api

st.markdown(card_title("list", "Screening & triage queue"), unsafe_allow_html=True)
st.markdown(
    '<div class="dr-muted" style="margin-top:-0.6rem;margin-bottom:1rem;">'
    "Every patient screened by this system, most recent first. Real records "
    "from the backend &mdash; not a simulated list."
    "</div>",
    unsafe_allow_html=True,
)

queue = call_queue_api()

if not queue:
    st.info("No patients screened yet. Use the **Screen Patient** page to get started.", icon="ℹ️")
    st.stop()

n_total = len(queue)
n_referable = sum(1 for e in queue if e.get("referable"))
n_urgent = sum(1 for e in queue if e.get("urgent_referral"))
n_pending = sum(1 for e in queue if not e.get("reviewed"))

st.markdown(
    f"""
    <div class="dr-kpi-grid">
        <div class="dr-kpi"><div class="dr-kpi-value">{n_total}</div><div class="dr-kpi-label">TOTAL SCREENED</div></div>
        <div class="dr-kpi"><div class="dr-kpi-value">{n_referable}</div><div class="dr-kpi-label">REFERABLE (GRADE 2+)</div></div>
        <div class="dr-kpi"><div class="dr-kpi-value">{n_urgent}</div><div class="dr-kpi-label">FLAGGED URGENT</div></div>
        <div class="dr-kpi"><div class="dr-kpi-value">{n_pending}</div><div class="dr-kpi-label">PENDING REVIEW</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

filter_choice = st.radio(
    "Filter",
    options=["All", "Pending review", "Referable only", "Urgent only"],
    horizontal=True,
    label_visibility="collapsed",
)
if filter_choice == "Pending review":
    visible = [e for e in queue if not e.get("reviewed")]
elif filter_choice == "Referable only":
    visible = [e for e in queue if e.get("referable")]
elif filter_choice == "Urgent only":
    visible = [e for e in queue if e.get("urgent_referral")]
else:
    visible = queue

st.markdown(f'<div class="dr-muted" style="margin:0.6rem 0;">{len(visible)} of {n_total} shown</div>', unsafe_allow_html=True)

for entry in visible:
    grade = entry.get("grade")
    sev = SEVERITY.get(grade, {"name": entry.get("grade_label", "Unknown"), "tier": "monitor", "tier_label": "Review"})
    colors = tier_colors(sev["tier"])
    status_text = "Reviewed" if entry.get("reviewed") else "Pending review"
    status_color = COLORS["calm"] if entry.get("reviewed") else COLORS["monitor"]
    urgent_badge = (
        f'<span class="dr-pill" style="background:{COLORS["urgent_bg"]};color:{COLORS["urgent"]};font-size:0.72rem;padding:0.2rem 0.6rem;">'
        f'{icon("alert", 12, COLORS["urgent"])} Urgent referral</span>'
        if entry.get("urgent_referral") else ""
    )

    cols = st.columns([3, 2, 2, 2, 1.4])
    with cols[0]:
        st.markdown(
            f"<b>{entry.get('patient_name') or 'Unnamed patient'}</b><br/>"
            f"<span class='dr-muted' style='font-size:0.78rem;'>ID: {entry.get('patient_id') or 'N/A'} &middot; {entry.get('report_id')}</span>",
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            f'<span class="dr-pill" style="background:{colors["bg"]};color:{colors["fg"]};font-size:0.78rem;">{sev["name"]}</span>',
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(f"<span class='dr-muted' style='font-size:0.82rem;'>{entry.get('screened_at') or 'unknown time'}</span>", unsafe_allow_html=True)
    with cols[3]:
        st.markdown(
            f"<span style='color:{status_color};font-weight:600;font-size:0.85rem;'>{status_text}</span> {urgent_badge}",
            unsafe_allow_html=True,
        )
    with cols[4]:
        if st.button("Review", key=f"review_btn_{entry['report_id']}"):
            st.session_state.review_selected_report_id = entry["report_id"]
            st.switch_page("views/review.py")
    st.markdown('<hr style="margin:0.4rem 0;border-color:#E1E8E9;">', unsafe_allow_html=True)
