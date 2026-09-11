"""
views/dashboard.py
-------------------
Home page: a snapshot of real screening activity (from the backend's
queue) plus the simulated capacity model, with quick links into the
rest of the app. Every number here is either read from an actual past
screening or explicitly labeled as coming from the MATLAB/Octave
simulation -- nothing on this page is invented for effect.
"""

import streamlit as st

from common import COLORS, icon, card_title, call_queue_api, load_capacity_metrics

st.markdown(card_title("home", "PHC screening dashboard"), unsafe_allow_html=True)
st.markdown(
    '<div class="dr-muted" style="margin-top:-0.6rem;margin-bottom:1.2rem;">'
    "Operational snapshot for Primary Health Center staff and reviewing physicians."
    "</div>",
    unsafe_allow_html=True,
)

queue = call_queue_api()
capacity = load_capacity_metrics()

n_total = len(queue)
n_pending = sum(1 for e in queue if not e.get("reviewed"))
n_urgent = sum(1 for e in queue if e.get("urgent_referral"))

with st.container(border=True):
    st.markdown(card_title("activity", "PHC screening activity (real)"), unsafe_allow_html=True)
    if n_total == 0:
        st.markdown('<div class="dr-muted">No patients screened yet on this backend.</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f"""
            <div class="dr-kpi-grid">
                <div class="dr-kpi"><div class="dr-kpi-value">{n_total}</div><div class="dr-kpi-label">PATIENTS SCREENED</div></div>
                <div class="dr-kpi"><div class="dr-kpi-value">{n_pending}</div><div class="dr-kpi-label">PENDING DOCTOR REVIEW</div></div>
                <div class="dr-kpi"><div class="dr-kpi-value">{n_urgent}</div><div class="dr-kpi-label">FLAGGED URGENT</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with st.container(border=True):
    st.markdown(card_title("chart", "Simulated capacity model"), unsafe_allow_html=True)
    st.markdown(
        '<div class="dr-muted" style="margin-top:-0.4rem;margin-bottom:0.6rem;">'
        "From matlab_sim/triage_capacity_sim() &mdash; a modeled camp day, "
        "not a live measurement."
        "</div>",
        unsafe_allow_html=True,
    )
    if capacity is None:
        st.markdown('<div class="dr-muted">Not yet run &mdash; see the Capacity Model page.</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f"""
            <div class="dr-kpi-grid">
                <div class="dr-kpi"><div class="dr-kpi-value">{capacity['throughput_per_hour']:.1f}/hr</div><div class="dr-kpi-label">SCREENING THROUGHPUT</div></div>
                <div class="dr-kpi"><div class="dr-kpi-value">{capacity['num_doctors']}</div><div class="dr-kpi-label">DOCTORS STAFFED</div></div>
                <div class="dr-kpi"><div class="dr-kpi-value">{capacity['urgent_pct']:.1f}%</div><div class="dr-kpi-label">SIMULATED REFERRAL RATE</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='margin-top:0.4rem;'></div>", unsafe_allow_html=True)
st.markdown(card_title("upload", "Quick actions"), unsafe_allow_html=True)
qa1, qa2, qa3, qa4 = st.columns(4)
with qa1:
    st.page_link("views/screen.py", label="Screen Patient", icon="\U0001FA7A")
with qa2:
    st.page_link("views/queue.py", label="Triage Queue", icon="\U0001F4CB")
with qa3:
    st.page_link("views/review.py", label="Doctor Review", icon="\U0001FA7A")
with qa4:
    st.page_link("views/analytics.py", label="Capacity Model", icon="\U0001F4C8")
