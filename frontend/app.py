"""
app.py
-------
Entry point / navigation shell for the DR-Explain dashboard.

Multi-page structure:
    views/dashboard.py  - Home: real activity snapshot + simulated capacity summary
    views/screen.py      - Screen Patient: upload -> quality gate -> AI result -> explainability
    views/queue.py       - Screening & Triage Queue: every real past screening
    views/review.py      - Doctor Review & Sign-Off: clinician reviews any patient by id
    views/report.py      - Screening Report: class probabilities + PDF download
    views/analytics.py   - Capacity Model: matlab_sim/ output, full page

Page-shared code (design tokens, CSS, icons, API calls, session state)
lives in common.py so it isn't duplicated per page. Backend API contract
is unchanged -- see common.py's call_*() functions for the exact
requests and the fields each response is expected to carry.
"""

import streamlit as st

from common import COLORS, inject_global_css, render_header, init_session_state, load_capacity_metrics

st.set_page_config(page_title="DR-Explain", page_icon="\U0001FA7A", layout="wide")

inject_global_css()
init_session_state()
render_header()

pages = {
    "Overview": [
        st.Page("views/dashboard.py", title="Dashboard", icon="\U0001F3E5", default=True),
        st.Page("views/queue.py", title="Triage Queue", icon="\U0001F4CB"),
        st.Page("views/analytics.py", title="Capacity Model", icon="\U0001F4C8"),
    ],
    "Patient workflow": [
        st.Page("views/screen.py", title="Screen Patient", icon="\U0001F4F7"),
        st.Page("views/review.py", title="Doctor Review", icon="\U0001FA7A"),
        st.Page("views/report.py", title="Screening Report", icon="\U0001F4C4"),
    ],
}
pg = st.navigation(pages)

# ----------------------------------------------------------------------
# Sidebar: rural camp capacity model (visible on every page, below the
# navigation links st.navigation renders automatically above this).
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.markdown(
        f'<div style="font-size:0.78rem;font-weight:600;color:{COLORS["muted"]};margin-bottom:0.4rem;">CAPACITY MODEL</div>',
        unsafe_allow_html=True,
    )
    capacity_metrics = load_capacity_metrics()
    if capacity_metrics is None:
        st.caption("No simulation output found. See the Capacity Model page.")
    else:
        st.metric("Doctors staffed", capacity_metrics["num_doctors"])
        st.metric("Throughput", f"{capacity_metrics['throughput_per_hour']:.1f} patients/hr")
        st.metric("Mean screening wait", f"{capacity_metrics['mean_screening_wait_min']:.1f} min")
        st.metric("Referred for review", f"{capacity_metrics['urgent_pct']:.1f}%")
        st.caption(
            f"Simulated {capacity_metrics['total_patients']} patients over "
            f"{capacity_metrics['sim_hours']:.0f}h. Not a live measurement."
        )

pg.run()
