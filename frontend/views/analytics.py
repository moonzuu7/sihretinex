"""
views/analytics.py
-------------------
Capacity-model analytics: the full-page version of the sidebar summary,
plus the doctor-staffing comparison chart. All numbers come straight
from matlab_sim/results.json and matlab_sim/doctor_scenarios_comparison.json
(see matlab_sim/triage_capacity_sim.m and compare_doctor_scenarios.m) --
nothing here is computed or simulated by the frontend itself.
"""

import pandas as pd
import streamlit as st

from common import COLORS, card_title, load_capacity_metrics, load_doctor_scenarios

st.markdown(card_title("chart", "Capacity model"), unsafe_allow_html=True)
st.markdown(
    '<div class="dr-muted" style="margin-top:-0.6rem;margin-bottom:1rem;">'
    "Output of the MATLAB/Octave rural screening-camp simulation "
    "(<code>matlab_sim/</code>) &mdash; a modeled camp day, not a live "
    "measurement of this session's traffic."
    "</div>",
    unsafe_allow_html=True,
)

metrics = load_capacity_metrics()

if metrics is None:
    st.info(
        "No simulation output found. Run `triage_capacity_sim()` in `matlab_sim/` "
        "(see `matlab_sim/README.md`) to populate this page.",
        icon="ℹ️",
    )
else:
    st.markdown(
        f"""
        <div class="dr-kpi-grid">
            <div class="dr-kpi"><div class="dr-kpi-value">{metrics['throughput_per_hour']:.1f}</div><div class="dr-kpi-label">THROUGHPUT / HOUR</div></div>
            <div class="dr-kpi"><div class="dr-kpi-value">{metrics['mean_screening_wait_min']:.1f} min</div><div class="dr-kpi-label">MEAN SCREENING WAIT</div></div>
            <div class="dr-kpi"><div class="dr-kpi-value">{metrics['urgent_pct']:.1f}%</div><div class="dr-kpi-label">REFERRED FOR REVIEW</div></div>
            <div class="dr-kpi"><div class="dr-kpi-value">{metrics['num_doctors']}</div><div class="dr-kpi-label">DOCTORS STAFFED (SIM)</div></div>
            <div class="dr-kpi"><div class="dr-kpi-value">{metrics['processed_within_day_pct']:.1f}%</div><div class="dr-kpi-label">PROCESSED WITHIN DAY</div></div>
            <div class="dr-kpi"><div class="dr-kpi-value">{metrics['review_backlog_beyond_sim']}</div><div class="dr-kpi-label">REVIEW BACKLOG</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Simulated {metrics['total_patients']} patients over {metrics['sim_hours']:.0f}h. "
        f"See matlab_sim/README.md for the full parameter list (each labeled MEASURED or ASSUMED)."
    )

st.markdown("---")
st.markdown(card_title("activity", "Doctor-staffing comparison"), unsafe_allow_html=True)

scenarios = load_doctor_scenarios()
if scenarios is None:
    st.info(
        "No staffing comparison found. Run `compare_doctor_scenarios()` in "
        "`matlab_sim/` to populate this chart.",
        icon="ℹ️",
    )
else:
    doctor_counts = scenarios["doctor_counts"]
    st.markdown(
        '<div class="dr-muted" style="margin-bottom:0.6rem;">'
        "Mean doctor-review wait as staffing changes, under two simulated case-mixes. "
        "The baseline shows staffing barely matters at this camp's default patient "
        "volume; the busy-day scenario (higher referral rate, longer reviews) shows "
        "where it does."
        "</div>",
        unsafe_allow_html=True,
    )
    chart_df = pd.DataFrame({
        "Doctors staffed": doctor_counts,
        "Baseline scenario": scenarios["baseline"]["mean_review_wait_min"],
        "Busy-day scenario": scenarios["busy"]["mean_review_wait_min"],
    }).set_index("Doctors staffed")
    st.line_chart(chart_df, color=[COLORS["accent"], COLORS["urgent"]])

    b, u = scenarios["baseline"], scenarios["busy"]
    st.markdown(
        f"""
        <div class="dr-muted" style="font-size:0.82rem;">
            Baseline: {b['referral_pct']:.1f}% referral rate, {b['total_patients']} patients &mdash;
            wait stays ~0 min regardless of staffing (not review-capacity bound).<br/>
            Busy day: {u['referral_pct']:.1f}% referral rate, {u['total_patients']} patients &mdash;
            wait drops from {u['mean_review_wait_min'][0]:.1f} min (1 doctor) to
            {u['mean_review_wait_min'][-1]:.1f} min ({doctor_counts[-1]} doctors).
        </div>
        """,
        unsafe_allow_html=True,
    )
