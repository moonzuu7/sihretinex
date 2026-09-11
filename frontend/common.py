"""
common.py
---------
Shared design tokens, styling, icons, and API helpers for every page of
the DR-Explain dashboard. Extracted from what was a single app.py so
the multi-page app (see app.py + views/) has one source of truth for
colors, CSS, and backend calls instead of duplicating them per page.

Nothing in this file talks to the model directly -- every number and
image ultimately comes from the FastAPI backend (see backend/main.py).
"""

import base64
import io
import json
import os

import requests
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------
# Backend connection settings (unchanged endpoints)
# ----------------------------------------------------------------------
BACKEND_URL = "http://localhost:8000"  # change this when deploying
SCREEN_ENDPOINT = f"{BACKEND_URL}/api/v1/screen"

CAPACITY_RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "matlab_sim", "results.json"
)
DOCTOR_SCENARIOS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "matlab_sim", "doctor_scenarios_comparison.json"
)


def load_capacity_metrics() -> dict | None:
    """
    Reads the real output of matlab_sim/triage_capacity_sim() (a MEASURED
    simulation run, not a placeholder). Returns None if it hasn't been
    run yet -- callers must show an honest "not available" state rather
    than substituting invented numbers.
    """
    try:
        with open(CAPACITY_RESULTS_PATH, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def load_doctor_scenarios() -> dict | None:
    """Real output of matlab_sim/compare_doctor_scenarios(), or None if it hasn't been run."""
    try:
        with open(DOCTOR_SCENARIOS_PATH, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


# ----------------------------------------------------------------------
# Design tokens
# ----------------------------------------------------------------------
COLORS = {
    "bg": "#F7FAFA",
    "surface": "#FFFFFF",
    "border": "#E1E8E9",
    "text": "#12242B",
    "muted": "#5B6E74",
    "primary": "#0E7C86",
    "primary_light": "#EAF5F4",
    "accent": "#4FB6AE",
    "calm": "#1E9E6B",
    "calm_bg": "#EAF7F1",
    "monitor": "#C98A1A",
    "monitor_bg": "#FBF3E4",
    "urgent": "#C6493D",
    "urgent_bg": "#FBEDEB",
}

# Grade 0-4 -> a restrained 3-tier clinical status (color carries meaning,
# not decoration): 0-1 routine, 2 monitor, 3-4 refer. Matches the
# referable-DR boundary from the backend (grade >= 2), not an arbitrary
# 5-color rainbow.
SEVERITY = {
    0: {"name": "No DR", "tier": "calm", "tier_label": "Routine"},
    1: {"name": "Mild", "tier": "calm", "tier_label": "Routine"},
    2: {"name": "Moderate", "tier": "monitor", "tier_label": "Monitor"},
    3: {"name": "Severe", "tier": "urgent", "tier_label": "Refer"},
    4: {"name": "Proliferative DR", "tier": "urgent", "tier_label": "Refer"},
}

# Official grade options for clinician sign-off. Labels are the fuller
# clinical wording a reviewing doctor expects; the underlying int (0-4)
# is the same value used everywhere else (SEVERITY, backend DR_CLASSES)
# -- only the display text differs, never the semantics.
REVIEW_GRADE_LABELS = {
    -1: "Select grade...",
    0: "No DR Detected",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR (PDR)",
}
CLINICAL_FINDINGS_OPTIONS = [
    "Microaneurysms", "Hard Exudates", "Hemorrhages",
    "Cotton Wool Spots", "Neovascularization", "None",
]


def tier_colors(tier: str) -> dict:
    return {"fg": COLORS[tier], "bg": COLORS[f"{tier}_bg"]}


# ----------------------------------------------------------------------
# Global CSS -- injected once by app.py, before any page renders
# ----------------------------------------------------------------------
def inject_global_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
            color: {COLORS['text']};
        }}
        h1, h2, h3, h4, .dr-brand {{
            font-family: 'Space Grotesk', sans-serif;
        }}
        .stApp {{
            background: {COLORS['bg']};
        }}
        /* Safety net: force dark text on Streamlit's own text-rendering
        containers (plain st.markdown/st.write, widget labels) in case a
        viewer's Streamlit still resolves a dark-theme text color despite
        config.toml -- without this, text here can render near-invisible
        against this app's light backgrounds. */
        [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
        [data-testid="stWidgetLabel"] p, .stRadio label p, .stSelectbox label p {{
            color: {COLORS['text']} !important;
        }}
        .block-container {{
            max-width: 1080px;
            /* Streamlit renders its own fixed toolbar (hamburger menu, Deploy
            button) above the page; padding must clear its height or that bar
            overlaps and clips the top of the page (e.g. the brand header). */
            padding-top: 4rem;
            padding-bottom: 3rem;
        }}
        header[data-testid="stHeader"] {{
            background: {COLORS['bg']};
        }}

        /* ---- Header ---- */
        .dr-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 1.1rem;
            margin-bottom: 1.4rem;
            border-bottom: 1px solid {COLORS['border']};
        }}
        .dr-brand {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }}
        .dr-brand-name {{
            font-size: 1.5rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: {COLORS['text']};
        }}
        .dr-brand-sub {{
            color: {COLORS['muted']};
            font-size: 0.85rem;
            margin-top: -0.2rem;
        }}
        .dr-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: {COLORS['primary_light']};
            color: {COLORS['primary']};
            border-radius: 999px;
            padding: 0.4rem 0.85rem;
            font-size: 0.82rem;
            font-weight: 600;
            white-space: nowrap;
        }}
        .dr-status-dot {{
            width: 7px; height: 7px; border-radius: 50%;
            background: {COLORS['primary']};
        }}

        /* ---- Step rail ---- */
        .dr-rail {{
            display: flex;
            gap: 0.4rem;
            margin-bottom: 1.6rem;
            flex-wrap: wrap;
        }}
        .dr-step {{
            display: flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.35rem 0.7rem 0.35rem 0.5rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: transparent;
            color: {COLORS['muted']};
        }}
        .dr-step-num {{
            width: 18px; height: 18px;
            border-radius: 50%;
            display: flex; align-items: center; justify-content: center;
            font-size: 0.68rem;
            background: {COLORS['border']};
            color: {COLORS['muted']};
        }}
        .dr-step.active {{ background: {COLORS['primary_light']}; color: {COLORS['primary']}; }}
        .dr-step.active .dr-step-num {{ background: {COLORS['primary']}; color: white; }}
        .dr-step.done {{ color: {COLORS['text']}; }}
        .dr-step.done .dr-step-num {{ background: {COLORS['calm']}; color: white; }}

        /* ---- Cards ---- */
        .dr-card {{
            background: {COLORS['surface']};
            border: 1px solid {COLORS['border']};
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.2rem;
        }}
        .dr-card-title {{
            display: flex; align-items: center; gap: 0.5rem;
            font-size: 1.02rem;
            font-weight: 600;
            margin-bottom: 0.9rem;
            color: {COLORS['text']};
        }}
        .dr-card-title svg {{ color: {COLORS['primary']}; flex-shrink: 0; }}
        .dr-muted {{ color: {COLORS['muted']}; font-size: 0.88rem; }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 16px !important;
            border-color: {COLORS['border']} !important;
        }}

        /* ---- Quality tiles ---- */
        .dr-quality-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.8rem;
            margin-bottom: 0.9rem;
        }}
        .dr-tile {{
            border: 1px solid {COLORS['border']};
            border-radius: 12px;
            padding: 0.8rem 1rem;
        }}
        .dr-tile-label {{
            font-size: 0.75rem;
            color: {COLORS['muted']};
            font-weight: 600;
            margin-bottom: 0.25rem;
        }}
        .dr-tile-value {{ font-size: 1.05rem; font-weight: 700; color: {COLORS['text']}; }}
        .dr-tile-desc {{ font-size: 0.72rem; color: {COLORS['muted']}; margin-top: 0.1rem; }}
        .dr-tile-status {{ font-size: 0.78rem; margin-top: 0.15rem; font-weight: 600; }}

        /* ---- Verdict banner ---- */
        .dr-verdict {{
            display: flex; align-items: center; gap: 0.7rem;
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            font-weight: 600;
            font-size: 0.94rem;
        }}

        /* ---- AI result hero ---- */
        .dr-hero {{
            background: {COLORS['surface']};
            border: 1px solid {COLORS['border']};
            border-left: 5px solid var(--tier-color, {COLORS['primary']});
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            margin-bottom: 1.2rem;
        }}
        .dr-hero-top {{
            display: flex; justify-content: space-between; align-items: flex-start;
            flex-wrap: wrap; gap: 1rem;
        }}
        .dr-hero-grade {{
            font-size: 0.85rem; font-weight: 600; color: {COLORS['muted']};
        }}
        .dr-hero-name {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.9rem; font-weight: 700;
            margin-top: 0.1rem;
            color: {COLORS['text']};
        }}
        .dr-pill {{
            display: inline-flex; align-items: center; gap: 0.4rem;
            border-radius: 999px;
            padding: 0.4rem 0.9rem;
            font-size: 0.85rem;
            font-weight: 700;
        }}
        .dr-confidence {{ text-align: right; }}
        .dr-confidence-num {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.1rem; font-weight: 700; line-height: 1;
            color: {COLORS['text']};
        }}
        .dr-confidence-label {{
            font-size: 0.78rem; color: {COLORS['muted']}; font-weight: 600;
            margin-top: 0.2rem;
        }}

        /* ---- Probability bars ---- */
        .dr-prob-row {{
            display: flex; align-items: center; gap: 0.8rem;
            margin-bottom: 0.55rem;
        }}
        .dr-prob-label {{ width: 140px; font-size: 0.85rem; font-weight: 600; flex-shrink: 0; color: {COLORS['text']}; }}
        .dr-prob-track {{
            flex: 1; height: 10px; border-radius: 999px;
            background: {COLORS['bg']}; border: 1px solid {COLORS['border']};
            overflow: hidden;
        }}
        .dr-prob-fill {{ height: 100%; border-radius: 999px; }}
        .dr-prob-value {{ width: 52px; text-align: right; font-size: 0.85rem; font-weight: 700; flex-shrink: 0; color: {COLORS['text']}; }}

        /* ---- Disclaimer ---- */
        .dr-disclaimer {{
            border: 1px dashed {COLORS['border']};
            border-radius: 12px;
            padding: 0.75rem 1rem;
            font-size: 0.8rem;
            color: {COLORS['muted']};
            margin-top: 0.6rem;
        }}

        /* ---- KPI tiles (dashboard/analytics) ---- */
        .dr-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 0.8rem;
            margin-bottom: 1rem;
        }}
        .dr-kpi {{
            background: {COLORS['surface']};
            border: 1px solid {COLORS['border']};
            border-radius: 14px;
            padding: 1rem 1.1rem;
        }}
        .dr-kpi-value {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.6rem; font-weight: 700; color: {COLORS['primary']}; }}
        .dr-kpi-label {{ font-size: 0.78rem; color: {COLORS['muted']}; font-weight: 600; margin-top: 0.2rem; }}

        /* ---- Queue rows ---- */
        .dr-queue-row {{
            display: flex; align-items: center; gap: 1rem;
            border: 1px solid {COLORS['border']};
            border-radius: 12px;
            padding: 0.7rem 1rem;
            margin-bottom: 0.6rem;
            flex-wrap: wrap;
        }}

        /* ---- Buttons ---- */
        .stButton>button, .stDownloadButton>button {{
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid {COLORS['border']};
            background: {COLORS['surface']};
            color: {COLORS['text']};
        }}
        .stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"] {{
            background: {COLORS['primary']};
            border-color: {COLORS['primary']};
            color: white;
        }}
        .stButton>button[kind="primary"]:hover, .stDownloadButton>button[kind="primary"]:hover {{
            background: #0B646C;
            border-color: #0B646C;
        }}
        .stButton>button[kind="secondary"]:hover {{
            border-color: {COLORS['primary']};
            color: {COLORS['primary']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Minimal hand-drawn line icons (no icon-library dependency)
# ----------------------------------------------------------------------
def icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    paths = {
        "activity": '<polyline points="2,13 7,13 9,6 14,20 17,13 22,13"/>',
        "upload": '<path d="M12 3v11M12 3l-4.5 4.5M12 3l4.5 4.5"/><path d="M4 16v3a2 2 0 002 2h12a2 2 0 002-2v-3"/>',
        "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.5 2.5L16 9"/>',
        "alert": '<path d="M12 3l9.5 17H2.5z"/><path d="M12 9.5v4.5"/><circle cx="12" cy="17" r="0.6" fill="currentColor" stroke="none"/>',
        "eye": '<path d="M2 12s4-6.5 10-6.5S22 12 22 12s-4 6.5-10 6.5S2 12 2 12z"/><circle cx="12" cy="12" r="2.6"/>',
        "file": '<path d="M6 2.5h8l5 5v14H6z"/><path d="M14 2.5v5h5"/><path d="M9 13.5h6M9 17h6"/>',
        "review": '<circle cx="9" cy="8" r="3.6"/><path d="M2.5 20.5v-1.5a5 5 0 015-5h3a5 5 0 015 5v1.5"/><path d="M16.5 11l1.8 1.8 3.2-3.4"/>',
        "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5"/><circle cx="12" cy="7.7" r="0.6" fill="currentColor" stroke="none"/>',
        "home": '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/>',
        "list": '<path d="M8 6h13M8 12h13M8 18h13"/><circle cx="3.5" cy="6" r="1"/><circle cx="3.5" cy="12" r="1"/><circle cx="3.5" cy="18" r="1"/>',
        "chart": '<path d="M4 20V10M12 20V4M20 20v-7"/>',
    }
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">{paths.get(name, "")}</svg>'
    )


def card_title(icon_name: str, text: str) -> str:
    return f'<div class="dr-card-title">{icon(icon_name)}<span>{text}</span></div>'


def render_header():
    st.markdown(
        f"""
        <div class="dr-header">
            <div class="dr-brand">
                {icon('activity', 26, COLORS['primary'])}
                <div>
                    <div class="dr-brand-name">DR-Explain</div>
                    <div class="dr-brand-sub">Explainable AI for Diabetic Retinopathy Screening &middot; built for low-connectivity rural camps: quality-gated capture, AI triage, mandatory clinician review</div>
                </div>
            </div>
            <div class="dr-status-pill"><span class="dr-status-dot"></span>AI-assisted screening</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Backend API helpers
# ----------------------------------------------------------------------
def call_screening_api(image_bytes: bytes, filename: str, patient_name: str, patient_id: str) -> dict:
    files = {"file": (filename, image_bytes, "image/jpeg")}
    data = {"patient_name": patient_name, "patient_id": patient_id}
    response = requests.post(SCREEN_ENDPOINT, files=files, data=data, timeout=60)
    response.raise_for_status()
    return response.json()


def call_review_api(
    report_id: str, decision: str, grade: int, comment: str,
    doctor_name: str, urgent_referral: bool, clinical_findings: list,
) -> dict:
    """
    Attaches the clinician's sign-off to the already-generated report and
    asks the backend to regenerate its PDF, so the human-in-the-loop
    outcome -- including who signed off on it -- reaches the downloadable
    document instead of living only in this browser session.
    """
    response = requests.post(
        f"{BACKEND_URL}/api/v1/report/{report_id}/review",
        data={
            "review_decision": decision,
            "review_grade": grade,
            "review_comment": comment,
            "doctor_name": doctor_name,
            "urgent_referral": urgent_referral,
            "clinical_findings": "|".join(clinical_findings),
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def call_queue_api() -> list:
    """Real list of every past screening the backend has a record of. Returns [] on any error rather than raising, since the Queue/Dashboard pages should degrade gracefully, not crash, if the backend is briefly unreachable."""
    try:
        response = requests.get(f"{BACKEND_URL}/api/v1/queue", timeout=15)
        response.raise_for_status()
        return response.json().get("entries", [])
    except requests.exceptions.RequestException:
        return []


def call_context_api(report_id: str) -> dict | None:
    """Full persisted context for one report id, or None if unavailable (bad id, backend down, or not found)."""
    try:
        response = requests.get(f"{BACKEND_URL}/api/v1/report/{report_id}/context", timeout=15)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None


def fetch_report_image_bytes(report_id: str, kind: str) -> bytes | None:
    """kind: 'original' or 'heatmap'. Returns None if the image can't be fetched."""
    try:
        response = requests.get(f"{BACKEND_URL}/api/v1/report/{report_id}/image/{kind}", timeout=15)
        response.raise_for_status()
        return response.content
    except requests.exceptions.RequestException:
        return None


def report_id_from_url(report_pdf_url: str) -> str:
    """'/api/v1/report/DR_Report_ab12cd34.pdf' -> 'ab12cd34'."""
    return report_pdf_url.split("/")[-1].replace("DR_Report_", "").replace(".pdf", "")


def decode_base64_image(b64_string: str) -> Image.Image:
    image_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(image_bytes))


TILE_OK_DESCRIPTIONS = {
    "focus": "Sharp enough for reliable grading",
    "brightness": "Even exposure, no glare",
    "fov": "Retina well-centered and framed",
}


def quality_tile_status(metric: str, reason: str) -> tuple:
    """
    Maps the backend's single `reason` string (the first check that
    failed, or "" if all passed) onto which of the three displayed
    tiles should show a warning, and what one-line explanation to show.
    Derived from the exact reason strings produced by
    backend/quality_enhancement.py's check_quality() -- not a
    re-implementation of its thresholds, and never a fabricated status.
    """
    failing = {
        "focus": reason == "Blur detected",
        "brightness": reason in ("Image too dark", "Image too bright / overexposed", "Glare detected"),
        "fov": reason.startswith("Poor field of view"),
    }
    if failing.get(metric):
        return "Needs retake", COLORS["urgent"], reason
    return "OK", COLORS["calm"], TILE_OK_DESCRIPTIONS[metric]


# ----------------------------------------------------------------------
# Session state shared by the Screen/Review pages
# ----------------------------------------------------------------------
SESSION_DEFAULTS = {
    "result": None,
    "uploaded_image_bytes": None,
    "uploaded_filename": None,
    "uploaded_dims": None,
    "screened_patient_name": None,
    "screened_patient_id": None,
    "last_screened_report_id": None,   # hands off Screen -> Review without a manual lookup
    "review_selected_report_id": None,  # which patient the Review page currently has open
}


def init_session_state():
    for key, value in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value
