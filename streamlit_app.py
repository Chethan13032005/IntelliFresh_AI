"""IntelliFresh AI produce quality inspection app."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
from datetime import datetime
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

from quality_engine import _visual_fallback, analyze_fruit, model_status
from recommendation import recommendation_for
from services.gemini_service import generate_gemini_assessment
from services.gradcam import create_gradcam as create_hf_gradcam
from services.pdf_generator import generate_pdf_report
from services.predictor import FreshnessPredictor, ProducePredictor

load_dotenv()

_LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"


def _resolve_model_asset(path: Path) -> Path | None:
    """Return a usable local model asset, skipping unhydrated Git LFS pointers."""
    if not path.is_file():
        return None
    with path.open("rb") as asset:
        if asset.read(len(_LFS_POINTER_HEADER)).startswith(_LFS_POINTER_HEADER):
            return None
    return path


# Page configuration
st.set_page_config(
    page_title="IntelliFresh AI | Produce quality",
    page_icon="🍏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Application styling — clean agricultural light theme
st.markdown("""
<style>
/* ================================================================
   IntelliFresh AI — Streamlit Agricultural Light Theme
   Matching reference images: white cards, botanical green, clean
   ================================================================ */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --if-bg:          #F4FAF6;
    --if-card:        #FFFFFF;
    --if-border:      #DDE7E1;
    --if-primary:     #287A55;
    --if-primary-dk:  #173F35;
    --if-primary-lt:  #EAF5EE;
    --if-accent:      #B7D9C2;
    --if-text:        #172B24;
    --if-muted:       #64736B;
    --if-fresh:       #166534;
    --if-stale:       #991B1B;
    --if-warn:        #C58A27;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
}

/* ---- GLOBAL APP BACKGROUND (clean agricultural light) ---- */
[data-testid="stAppViewContainer"] {
    background-color: #F4FAF6 !important;
    background-image: none !important;
}
.stApp { background: #F4FAF6; color: #172B24; }
[data-testid="stMain"] { background: transparent; }
[data-testid="stMain"] .block-container {
    color: #172B24;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1400px;
}
[data-testid="stHeader"] { background: rgba(244, 250, 246, 0.9) !important; backdrop-filter: blur(12px); }
[data-testid="stToolbar"] { right: 1.2rem; }

/* ---- HERO BANNER ---- */
.hero-banner {
    background: linear-gradient(118deg, var(--if-primary-dk) 0%, var(--if-primary) 100%);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    color: white;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 32px rgba(23, 63, 53, 0.25);
    border: 1px solid rgba(183, 217, 194, 0.3);
}
.hero-title {
    font-size: clamp(1.6rem, 3.5vw, 2.3rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0 0 0.3rem 0;
    color: #FFFFFF;
}
.hero-subtitle {
    font-size: 0.95rem;
    color: rgba(255,255,255,0.88);
    max-width: 800px;
    line-height: 1.5;
    margin: 0;
}

/* ---- OVERVIEW STRIP ---- */
.overview-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 0.75rem;
    margin: 0 0 1.25rem;
}
.overview-card {
    min-height: 80px;
    padding: 0.85rem 1rem;
    border: 1px solid #DDE7E1;
    border-radius: 12px;
    background: #FFFFFF;
    box-shadow: 0 2px 8px rgba(40, 122, 85, 0.06);
}
.overview-label {
    color: #64736B;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.68rem;
    font-weight: 700;
}
.overview-value {
    color: #172B24;
    font-size: 1.1rem;
    line-height: 1.3;
    font-weight: 800;
    margin-top: 0.2rem;
}
.overview-note {
    color: #64736B;
    font-size: 0.74rem;
    margin-top: 0.06rem;
}

/* ---- STATUS BADGES ---- */
.badge-fresh {
    background: #E8F8F0;
    color: #166534;
    border: 1px solid #BBF0D4;
    padding: 0.3rem 0.8rem;
    border-radius: 9999px;
    font-weight: 700; font-size: 0.85rem;
    display: inline-flex; align-items: center; gap: 0.4rem;
}
.badge-stale {
    background: #FDF2F2;
    color: #991B1B;
    border: 1px solid #FECACA;
    padding: 0.3rem 0.8rem;
    border-radius: 9999px;
    font-weight: 700; font-size: 0.85rem;
    display: inline-flex; align-items: center; gap: 0.4rem;
}

/* ---- CUSTOM METRIC CARDS ---- */
.custom-metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 0.75rem;
    margin: 0.85rem 0;
}
.custom-metric-item {
    background: #FFFFFF;
    border: 1px solid #DDE7E1;
    border-radius: 14px;
    padding: 0.85rem 0.75rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(40, 122, 85, 0.06);
}
.custom-metric-label {
    font-size: 0.7rem;
    font-weight: 700;
    color: #64736B !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.2rem;
}
.custom-metric-val {
    font-size: 1.35rem;
    font-weight: 800;
    color: #172B24 !important;
    overflow-wrap: anywhere;
}

/* ---- CALLOUT BOXES ---- */
.hazard-box {
    background: #FDF2F2;
    border: 1px solid #FECACA;
    border-left: 5px solid #DC2626;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin: 0.85rem 0;
    color: #7F1D1D !important;
}
.fresh-box {
    background: #EAF5EE;
    border: 1px solid #BBF0D4;
    border-left: 5px solid #287A55;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin: 0.85rem 0;
    color: #166534 !important;
}
.prototype-box {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-left: 5px solid #4F46E5;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin: 0.85rem 0;
    color: #312E81 !important;
}
.fresh-box *, .fresh-box p, .fresh-box strong, .fresh-box span, .fresh-box h3 { color: #166534 !important; }
.hazard-box *, .hazard-box p, .hazard-box strong, .hazard-box span, .hazard-box h3 { color: #7F1D1D !important; }
.prototype-box *, .prototype-box p, .prototype-box strong, .prototype-box span, .prototype-box h3 { color: #312E81 !important; }

/* ---- SIDEBAR ---- */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #DDE7E1 !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.75rem; }
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 { color: #172B24 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #64736B !important; }

.sidebar-brand {
    padding: 0.85rem;
    border-radius: 12px;
    border: 1px solid #DDE7E1;
    background: #EAF5EE;
}
.sidebar-brand-kicker {
    color: #287A55;
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.sidebar-brand-title {
    color: #172B24;
    font-size: 1.05rem;
    font-weight: 800;
    margin-top: 0.15rem;
}
.sidebar-brand-copy {
    color: #64736B;
    font-size: 0.78rem;
    line-height: 1.35;
    margin-top: 0.2rem;
}
.sidebar-panel {
    padding: 0.8rem 0.85rem;
    border: 1px solid #DDE7E1;
    border-radius: 10px;
    background: #F4FAF6;
}
.sidebar-panel-title {
    color: #287A55;
    font-size: 0.68rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.35rem;
}
.sidebar-panel-copy {
    color: #172B24 !important;
    font-size: 0.8rem;
    line-height: 1.4;
}
.sidebar-stat-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.5rem;
}
.sidebar-stat {
    padding: 0.55rem 0.65rem;
    border-radius: 8px;
    border: 1px solid #DDE7E1;
    background: #FFFFFF;
}
.sidebar-stat-value {
    color: #172B24;
    font-size: 1.1rem;
    line-height: 1.2;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
}
.sidebar-stat-label {
    color: #64736B;
    font-size: 0.65rem;
    line-height: 1.25;
    margin-top: 0.1rem;
}

/* ---- MAIN CONTENT TEXT (always dark on light bg) ---- */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h4 { color: #172B24 !important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] label { color: #172B24 !important; }

/* ---- BUTTONS & BUTTON INNER TEXT (Fix contrast: force white text on dark green with ultra-high specificity) ---- */
[data-testid="stMain"] button[data-testid^="stBaseButton"],
[data-testid="stMain"] .stButton > button,
button[data-testid^="stBaseButton"] {
    background-color: #287A55 !important;
    color: #FFFFFF !important;
    border: 1px solid #1F6244 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.6rem 1.4rem !important;
    min-height: 44px !important;
    box-shadow: 0 2px 6px rgba(40, 122, 85, 0.2) !important;
    transition: all 0.15s ease !important;
}
[data-testid="stMain"] button [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] button [data-testid="stMarkdownContainer"] span,
[data-testid="stMain"] .stButton button p,
[data-testid="stMain"] .stButton button span,
button[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] p,
button[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] span,
[data-testid="stMain"] button p,
[data-testid="stMain"] button span {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}
[data-testid="stMain"] button[data-testid^="stBaseButton"]:hover,
[data-testid="stMain"] .stButton > button:hover {
    background-color: #1F6244 !important;
    color: #FFFFFF !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(40, 122, 85, 0.3) !important;
}
[data-testid="stMain"] button[data-testid^="stBaseButton"]:hover [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] button[data-testid^="stBaseButton"]:hover [data-testid="stMarkdownContainer"] span,
[data-testid="stMain"] .stButton > button:hover p,
[data-testid="stMain"] .stButton > button:hover span {
    color: #FFFFFF !important;
}
[data-testid="stMain"] button[data-testid^="stBaseButton"]:focus,
[data-testid="stMain"] .stButton > button:focus {
    box-shadow: 0 0 0 3px rgba(40, 122, 85, 0.3) !important;
}
[data-testid="stMain"] .stDownloadButton > button {
    background-color: #FFFFFF !important;
    color: #287A55 !important;
    border: 2px solid #287A55 !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.4rem !important;
    font-weight: 700 !important;
    min-height: 44px !important;
}
[data-testid="stMain"] .stDownloadButton > button [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] .stDownloadButton > button [data-testid="stMarkdownContainer"] span {
    color: #287A55 !important;
    font-weight: 700 !important;
}
[data-testid="stMain"] .stDownloadButton > button:hover {
    background-color: #EAF5EE !important;
}

/* ---- SEGMENTED CONTROL / BUTTON GROUP (Selection Buttons - Dark botanical theme) ---- */
[data-testid="stButtonGroup"],
[data-testid="stSegmentedControl"],
[data-baseweb="button-group"] {
    background-color: #E2ECE5 !important;
    border-radius: 10px !important;
    padding: 3px !important;
    gap: 4px !important;
}

/* Unselected options: crisp white background with high-contrast dark slate text */
[data-testid="stButtonGroup"] button,
[data-testid="stButtonGroup"] button[aria-checked="false"],
[data-testid="stSegmentedControl"] button,
[data-baseweb="button-group"] button {
    background-color: #FFFFFF !important;
    border: 1px solid #D0DDD5 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.45rem 1rem !important;
    transition: all 0.15s ease !important;
}

[data-testid="stMain"] [data-testid="stButtonGroup"] button[aria-checked="false"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stButtonGroup"] button[aria-checked="false"] [data-testid="stMarkdownContainer"] span,
[data-testid="stMain"] [data-testid="stButtonGroup"] button:not([aria-checked="true"]) [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stButtonGroup"] button:not([aria-checked="true"]) [data-testid="stMarkdownContainer"] span,
[data-testid="stButtonGroup"] button p,
[data-testid="stButtonGroup"] button span,
[data-testid="stSegmentedControl"] button p,
[data-testid="stSegmentedControl"] button span {
    color: #172B24 !important;
    font-weight: 600 !important;
}

/* Selected active option: deep forest green background with crisp bold white text */
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[data-checked="true"],
[data-testid="stButtonGroup"] button[aria-selected="true"],
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[data-checked="true"],
[data-baseweb="button-group"] button[aria-checked="true"] {
    background-color: #173F35 !important;
    border: 1px solid #173F35 !important;
    box-shadow: 0 2px 6px rgba(23, 63, 53, 0.25) !important;
}

[data-testid="stMain"] [data-testid="stButtonGroup"] button[aria-checked="true"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stButtonGroup"] button[aria-checked="true"] [data-testid="stMarkdownContainer"] span,
[data-testid="stMain"] [data-testid="stButtonGroup"] button[data-checked="true"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stButtonGroup"] button[data-checked="true"] [data-testid="stMarkdownContainer"] span,
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[aria-checked="true"] span,
[data-testid="stSegmentedControl"] button[aria-checked="true"] p,
[data-testid="stSegmentedControl"] button[aria-checked="true"] span {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

[data-testid="stButtonGroup"] button:hover:not([aria-checked="true"]),
[data-testid="stSegmentedControl"] button:hover:not([aria-checked="true"]),
[data-baseweb="button-group"] button:hover:not([aria-checked="true"]) {
    background-color: #F0F6F2 !important;
    border-color: #287A55 !important;
}
[data-testid="stMain"] [data-testid="stButtonGroup"] button:hover:not([aria-checked="true"]) [data-testid="stMarkdownContainer"] p {
    color: #173F35 !important;
}

/* ---- ALERTS ---- */
[data-testid="stAlert"] { border-radius: 10px !important; }
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAlert"] p { font-size: 0.9rem !important; }

/* ---- METRICS ---- */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #DDE7E1 !important;
    border-radius: 12px !important;
    padding: 0.9rem 1rem !important;
    box-shadow: 0 2px 8px rgba(40, 122, 85, 0.06) !important;
}
[data-testid="stMetric"] label { color: #64736B !important; font-weight: 700 !important; }
[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #172B24 !important; font-weight: 800 !important; }

/* ---- INPUT WIDGETS ---- */
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-baseweb="select"] [data-testid="stSelectbox"],
.stSelectbox select { color: #172B24 !important; background-color: #FFFFFF !important; }
[data-baseweb="slider"] [data-testid="stSlider"] { color: #172B24 !important; }
[data-testid="stSlider"] p { color: #172B24 !important; }

/* ---- EXPANDERS ---- */
[data-testid="stExpander"] summary { color: #172B24 !important; font-weight: 600; }
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p { color: #172B24 !important; }

/* ---- DATAFRAMES / TABLES ---- */
[data-testid="stDataFrame"] { border: 1px solid #DDE7E1 !important; border-radius: 10px; overflow: hidden; }
[data-testid="stDataFrame"] th { color: #172B24 !important; background-color: #EAF5EE !important; font-weight: 700 !important; }
[data-testid="stDataFrame"] td { color: #172B24 !important; }

/* ---- PERFORMANCE CARDS ---- */
.performance-card-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 1rem;
}
.performance-card {
    background: #FFFFFF;
    border: 1px solid #DDE7E1;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(40, 122, 85, 0.06);
}
.performance-card-label {
    font-size: 0.7rem;
    font-weight: 700;
    color: #64736B !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.25rem;
}
.performance-card-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #172B24 !important;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}
.performance-card-note {
    font-size: 0.72rem;
    color: #64736B !important;
    margin-top: 0.25rem;
    line-height: 1.3;
}

/* ---- PROTOTYPE BADGE ---- */
.prototype-badge {
    display: inline-block;
    background: #EEF2FF;
    color: #4F46E5;
    border: 1px solid #C7D2FE;
    border-radius: 9999px;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.2rem 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.4rem;
}

/* ---- RESPONSIVE ---- */
@media (max-width: 768px) {
    .block-container { padding: 0.9rem 0.75rem 2rem !important; }
    .hero-banner { padding: 1.25rem 1.1rem !important; border-radius: 12px !important; }
    .hero-title { font-size: 1.5rem !important; }
    .overview-strip { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 0.5rem !important; }
    .custom-metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
    [data-testid="stTabs"] button[role="tab"] { font-size: 0.82rem !important; padding: 0.4rem 0.6rem !important; }
}
</style>
""", unsafe_allow_html=True)

# Application Header Banner
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">IntelliFresh AI</div>
    <div class="hero-subtitle">
        Inspect one item or a full batch. Recognize produce, count supported fruit, and review storage conditions—with clear model results and exportable reports.
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------- Model Initialization -----------------
try:
    status = model_status()
    model_status_error = False
except Exception:
    status = {"loaded": False}
    model_status_error = True

@st.cache_resource
def load_vision_models():
    models_dir = Path(__file__).resolve().parent / "models"
    freshness_candidate = Path(os.getenv("FRESHNESS_MODEL_PATH") or models_dir / "freshness_mobilenetv2_state_dict.pth")
    produce_candidate = models_dir / "produce_efficientnet_b0.pth"
    config_candidate = models_dir / "produce_config.json"
    freshness_path = _resolve_model_asset(freshness_candidate)
    produce_path = _resolve_model_asset(produce_candidate)
    config_path = _resolve_model_asset(config_candidate)
    try:
        from huggingface_hub import hf_hub_download

        if freshness_path is None:
            freshness_path = Path(hf_hub_download(
                repo_id="Piyu12/fruit-veg-freshness-mobilenetv2",
                filename="freshness_mobilenetv2_state_dict.pth",
            ))
        if produce_path is None:
            produce_path = Path(hf_hub_download(
                repo_id="bhumong/fruit-classifier-efficientnet-b0",
                filename="fruit_classifier_efficientnet_b0_best.pth",
            ))
        if config_path is None:
            config_path = Path(hf_hub_download(
                repo_id="bhumong/fruit-classifier-efficientnet-b0",
                filename="config.json",
            ))
        download_error = None
    except OSError as exc:
        download_error = f"{type(exc).__name__}: {exc}"
        freshness_path = freshness_path or freshness_candidate
        produce_path = produce_path or produce_candidate
        config_path = config_path or config_candidate

    freshness = FreshnessPredictor(freshness_path)
    produce = ProducePredictor(produce_path, config_path)
    return freshness, produce, download_error


@st.cache_resource(show_spinner=False)
def load_fruit_detector():
    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    checkpoint_path = _resolve_model_asset(
        Path(__file__).resolve().parent / "models" / "fruit_detector_mobilenet_v3_large_fpn.pth"
    )
    if checkpoint_path is not None:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    else:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device), weights.transforms(), weights.meta["categories"], device


def detect_and_annotate_fruits(image, confidence_threshold):
    import torch
    from PIL import ImageDraw

    model, transforms, categories, device = load_fruit_detector()
    display_image = image.convert("RGB")
    display_image.thumbnail((1280, 1280))
    tensor = transforms(display_image).to(device)

    with torch.inference_mode():
        prediction = model([tensor])[0]

    annotated = display_image.copy()
    draw = ImageDraw.Draw(annotated)
    detections = []
    supported_labels = {"apple": "Apple", "banana": "Banana", "orange": "Orange"}
    for box, label_index, score in zip(
        prediction["boxes"].cpu().tolist(),
        prediction["labels"].cpu().tolist(),
        prediction["scores"].cpu().tolist(),
    ):
        label = categories[label_index].lower()
        if label not in supported_labels or score < confidence_threshold:
            continue
        name = supported_labels[label]
        x1, y1, x2, y2 = (int(value) for value in box)
        draw.rectangle((x1, y1, x2, y2), outline="#ff684c", width=4)
        draw.text((x1 + 4, max(0, y1 - 20)), f"{name} {score:.0%}", fill="#ff684c", stroke_width=2, stroke_fill="white")
        detections.append({
            "Fruit": name,
            "Confidence (%)": round(score * 100, 1),
            "Left": x1,
            "Top": y1,
            "Right": x2,
            "Bottom": y2,
        })
    return annotated, detections


def get_gemini_api_key():
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        return None


STORAGE_PRESET_VALUES = {
    "Room ambient": (20.0, 65.0),
    "Cold chain": (4.0, 90.0),
    "Warm & humid": (32.0, 85.0),
    "Custom": (22.0, 60.0),
}


def apply_storage_preset():
    temperature, humidity = STORAGE_PRESET_VALUES[st.session_state["storage_preset"]]
    st.session_state["storage_temperature"] = temperature
    st.session_state["storage_humidity"] = humidity


with st.spinner("Loading vision models. The first run may download model weights..."):
    hf_freshness, hf_produce, model_download_error = load_vision_models()
hf_ready = hf_freshness.available and hf_produce.available
MODEL_DUAL = "Dual Vision AI (MobileNetV2 + EfficientNet-B0)"
MODEL_MOBILENET = "MobileNetV2 · Freshness only"
MODEL_OURS = "Proposed Multimodal ResNet50 (Research Track)"
MODEL_VISUAL = "Visual diagnostic only · No trained model"

model_choices = []
model_choice_modes = {}
if hf_ready:
    model_choices.append(MODEL_DUAL)
    model_choice_modes[MODEL_DUAL] = "dual"
if hf_freshness.available:
    model_choices.append(MODEL_MOBILENET)
    model_choice_modes[MODEL_MOBILENET] = "mobilenet"
if status.get("loaded"):
    model_choices.append(MODEL_OURS)
    model_choice_modes[MODEL_OURS] = "multimodal"
if not model_choices:
    model_choices.append(MODEL_VISUAL)
    model_choice_modes[MODEL_VISUAL] = "visual_fallback"

default_model_choice = (
    MODEL_DUAL if hf_ready
    else MODEL_OURS if status.get("loaded")
    else MODEL_MOBILENET if hf_freshness.available
    else MODEL_VISUAL
)
if "model_selection" not in st.session_state or st.session_state["model_selection"] not in model_choices:
    st.session_state["model_selection"] = default_model_choice
selected_model_label = st.session_state["model_selection"]
selected_inference_mode = model_choice_modes[selected_model_label]

mode_summaries = {
    "dual": ("Dual vision models", "Produce identification + freshness classification"),
    "mobilenet": ("MobileNetV2 freshness", "Fresh / stale condition only"),
    "multimodal": ("IntelliFresh multimodal", "ResNet50 visual + environmental MLP"),
    "visual_fallback": ("Visual diagnostic only", "No trained model available"),
}
mode_summary = mode_summaries.get(selected_inference_mode, ("Dual vision models", "Produce ID + freshness"))
produce_label_count = len(hf_produce.labels) if hf_produce.available else None
produce_label_summary = (
    f"{produce_label_count} labels" if produce_label_count is not None else "Unavailable"
)
produce_label_note = (
    "Labels in the loaded produce-classifier checkpoint"
    if hf_produce.available
    else "Produce classifier unavailable"
)
st.markdown(
    f"""
    <div class="overview-strip">
        <div class="overview-card">
            <div class="overview-label">Inspection Engine</div>
            <div class="overview-value">{escape(mode_summary[0])}</div>
            <div class="overview-note">{escape(mode_summary[1])}</div>
        </div>
        <div class="overview-card">
            <div class="overview-label">Produce Recognition</div>
            <div class="overview-value">{produce_label_summary}</div>
            <div class="overview-note">{escape(produce_label_note)}</div>
        </div>
        <div class="overview-card">
            <div class="overview-label">Fruit Counting</div>
            <div class="overview-value">Multi-Fruit + AI Vision</div>
            <div class="overview-note">COCO Detector & Gemini API</div>
        </div>
        <div class="overview-card">
            <div class="overview-label">Batch Review</div>
            <div class="overview-value">Up to 30 items</div>
            <div class="overview-note">Crate analytics & PDF export</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

SHELF_LIFE_BASELINES = {
    "apple": 21.0, "banana": 7.0, "cherry": 5.0, "grape": 10.0,
    "kiwi": 14.0, "mango": 8.0, "orange": 18.0, "peach": 6.0,
    "pear": 10.0, "plum": 8.0, "strawberry": 4.0, "watermelon": 10.0,
    "tomato": 9.0, "capsicum": 12.0, "bitter gourd": 5.0,
}

def estimate_shelf_life(produce_name, fresh_probability, temperature, humidity):
    """Apply the app's rule-based freshness and storage-condition factors."""
    name = str(produce_name).lower().replace("_", " ")
    baseline = next((days for fruit, days in SHELF_LIFE_BASELINES.items() if fruit in name), 7.0)
    freshness_factor = max(0.03, min(1.0, float(fresh_probability) / 100.0)) ** 1.35
    temperature_factor = math.exp(-0.055 * (float(temperature) - 20.0))
    humidity_factor = math.exp(-0.012 * abs(float(humidity) - 65.0))
    return round(max(0.1, min(60.0, baseline * freshness_factor * temperature_factor * humidity_factor)), 1)

# ----------------- Sidebar Controls -----------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-kicker">FreshVision workspace</div>
            <div class="sidebar-brand-title">Control center</div>
            <div class="sidebar-brand-copy">Set storage conditions and check the tools available for this session.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if selected_inference_mode in {"dual", "mobilenet", "multimodal"}:
        st.success(f"Model ready: {mode_summary[0]}")
    else:
        st.info(mode_summary[0])

    st.markdown("### Analysis Model")
    st.selectbox(
        "Model for inspection and batch review",
        options=model_choices,
        key="model_selection",
        label_visibility="collapsed",
    )
    if selected_inference_mode == "mobilenet":
        st.caption("Freshness only: produce identity and shelf-life estimate are not generated.")
    elif selected_inference_mode == "unavailable_multimodal":
        st.caption("To enable this option, provide a trained checkpoint with the MODEL_CHECKPOINT environment variable.")
    elif selected_inference_mode == "visual_fallback":
        st.caption("No trained model is currently available; results are visual diagnostics only.")
        load_errors = [
            ("Freshness classifier", hf_freshness.load_error),
            ("Produce classifier", hf_produce.load_error),
        ]
        with st.expander("Model loading details", expanded=True):
            if model_download_error:
                st.error(f"Model download failed: {model_download_error}")
            for model_name, load_error in load_errors:
                if load_error:
                    st.error(f"{model_name}: {load_error}")
            st.caption("Install the project dependencies and start Streamlit with the same virtual environment:")
            st.code(
                ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n"
                ".\\.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py",
                language="powershell",
            )

    if "storage_temperature" not in st.session_state:
        st.session_state["storage_temperature"] = STORAGE_PRESET_VALUES["Room ambient"][0]
    if "storage_humidity" not in st.session_state:
        st.session_state["storage_humidity"] = STORAGE_PRESET_VALUES["Room ambient"][1]

    st.markdown("---")
    st.markdown("### Storage profile")
    st.radio(
        "Choose a starting profile",
        ["Room ambient", "Cold chain", "Warm & humid", "Custom"],
        index=0,
        key="storage_preset",
        on_change=apply_storage_preset,
    )

    temperature = st.slider(
        "Storage temperature (°C)",
        min_value=-5.0,
        max_value=45.0,
        step=0.5,
        key="storage_temperature",
    )
    humidity = st.slider(
        "Relative humidity (%)",
        min_value=15.0,
        max_value=95.0,
        step=1.0,
        key="storage_humidity",
    )

    if temperature <= 6.0 and humidity >= 85.0:
        climate_status = "Cold-chain profile"
        climate_detail = "Cool and humid storage conditions selected."
    elif temperature >= 28.0 or humidity >= 88.0:
        climate_status = "Warm / humid profile"
        climate_detail = "Higher temperature or humidity may shorten quality windows."
    else:
        climate_status = "Ambient profile"
        climate_detail = "Standard room conditions selected."
    st.markdown(
        f"""
        <div class="sidebar-panel">
            <div class="sidebar-panel-title">Current conditions</div>
            <div class="sidebar-stat-grid">
                <div class="sidebar-stat">
                    <div class="sidebar-stat-value">{temperature:g}°C</div>
                    <div class="sidebar-stat-label">temperature</div>
                </div>
                <div class="sidebar-stat">
                    <div class="sidebar-stat-value">{humidity:g}%</div>
                    <div class="sidebar-stat-label">relative humidity</div>
                </div>
            </div>
            <div class="sidebar-panel-copy" style="margin-top:0.6rem">
                <strong>{climate_status}</strong><br>{climate_detail}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    session_history = st.session_state.get("inspection_history", [])
    session_batch = st.session_state.get("last_batch")
    session_batch_count = len(session_batch) if isinstance(session_batch, pd.DataFrame) else 0
    st.markdown(
        f"""
        <div class="sidebar-panel">
            <div class="sidebar-panel-title">Workspace snapshot</div>
            <div class="sidebar-stat-grid">
                <div class="sidebar-stat">
                    <div class="sidebar-stat-value">{len(session_history)}</div>
                    <div class="sidebar-stat-label">inspections this session</div>
                </div>
                <div class="sidebar-stat">
                    <div class="sidebar-stat-value">{session_batch_count}</div>
                    <div class="sidebar-stat-label">latest batch items</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="sidebar-panel">
            <div class="sidebar-panel-title">Active Capabilities</div>
            <div class="sidebar-panel-copy">
                {'✓' if hf_produce.available else '○'} Produce recognition ({produce_label_count} types)<br>
                {'✓' if hf_freshness.available else '○'} Quality freshness classifier<br>
                ✓ Fast multi-fruit counter (COCO + Gemini)<br>
                ✓ Camera capture enabled
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------- Helper: Run Inference on Upload -----------------
def run_uploaded(image_source, temperature, humidity, inference_mode):
    """Processes uploaded image bytes or file through the inference and explainability pipeline."""
    with tempfile.TemporaryDirectory() as folder:
        suffix = ".jpg"
        image_path = Path(folder) / ("input" + suffix)

        if hasattr(image_source, "getvalue"):
            image_bytes = image_source.getvalue()
        elif isinstance(image_source, bytes):
            image_bytes = image_source
        else:
            image_bytes = Path(image_source).read_bytes()

        image_path.write_bytes(image_bytes)

        try:
            with Image.open(image_path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("The provided file is not a valid or readable image.") from exc

        cam_path = Path(folder) / "gradcam.png"

        if inference_mode == "multimodal":
            result = analyze_fruit(image_path, "auto", temperature, humidity, cam_path)
            recommendation, source = recommendation_for(result, temperature, humidity)
            result["recommendation"] = recommendation
            result["recommendation_source"] = source
        elif inference_mode in {"dual", "mobilenet"}:
            freshness = hf_freshness.predict(image_path)
            tensor = freshness.pop("tensor")
            class_index = freshness.pop("class_index")
            create_hf_gradcam(hf_freshness.model, tensor, class_index, image_path, cam_path)

            if inference_mode == "dual":
                identification = hf_produce.predict(image_path)
                from services.gemini_service import identify_and_verify_produce
                verified_fruit = identify_and_verify_produce(
                    image_path,
                    initial_guess=identification.get("produce_name", "Produce"),
                    initial_confidence=identification.get("produce_confidence", 0.0),
                    gemini_api_key=get_gemini_api_key(),
                )
                if verified_fruit.get("produce_name"):
                    identification["classifier_prediction"] = identification.get("produce_name")
                    identification["produce_name"] = verified_fruit["produce_name"]
                    identification["produce_confidence"] = verified_fruit["produce_confidence"]
                    identification["freshness_coverage"] = verified_fruit.get("freshness_coverage", "Supported")
                    identification["produce_name_source"] = (
                        "Gemini Vision second opinion"
                        if verified_fruit.get("verified_by_gemini")
                        else "EfficientNet-B0"
                    )

                produce_conf = float(identification.get("produce_confidence", 0.0))
                # Check for low confidence indicating a non-fruit image
                is_likely_fruit = produce_conf >= 18.0
                non_fruit_warning = None
                if not is_likely_fruit:
                    if verified_fruit.get("verified_by_gemini"):
                        non_fruit_warning = (
                            f"EfficientNet-B0 gave a low classifier score ({produce_conf:.1f}%), while Gemini "
                            f"suggested {identification['produce_name']}. Check the image and label directly."
                        )
                    else:
                        non_fruit_warning = (
                            f"Low EfficientNet-B0 classifier score ({produce_conf:.1f}%). "
                            "The image may be difficult to identify; check it directly."
                        )
                shelf_life = estimate_shelf_life(
                    identification["produce_name"],
                    freshness["fresh_probability"],
                    temperature,
                    humidity,
                )
                
                # Optional Gemini second opinion for low-confidence predictions.
                from services.gemini_service import verify_freshness_consensus
                consensus_check = verify_freshness_consensus(
                    image_path,
                    freshness["prediction"],
                    freshness["confidence"],
                    identification["produce_name"],
                    gemini_api_key=get_gemini_api_key(),
                )
                final_status = consensus_check["status"]
                final_confidence = consensus_check["confidence"]
                if consensus_check.get("consensus_applied"):
                    fresh_prob = freshness["fresh_probability"]
                    stale_prob = freshness["stale_probability"]
                    final_confidence = fresh_prob if final_status == "Fresh" else stale_prob
                    shelf_life = estimate_shelf_life(
                        identification["produce_name"],
                        fresh_prob,
                        temperature,
                        humidity,
                    )
                else:
                    fresh_prob = freshness["fresh_probability"]
                    stale_prob = freshness["stale_probability"]

                result = {
                    **freshness,
                    **identification,
                    "model_mode": f"Dual Vision AI + Gemini second opinion" if consensus_check.get("consensus_applied") else "Dual Vision AI (MobileNetV2 + EfficientNet-B0)",
                    "class_name": final_status.lower(),
                    "fruit": identification["produce_name"],
                    "status": final_status,
                    "freshness_score": fresh_prob,
                    "confidence": final_confidence,
                    "shelf_life_days": shelf_life,
                    "shelf_life_source": "rule_based_estimate",
                    "disclaimer": "Shelf-life estimate uses a rule-based formula and is not a measured food-safety result.",
                    "is_likely_fruit": is_likely_fruit,
                    "non_fruit_warning": non_fruit_warning,
                    "consensus_applied": consensus_check.get("consensus_applied", False),
                    "consensus_reason": consensus_check.get("reason"),
                    "metrics": {
                        "Fresh probability": fresh_prob,
                        "Rotten probability": stale_prob,
                        "Classifier score": final_confidence,
                    },
                    "forecast": [
                        {
                            "day": day,
                            "freshness": round(
                                max(
                                    0,
                                    freshness["fresh_probability"]
                                    * (1 - day / max(shelf_life, 1)),
                                ),
                                1,
                            ),
                        }
                        for day in range(8)
                    ],
                    "disclaimer": "AI-assisted produce estimates. Do not use as the sole food-safety decision.",
                }
            else:
                result = {
                    **freshness,
                    "model_mode": "MobileNetV2 freshness-only classifier",
                    "class_name": freshness["prediction"].lower(),
                    "fruit": "Unidentified produce",
                    "status": freshness["prediction"],
                    "freshness_score": freshness["fresh_probability"],
                    "shelf_life_days": None,
                    "metrics": {
                        "Fresh probability": freshness["fresh_probability"],
                        "Stale probability": freshness["stale_probability"],
                        "Classifier score": freshness["confidence"],
                    },
                    "forecast": [],
                    "disclaimer": (
                        "MobileNetV2 classifies freshness only. Produce identity and shelf life "
                        "were not assessed."
                    ),
                }
            recommendation, source = recommendation_for(result, temperature, humidity)
            result["recommendation"] = recommendation
            result["recommendation_source"] = source
        elif inference_mode == "visual_fallback":
            result = _visual_fallback(image_path, temperature, humidity)
            result["recommendation"] = (
                "A trained produce and freshness model is unavailable. "
                "Use visual inspection and established food-safety practices."
            )
            result["recommendation_source"] = "Visual diagnostic only"
        else:
            raise RuntimeError("The selected model is unavailable. Choose an available model in the sidebar.")

        result["image_bytes"] = image_path.read_bytes()
        result["gradcam_bytes"] = cam_path.read_bytes() if cam_path.exists() else None
        return result

# ----------------- Main Tabs -----------------
tab_inspect, tab_recognize, tab_batch, tab_metrics, tab_arch = st.tabs([
    "Inspect produce",
    "Recognize & count",
    "Batch review",
    "Model performance",
    "Architecture & Research",
])

# ==============================================================================
# TAB 1: Produce Inspection & Audit
# ==============================================================================
with tab_inspect:
    st.markdown("#### Inspect a produce image")
    st.caption("Upload a photo or take one, then review the quality estimate and storage guidance.")

    col_input, col_env = st.columns([1.1, 1], gap="medium")

    with col_input:
        input_method = st.segmented_control(
            "Choose how to add a produce image",
            ["Upload image", "Capture with camera"],
            default="Upload image",
            selection_mode="single",
            key="inspection_input_method",
        )
        uploaded_file = None
        if input_method == "Upload image":
            uploaded_file = st.file_uploader(
                "Choose an image (JPG, PNG, WebP)",
                type=["jpg", "jpeg", "png", "webp"],
                key="produce_uploader"
            )
        else:
            uploaded_file = st.camera_input("Capture a fresh image now")
        if uploaded_file:
            with Image.open(io.BytesIO(uploaded_file.getvalue())) as preview:
                st.image(
                    preview,
                    caption=f"Inspection image · {preview.width} × {preview.height}",
                    alt="Image selected for produce inspection",
                    width="stretch",
                )

    with col_env:
        st.markdown("**Storage Conditions in Use**")
        temp_col, hum_col = st.columns(2)
        temp_col.metric("Temperature", f"{temperature:.1f}°C")
        hum_col.metric("Relative Humidity", f"{humidity:.0f}%")
        if temperature <= 6.0 and humidity >= 85.0:
            st.info("Cold-chain conditions selected.")
        elif temperature >= 28.0 or humidity >= 88.0:
            st.warning("Elevated conditions may accelerate degradation.")
        else:
            st.success("Ambient conditions selected.")

    # Inspection Action Button
    analyze_btn = st.button(
        "Inspect Produce Image",
        type="primary",
        width="stretch",
    )

    if analyze_btn:
        if not uploaded_file:
            st.warning("⚠️ Please provide an image file or capture a photo first.")
        else:
            with st.spinner("Analyzing the image and preparing results..."):
                try:
                    result = run_uploaded(
                        uploaded_file,
                        temperature,
                        humidity,
                        selected_inference_mode,
                    )

                    if result.get("model_mode") == "visual_prototype":
                        gemini_report = {
                            "verdict": "Visual diagnostic only — no trained model result",
                            "usable_days_summary": "No shelf-life estimate is available.",
                            "safe_to_use": "Not assessed",
                            "culinary_action": "Do not use this visual diagnostic to make food-safety decisions.",
                            "biological_reactions_if_consumed": "A trained model was unavailable; biological risk was not assessed.",
                            "spoilage_pathogens": "Not assessed",
                            "storage_protocol": "Follow established produce storage guidance.",
                            "risk_severity": "Not assessed",
                            "source": "Visual diagnostic only",
                        }
                    elif result.get("model_mode") == "MobileNetV2 freshness-only classifier":
                        gemini_report = {
                            "verdict": f"MobileNetV2 classification: {result['status']}",
                            "usable_days_summary": "No shelf-life estimate is generated in freshness-only mode.",
                            "safe_to_use": "Not assessed",
                            "culinary_action": (
                                "Confirm produce identity and inspect it directly. "
                                "Do not use this freshness-only classification as a food-safety decision."
                            ),
                            "biological_reactions_if_consumed": (
                                "Food-safety risk was not assessed by the selected freshness-only model."
                            ),
                            "spoilage_pathogens": "Not assessed",
                            "storage_protocol": "Select an identified produce type for tailored storage guidance.",
                            "risk_severity": "Not assessed",
                            "source": "MobileNetV2 freshness classifier only",
                        }
                    else:
                        gemini_report = generate_gemini_assessment(
                            produce_name=result.get("fruit", result.get("produce_name", "Fruit")),
                            status=result.get("status", "Unknown"),
                            confidence=result.get("confidence", 0.0),
                            freshness_score=result.get("freshness_score", 50.0),
                            shelf_life_days=result.get("shelf_life_days"),
                            temperature=temperature,
                            humidity=humidity,
                            gemini_api_key=get_gemini_api_key(),
                            image_bytes=result.get("image_bytes"),
                        )

                    limited_scope = result.get("model_mode") in {
                        "visual_prototype",
                        "MobileNetV2 freshness-only classifier",
                    }
                    pdf_bytes = (
                        None if limited_scope
                        else generate_pdf_report(result, gemini_report, temperature, humidity)
                    )

                    st.session_state["last_inspection"] = {
                        "result": result,
                        "gemini": gemini_report,
                        "pdf": pdf_bytes,
                        "temp": temperature,
                        "hum": humidity,
                    }
                    history_entry = {
                        "Inspected at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
                        "Produce": str(result.get("fruit", result.get("produce_name", "Unknown"))),
                        "Status": str(result.get("status", "Unknown")),
                        "Quality score (%)": float(result.get("freshness_score", 0.0)),
                        "Classifier score (%)": float(result.get("confidence", 0.0)),
                        "Shelf life (days)": result.get("shelf_life_days"),
                        "Temperature (°C)": float(temperature),
                        "Humidity (%)": float(humidity),
                    }
                    history = st.session_state.setdefault("inspection_history", [])
                    history.insert(0, history_entry)
                    del history[20:]
                except Exception as exc:
                    st.error(
                        f"Inspection failed ({type(exc).__name__}). "
                        "Sensitive details are hidden; please retry or contact the app maintainer."
                    )

    # Render Results if available in session
    if "last_inspection" in st.session_state:
        insp = st.session_state["last_inspection"]
        res = insp["result"]
        gemini = insp["gemini"]
        pdf_bytes = insp["pdf"]

        result_status = str(res["status"]).lower()
        is_prototype = res.get("model_mode") == "visual_prototype"
        is_mobilenet_only = res.get("model_mode") == "MobileNetV2 freshness-only classifier"
        limited_scope = is_prototype or is_mobilenet_only
        is_fresh = result_status == "fresh"

        result_heading_col, clear_result_col = st.columns([5, 1])
        with result_heading_col:
            st.markdown("### 📋 Inspection results")
        with clear_result_col:
            if st.button("✕ Clear result", key="clear_latest_inspection"):
                st.session_state.pop("last_inspection", None)
                st.rerun()

        st.markdown("---")
        if res.get("non_fruit_warning"):
            st.warning(res["non_fruit_warning"])
        if is_prototype:
            st.warning(
                "Visual diagnostic only: a trained model did not run. "
                "The displayed image features are not a freshness classification or food-safety result."
            )
        elif is_mobilenet_only:
            st.info(
                "Freshness-only mode: this model does not identify the produce or assess shelf life "
                "or food safety."
            )
        else:
            st.progress(
                int(max(0, min(100, round(float(res.get("freshness_score", 0)))))),
                text=f"Freshness score · {float(res.get('freshness_score', 0)):.1f}%",
            )
        if res.get("consensus_applied"):
            st.info(
                "Gemini provided a second opinion for this borderline image. The probabilities and confidence "
                "shown remain from MobileNetV2; Gemini's self-reported confidence is not used. This second-opinion "
                "path is not included in the saved benchmark metrics."
            )

        # 1. Executive Verdict Banner
        if is_mobilenet_only:
            st.markdown(f"""
            <div class="prototype-box">
                <span class="prototype-badge">MobileNetV2 · freshness only</span>
                <h3>Model classification: {escape(str(res['status']))}</h3>
                <p>Produce identity, shelf life, and food-safety risk were not assessed by this model.</p>
            </div>
            """, unsafe_allow_html=True)
        elif is_fresh and not is_prototype:
            verdict = escape(str(gemini.get("verdict", "Freshness assessment complete")))
            usable_days_summary = escape(str(gemini.get("usable_days_summary", "")))
            fruit_name = escape(str(res.get("fruit", "Produce")))
            st.markdown(f"""
            <div class="fresh-box">
                <div style="display:flex; justify-content:flex-start; align-items:center;">
                    <div>
                        <span class="badge-fresh">✓ {escape(str(res['status']).upper())}</span>
                        <h3 style="margin:0.4rem 0 0.2rem 0; color:#14532d;">{fruit_name} — {verdict}</h3>
                        <p style="margin:0; font-size:0.95rem;">{usable_days_summary}</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        elif is_prototype:
            st.markdown("""
            <div class="prototype-box">
                <span class="prototype-badge">Visual diagnostic</span>
                <h3>Trained model unavailable</h3>
                <p>No produce label, freshness verdict, shelf-life estimate, or safety result was generated.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            verdict = escape(str(gemini.get("verdict", "Freshness assessment complete")))
            usable_days_summary = escape(str(gemini.get("usable_days_summary", "")))
            fruit_name = escape(str(res.get("fruit", "Produce")))
            st.markdown(f"""
            <div class="hazard-box">
                <div style="display:flex; justify-content:flex-start; align-items:center;">
                    <div>
                        <span class="badge-stale">⚠️ Visual classification: {escape(str(res['status']).upper())}</span>
                        <h3 style="margin:0.4rem 0 0.2rem 0; color:#7f1d1d;">{fruit_name} — {verdict}</h3>
                        <p style="margin:0; font-size:0.95rem;">{usable_days_summary}</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # 2. PDF Download Action Card
        download_col1, download_col2, download_col3 = st.columns([2, 1, 1])
        with download_col1:
            if limited_scope:
                st.write("📄 **Limited model scope:** Download the result data. No food-safety audit PDF is generated for this mode.")
            else:
                st.write("📄 **Inspection report:** Includes model output, image evidence, optional Grad-CAM, and entered conditions.")
        with download_col2:
            if pdf_bytes:
                st.download_button(
                    label="📥 Download inspection report",
                    data=pdf_bytes,
                    file_name=f"IntelliFresh_Inspection_{res['fruit']}_{res['status']}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
        with download_col3:
            export_result = {
                key: value for key, value in res.items()
                if key.lower() not in {
                    "image_bytes", "gradcam_bytes", "api_key", "gemini_api_key",
                    "google_api_key", "token", "authorization",
                }
            }
            st.download_button(
                label="Download result data",
                data=json.dumps(export_result, indent=2, ensure_ascii=False, default=str),
                file_name="IntelliFresh_Inspection.json",
                mime="application/json",
                help="Download prediction and environment details without image data or credentials.",
            )

        # 3. High-Level Telemetry Cards
        st.markdown(f"""
        <div class="custom-metric-grid">
            <div class="custom-metric-item">
                <div class="custom-metric-label">{'Produce identity' if is_mobilenet_only else 'Identified Produce'}</div>
                <div class="custom-metric-val">{'Not assessed' if is_mobilenet_only else escape(str(res['fruit']))}</div>
            </div>
            <div class="custom-metric-item">
                <div class="custom-metric-label">{'Visual signal' if is_prototype else 'Freshness score'}</div>
                <div class="custom-metric-val" style="color:{'#6244a0' if limited_scope else '#16a34a' if is_fresh else '#dc2626'}">{res['freshness_score']:.1f}%</div>
            </div>
            <div class="custom-metric-item">
                <div class="custom-metric-label">Classifier score</div>
                <div class="custom-metric-val">{'Not available' if is_prototype else f"{float(res['confidence']):.1f}%"}</div>
            </div>
            <div class="custom-metric-item">
                <div class="custom-metric-label">Est. Usable Days</div>
                <div class="custom-metric-val">{'Unavailable' if res.get('shelf_life_days') is None else f"{float(res['shelf_life_days']):.1f} d"}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        if res.get("shelf_life_source") == "trained_regression":
            st.caption("Shelf-life days are the output of the loaded multimodal regression checkpoint.")

        result_metrics = res.get("metrics", {})
        if result_metrics:
            st.markdown("#### Model result matrix")
            result_matrix = pd.DataFrame(
                [{"Signal": str(name), "Score (%)": float(value)} for name, value in result_metrics.items()]
            )
            st.dataframe(
                result_matrix,
                column_config={
                    "Score (%)": st.column_config.ProgressColumn(
                        "Score (%)", min_value=0, max_value=100, format="%.1f%%"
                    )
                },
                hide_index=True,
            )
            st.bar_chart(result_matrix.set_index("Signal"), y="Score (%)")

        # 4. Visual Evidence & Grad-CAM Explainable AI
        st.markdown("#### 🔍 Visual Evidence & Grad-CAM")
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(res["image_bytes"], caption="Uploaded Produce Specimen", alt="Uploaded produce specimen", width="stretch")
        with col_img2:
            if res["gradcam_bytes"]:
                st.image(res["gradcam_bytes"], caption="Grad-CAM activation visualization", alt="Grad-CAM heatmap for the produce classification", width="stretch")
            else:
                st.info("Grad-CAM visualization is included in the inspection report.")

        with st.expander("Storage guidance"):
            storage_guidance = str(gemini.get("storage_protocol", "")).strip()
            guidance_source = str(gemini.get("source", ""))
            visible_condition = str(gemini.get("visible_condition", "")).strip()
            if not guidance_source.startswith("Google Gemini"):
                st.info("Personalized Gemini storage guidance is unavailable; showing general guidance.")
            if visible_condition:
                st.markdown("**Visible condition**")
                st.write(visible_condition)
            st.markdown("**Storage recommendation**")
            if storage_guidance:
                st.write(storage_guidance)
            else:
                st.warning("No storage guidance was returned for this inspection.")
            timing_guidance = str(gemini.get("timing_guidance", "")).strip()
            if timing_guidance:
                st.markdown("**Estimated timing**")
                st.write(timing_guidance)
            if guidance_source:
                st.caption(f"Guidance source: {escape(guidance_source)}")

        # Interactive Project Assistant for This Inspection
        with st.expander("💬 Ask IntelliFresh AI Assistant About This Result", expanded=False):
            st.caption(
                "Ask about the model output and general storage guidance. The app cannot assess food safety."
            )
            user_question = st.text_input("Your question about this produce inspection:", placeholder="e.g. Can I store this next to ripe bananas at 20°C?", key="assistant_question")
            if st.button("Ask Assistant", key="btn_ask_assistant"):
                if user_question.strip():
                    from services.gemini_service import answer_inspection_question
                    context_data = {
                        "fruit": res.get("fruit", "Produce"),
                        "status": res.get("status", "Unknown"),
                        "confidence": res.get("confidence", 0),
                        "temperature": temperature,
                        "humidity": humidity,
                        "shelf_life_days": res.get("shelf_life_days"),
                    }
                    with st.spinner("IntelliFresh Assistant is reviewing inspection context..."):
                        assistant_reply = answer_inspection_question(user_question, context_data, get_gemini_api_key())
                    st.info(assistant_reply)
                else:
                    st.warning("Please type a question before submitting.")

        # 6. Interactive Degradation Chart
        if res.get("forecast"):
            st.markdown("#### 📈 Projected Freshness Retention Curve (7 Days)")
            forecast_df = pd.DataFrame(res["forecast"]).set_index("day")
            st.line_chart(forecast_df, y="freshness")

    if st.session_state.get("inspection_history"):
        with st.expander("Recent inspections in this session", expanded=False):
            history_df = pd.DataFrame(st.session_state["inspection_history"])
            st.dataframe(history_df, hide_index=True)
            history_col1, history_col2 = st.columns(2)
            with history_col1:
                st.download_button(
                    "Download session history",
                    data=history_df.to_csv(index=False),
                    file_name="IntelliFresh_Session_History.csv",
                    mime="text/csv",
                )
            with history_col2:
                if st.button("Clear session history"):
                    st.session_state["inspection_history"] = []
                    st.rerun()


with tab_recognize:
    st.markdown("#### Recognize Produce & Count Fruits")
    if hf_produce.available:
        st.caption(
            f"Identify produce using the {len(hf_produce.labels)} labels in the loaded checkpoint, "
            "or count fruits and vegetables in an image."
        )
    else:
        st.caption("Produce identification is unavailable until its model checkpoint is loaded.")

    recognition_mode = st.segmented_control(
        "Analysis Mode",
        ["Recognize produce", "Detect & count fruit", "AI Multi-Produce Count (Any Fruit)"],
        default="Recognize produce",
        key="recognition_mode",
    )
    recognition_input_method = st.segmented_control(
        "Image Source",
        ["Upload image", "Capture with camera"],
        default="Upload image",
        key="recognition_input_method",
    )
    if recognition_input_method == "Upload image":
        recognition_upload = st.file_uploader(
            "Upload image (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="recognition_uploader",
        )
    else:
        recognition_upload = st.camera_input(
            "Capture produce photo",
            key="recognition_camera",
        )

    confidence_threshold = 0.4
    if recognition_mode == "Detect & count fruit":
        confidence_threshold = st.slider(
            "Minimum detection confidence",
            min_value=0.2,
            max_value=0.9,
            value=0.4,
            step=0.05,
            key="fruit_detection_threshold",
        )

    if recognition_upload:
        try:
            recognition_image_bytes = recognition_upload.getvalue()
            recognition_image_digest = hashlib.sha256(recognition_image_bytes).hexdigest()
            with Image.open(io.BytesIO(recognition_image_bytes)) as recognition_preview:
                st.image(
                    recognition_preview,
                    caption=f"Selected image · {recognition_preview.width} × {recognition_preview.height}",
                    alt="Image selected for produce recognition",
                    width="stretch",
                )
        except (UnidentifiedImageError, OSError):
            st.error("This file is not a valid or readable image.")
            recognition_upload = None
            recognition_image_digest = None
    else:
        recognition_image_digest = None

    if recognition_mode == "AI Multi-Produce Count (Any Fruit)":
        action_label = "Count Any Fruit/Produce (Gemini AI Vision)"
    elif recognition_mode == "Detect & count fruit":
        action_label = "Detect & Count (COCO Detector)"
    else:
        action_label = "Recognize Produce Variety"

    if st.button(action_label, type="primary", width="stretch", key="run_recognition"):
        if not recognition_upload:
            st.warning("Choose or capture an image first.")
        elif recognition_mode == "Recognize produce" and not hf_produce.available:
            st.error("Produce recognition model is unavailable.")
        else:
            try:
                with st.spinner("Analyzing image..."):
                    with Image.open(io.BytesIO(recognition_upload.getvalue())) as source_image:
                        source_image = source_image.convert("RGB")
                        if recognition_mode == "Recognize produce":
                            recognition_result = hf_produce.predict(source_image)
                            from services.gemini_service import identify_and_verify_produce
                            verified_rec = identify_and_verify_produce(
                                source_image,
                                initial_guess=recognition_result.get("produce_name", "Produce"),
                                initial_confidence=recognition_result.get("produce_confidence", 0.0),
                                gemini_api_key=get_gemini_api_key(),
                            )
                            if verified_rec.get("produce_name"):
                                recognition_result["classifier_prediction"] = recognition_result.get("produce_name")
                                recognition_result["produce_name"] = verified_rec["produce_name"]
                                recognition_result["produce_confidence"] = verified_rec["produce_confidence"]
                                recognition_result["freshness_coverage"] = verified_rec.get("freshness_coverage", "Supported")
                                recognition_result["produce_name_source"] = (
                                    "Gemini Vision second opinion"
                                    if verified_rec.get("verified_by_gemini")
                                    else "EfficientNet-B0"
                                )
                        elif recognition_mode == "Detect & count fruit":
                            annotated_image, detections = detect_and_annotate_fruits(
                                source_image,
                                confidence_threshold,
                            )
                        else:
                            from services.gemini_service import count_and_identify_produce
                            gemini_count_result = count_and_identify_produce(
                                source_image,
                                get_gemini_api_key(),
                            )

                if recognition_mode == "Recognize produce":
                    st.session_state["recognition_result"] = {
                        "mode": recognition_mode,
                        "image_digest": recognition_image_digest,
                        "result": recognition_result,
                    }
                elif recognition_mode == "Detect & count fruit":
                    st.session_state["recognition_result"] = {
                        "mode": recognition_mode,
                        "image_digest": recognition_image_digest,
                        "confidence_threshold": confidence_threshold,
                        "image": annotated_image,
                        "detections": detections,
                    }
                else:
                    st.session_state["recognition_result"] = {
                        "mode": recognition_mode,
                        "image_digest": recognition_image_digest,
                        "gemini_result": gemini_count_result,
                    }
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Recognition could not be completed ({type(exc).__name__}).")

    saved_recognition = st.session_state.get("recognition_result")
    if saved_recognition and (
        saved_recognition.get("mode") != recognition_mode
        or saved_recognition.get("image_digest") != recognition_image_digest
        or (
            recognition_mode == "Detect & count fruit"
            and saved_recognition.get("confidence_threshold") != confidence_threshold
        )
    ):
        saved_recognition = None
    if saved_recognition:
        st.markdown("---")
        if saved_recognition["mode"] == "Recognize produce":
            recognized = saved_recognition["result"]
            # Check if likely not a fruit
            if recognized.get("produce_confidence", 0) < 18.0:
                st.warning(
                    f"Low EfficientNet-B0 classifier score ({recognized['produce_confidence']:.1f}%). "
                    "Check the image and label directly."
                )
            result_col, confidence_col, scope_col = st.columns(3)
            result_col.metric("Recognized produce", recognized["produce_name"])
            confidence_col.metric("EfficientNet-B0 score", f'{recognized["produce_confidence"]:.1f}%')
            scope_col.metric("Freshness model scope", recognized["freshness_coverage"])
        elif saved_recognition["mode"] == "AI Multi-Produce Count (Any Fruit)":
            gem_res = saved_recognition.get("gemini_result", {})
            if not gem_res.get("is_produce", True):
                st.warning("⚠️ Non-Produce Detected: This image does not appear to contain fruits or vegetables.")
                st.info(gem_res.get("summary", "No recognizable produce detected in the image."))
            else:
                total_detected = gem_res.get("total_count", 0)
                st.metric("Total Produce Count", total_detected)
                st.success(gem_res.get("summary", "Produce successfully counted."))
                items = gem_res.get("produce_detected", [])
                if items:
                    st.dataframe(pd.DataFrame(items), hide_index=True)
        else:
            fruit_detections = saved_recognition["detections"]
            annotated_image = saved_recognition["image"]
            total_detected = len(fruit_detections)
            st.metric("Fruit items detected", total_detected)
            st.image(
                annotated_image,
                caption="Detected fruit bounding boxes",
                width="stretch",
            )
            if fruit_detections:
                detections_df = pd.DataFrame(fruit_detections)
                counts_df = (
                    detections_df.groupby("Fruit", as_index=False)
                    .size()
                    .rename(columns={"size": "Count"})
                )
                count_col, detail_col = st.columns([1, 1.5])
                with count_col:
                    st.markdown("**Count by fruit**")
                    st.dataframe(counts_df, hide_index=True)
                with detail_col:
                    st.markdown("**Detected items**")
                    st.dataframe(detections_df[["Fruit", "Confidence (%)"]], hide_index=True)
                st.download_button(
                    "Download detection results",
                    data=detections_df.to_csv(index=False),
                    file_name="IntelliFresh_Fruit_Detections.csv",
                    mime="text/csv",
                    key="download_fruit_detections",
                )
            else:
                st.info("No supported fruit detected by Faster R-CNN above this threshold.")
                st.caption("Tip: Select 'AI Multi-Produce Count (Any Fruit)' above to count any fruit or vegetable.")

# ==============================================================================
# TAB 2: Batch Crate QC
# ==============================================================================
with tab_batch:
    st.markdown("#### Batch review")
    st.caption("Review and export results for up to 30 images. Batch conditions start from the sidebar profile.")

    batch_col1, batch_col2 = st.columns(2)
    batch_temp = batch_col1.number_input("Crate Storage Temperature (°C)", -5.0, 45.0, float(temperature), step=0.5, key="b_t")
    batch_hum = batch_col2.number_input("Crate Relative Humidity (%)", 15.0, 95.0, float(humidity), step=1.0, key="b_h")

    batch_files = st.file_uploader(
        "Upload crate produce images (Max 30 items per batch)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_uploader"
    )
    include_batch_filenames = st.checkbox(
        "Include original filenames in batch results",
        value=False,
        help="Off by default so personal or identifying filenames are not repeated in the results or export.",
    )

    if batch_files:
        st.caption(f"📁 {len(batch_files)} items queued for bulk inspection.")
        if len(batch_files) > 30:
            st.warning("A batch can contain at most 30 images. Remove extra files to continue.")

    if st.button(
        "Analyze crate batch",
        type="primary",
        disabled=(
            not batch_files
            or len(batch_files) > 30
            or selected_inference_mode == "unavailable_multimodal"
        ),
        width="stretch",
    ):
        progress_bar = st.progress(0)
        batch_rows = []

        for idx, file in enumerate(batch_files):
            try:
                out = run_uploaded(file, batch_temp, batch_hum, selected_inference_mode)
                batch_rows.append({
                    "Filename": file.name if include_batch_filenames else f"Item {idx + 1:02d}",
                    "Produce": out["fruit"],
                    "Status": out["status"],
                    "Quality Score (%)": out["freshness_score"],
                    "Confidence (%)": out["confidence"],
                    "Shelf Life (Days)": out["shelf_life_days"],
                    "Action": (
                        "Review manually"
                        if out.get("model_mode") in {
                            "visual_prototype",
                            "MobileNetV2 freshness-only classifier",
                        }
                        else
                        "Accept / Export" if out["status"].lower() == "fresh"
                        else "Reject / Discard"
                    )
                })
            except Exception as e:
                batch_rows.append({
                    "Filename": file.name,
                    "Produce": "Error",
                    "Status": "Failed",
                    "Quality Score (%)": None,
                    "Confidence (%)": None,
                    "Shelf Life (Days)": None,
                    "Action": f"Analysis failed ({type(e).__name__})"
                })
            progress_bar.progress((idx + 1) / len(batch_files))

        st.session_state["last_batch"] = pd.DataFrame(batch_rows)

    if "last_batch" in st.session_state:
        batch_df = st.session_state["last_batch"]
        st.markdown("### 📊 Batch QC Inspection Summary")
        total_items = len(batch_df)
        fresh_items = int((batch_df["Status"].str.lower() == "fresh").sum())
        failed_items = int((batch_df["Status"].str.lower() == "failed").sum())
        other_items = total_items - fresh_items - failed_items
        summary_cols = st.columns(4)
        summary_cols[0].metric("Images analyzed", total_items)
        summary_cols[1].metric("Fresh", fresh_items)
        summary_cols[2].metric("Needs review", other_items)
        summary_cols[3].metric("Failed", failed_items)

        status_filter = st.selectbox(
            "Filter batch results",
            ["All results", "Fresh", "Not fresh", "Failed"],
            key="batch_status_filter",
        )
        if status_filter == "Fresh":
            visible_batch = batch_df[batch_df["Status"].str.lower() == "fresh"]
        elif status_filter == "Not fresh":
            visible_batch = batch_df[
                ~batch_df["Status"].str.lower().isin(["fresh", "failed"])
            ]
        elif status_filter == "Failed":
            visible_batch = batch_df[batch_df["Status"].str.lower() == "failed"]
        else:
            visible_batch = batch_df

        st.dataframe(visible_batch, hide_index=True)
        if failed_items:
            st.warning(f"{failed_items} image(s) could not be analyzed. Sensitive error details are hidden.")

        batch_chart_button_col, batch_export_col = st.columns([1, 2])
        with batch_chart_button_col:
            if st.button(
                "📊 Show batch quality chart",
                key="toggle_batch_chart",
                width="stretch",
            ):
                st.session_state["show_batch_chart"] = not st.session_state.get("show_batch_chart", False)
        if st.session_state.get("show_batch_chart"):
            chart_data = batch_df.copy()
            chart_data["Quality Score (%)"] = pd.to_numeric(
                chart_data["Quality Score (%)"], errors="coerce"
            )
            chart_data = chart_data.dropna(subset=["Quality Score (%)"])
            if chart_data.empty:
                st.info("No quality scores are available to chart.")
            else:
                st.bar_chart(
                    chart_data.set_index("Filename")[["Quality Score (%)"]],
                    y="Quality Score (%)",
                )

        # Batch Download CSV
        with batch_export_col:
            st.download_button(
                "📥 Download Batch Inspection CSV",
                data=batch_df.to_csv(index=False),
                file_name="IntelliFresh_Batch_QC_Report.csv",
                mime="text/csv",
                width="stretch",
            )

        # AI Batch QC Executive Assessment
        st.markdown("#### 🤖 Executive Batch Summary & Guidance")
        from services.gemini_service import generate_batch_summary
        batch_summary_text = generate_batch_summary(
            batch_df.to_dict(orient="records"),
            batch_temp,
            batch_hum,
            get_gemini_api_key(),
        )
        st.info(batch_summary_text)

# Model performance
with tab_metrics:
    st.markdown("#### Model Performance & Evaluation Metrics")
    artifacts_dir = Path(__file__).resolve().parent / "artifacts" / "freshness"
    metrics_path = artifacts_dir / "baseline_validation.json"
    history_path = artifacts_dir / "history.json"
    if history_path.exists():
        try:
            with history_path.open(encoding="utf-8") as history_file:
                history_summary = pd.DataFrame(json.load(history_file))
            required_history_columns = {"epoch", "validation_accuracy", "validation_macro_f1"}
            if not history_summary.empty and required_history_columns.issubset(history_summary.columns):
                last_recorded_epoch = history_summary.iloc[-1]
                st.markdown("##### Final Training Validation")
                validation_accuracy_col, validation_f1_col = st.columns(2)
                validation_accuracy_col.metric(
                    "Validation accuracy",
                    f"{float(last_recorded_epoch['validation_accuracy']) * 100:.2f}%",
                )
                validation_f1_col.metric(
                    "Validation Macro F1",
                    f"{float(last_recorded_epoch['validation_macro_f1']) * 100:.2f}%",
                )
        except (OSError, ValueError, TypeError) as exc:
            st.warning(f"Saved training history could not be displayed ({type(exc).__name__}).")

    if metrics_path.exists():
        try:
            with metrics_path.open(encoding="utf-8") as metrics_file:
                validation = json.load(metrics_file)
            per_class = validation.get("per_class", {})
            matrix = validation.get("confusion_matrix")
            if not isinstance(matrix, list) or len(matrix) != 2 or any(
                not isinstance(row, list) or len(row) != 2 for row in matrix
            ):
                raise ValueError("Expected a 2-by-2 Fresh/Stale confusion matrix.")

            fresh_correct = int(matrix[0][0])
            fresh_missed = int(matrix[0][1])
            stale_as_fresh = int(matrix[1][0])
            stale_correct = int(matrix[1][1])
            actual_fresh = fresh_correct + fresh_missed
            actual_stale = stale_as_fresh + stale_correct
            predicted_fresh = fresh_correct + stale_as_fresh
            sample_count = actual_fresh + actual_stale
            correct_count = fresh_correct + stale_correct
            stale_missed_rate = stale_as_fresh / actual_stale * 100 if actual_stale else 0.0

            fresh_prec = float(per_class["Fresh"]["precision"]) * 100
            stale_rec = float(per_class["Stale"]["recall"]) * 100
            acc_val = float(validation["accuracy"]) * 100
            macro_f1 = float(validation["macro_f1"]) * 100

            with st.expander("Baseline validation metrics", expanded=False):
                st.markdown(
                    f"""
                    <div class="performance-card-grid">
                        <div class="performance-card">
                            <div class="performance-card-label">Fresh Prediction Precision</div>
                            <div class="performance-card-value" style="color:#16a34a;">{fresh_prec:.2f}%</div>
                            <div class="performance-card-note">{fresh_correct:,} of {predicted_fresh:,} Fresh predictions were labeled Fresh</div>
                        </div>
                        <div class="performance-card">
                            <div class="performance-card-label">Stale Recall</div>
                            <div class="performance-card-value" style="color:#ea580c;">{stale_rec:.2f}%</div>
                            <div class="performance-card-note">{stale_correct:,} of {actual_stale:,} labeled Stale were detected; {stale_as_fresh:,} ({stale_missed_rate:.2f}%) were classified Fresh</div>
                        </div>
                        <div class="performance-card">
                            <div class="performance-card-label">Overall Accuracy</div>
                            <div class="performance-card-value">{acc_val:.2f}%</div>
                            <div class="performance-card-note">{correct_count:,} of {sample_count:,} predictions matched the saved labels</div>
                        </div>
                        <div class="performance-card">
                            <div class="performance-card-label">Macro F1 Score</div>
                            <div class="performance-card-value">{macro_f1:.2f}%</div>
                            <div class="performance-card-note">Mean of the Fresh and Stale class F1 scores</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            class_rows = []
            for class_name in ("Fresh", "Stale"):
                class_metrics = per_class.get(class_name)
                if class_metrics:
                    class_rows.append({
                        "Class": class_name,
                        "Precision (%)": round(float(class_metrics["precision"]) * 100, 2),
                        "Recall (%)": round(float(class_metrics["recall"]) * 100, 2),
                        "F1 (%)": round(float(class_metrics["f1-score"]) * 100, 2),
                        "Samples": int(class_metrics["support"]),
                    })
            st.markdown("##### Explore Results & Diagnostics")
            accuracy_button_col, class_button_col, matrix_button_col = st.columns(3)
            accuracy_visible = st.session_state.get("show_accuracy_graph", False)
            if accuracy_button_col.button(
                "Hide accuracy graph" if accuracy_visible else "📈 Show saved training history",
                key="toggle_accuracy_graph",
                disabled=not history_path.exists(),
                width="stretch",
            ):
                st.session_state["show_accuracy_graph"] = not accuracy_visible
            if class_button_col.button(
                "Hide class metrics" if st.session_state.get("show_class_metrics") else "🎯 Class precision & recall",
                key="toggle_class_metrics",
                disabled=not class_rows,
                width="stretch",
            ):
                st.session_state["show_class_metrics"] = not st.session_state.get("show_class_metrics", False)
            if matrix_button_col.button(
                "Hide confusion matrix" if st.session_state.get("show_confusion_matrix") else f"🧩 Confusion matrix ({sample_count:,} samples)",
                key="toggle_confusion_matrix",
                disabled=not matrix or len(matrix) != 2,
                width="stretch",
            ):
                st.session_state["show_confusion_matrix"] = not st.session_state.get("show_confusion_matrix", False)

            if class_rows and st.session_state.get("show_class_metrics"):
                st.markdown("##### Class performance")
                class_df = pd.DataFrame(class_rows)
                st.dataframe(class_df, hide_index=True)
                class_chart_data = class_df.melt(
                    id_vars="Class",
                    value_vars=["Precision (%)", "Recall (%)", "F1 (%)"],
                    var_name="Metric",
                    value_name="Score (%)",
                )
                class_chart = (
                    alt.Chart(class_chart_data)
                    .mark_bar(cornerRadiusEnd=6)
                    .encode(
                        x=alt.X("Score (%):Q", title="Score", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Class:N", title=None, sort=["Fresh", "Stale"]),
                        color=alt.Color(
                            "Metric:N",
                            scale=alt.Scale(
                                domain=["Precision (%)", "Recall (%)", "F1 (%)"],
                                range=["#f07850", "#7655d5", "#21a6a2"],
                            ),
                            legend=alt.Legend(orient="top"),
                        ),
                        xOffset="Metric:N",
                        tooltip=["Class:N", "Metric:N", alt.Tooltip("Score (%):Q", format=".2f")],
                    )
                    .properties(height=220, background="#ffffff")
                    .configure_axis(
                        labelColor="#51475c",
                        titleColor="#40334e",
                        gridColor="#eee8f5",
                    )
                    .configure_legend(labelColor="#51475c", title=None)
                    .configure_view(stroke=None)
                )
                st.altair_chart(
                    class_chart,
                    alt="Precision, recall, and F1 scores for Fresh and Stale produce.",
                )

            if matrix and len(matrix) == 2 and st.session_state.get("show_confusion_matrix"):
                matrix_col, explanation_col = st.columns([1.2, 1])
                with matrix_col:
                    st.markdown("##### Confusion matrix")
                    matrix_df = pd.DataFrame(
                        matrix,
                        index=["Actual fresh", "Actual stale"],
                        columns=["Predicted fresh", "Predicted stale"],
                    )
                    st.dataframe(matrix_df)
                with explanation_col:
                    st.markdown("##### How to read it")
                    st.write("Rows are the actual class; columns are the model prediction.")
                    st.caption(
                        f"Correct fresh: {matrix[0][0]:,} · Fresh classified stale: {matrix[0][1]:,}"
                    )
                    st.caption(
                        f"Stale classified fresh: {matrix[1][0]:,} · Correct stale: {matrix[1][1]:,}"
                    )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(
                f"Saved validation metrics could not be displayed ({type(exc).__name__}). "
                "Check the validation JSON artifact."
            )
    else:
        st.info("No saved validation metrics are available yet. Train or evaluate a model to populate this panel.")

    if history_path.exists():
        try:
            with history_path.open(encoding="utf-8") as history_file:
                training_history = pd.DataFrame(json.load(history_file))
            if not training_history.empty and {"epoch", "validation_accuracy", "validation_macro_f1"}.issubset(training_history.columns):
                if st.session_state.get("show_accuracy_graph"):
                    st.markdown("##### Validation accuracy by epoch")
                    history_chart = (
                        training_history.set_index("epoch")[
                            ["validation_accuracy", "validation_macro_f1"]
                        ].rename(columns={
                            "validation_accuracy": "Validation accuracy",
                            "validation_macro_f1": "Validation macro F1",
                        }) * 100
                    )
                    accuracy_chart_data = (
                        history_chart.rename_axis("Epoch")
                        .reset_index()
                        .melt(id_vars="Epoch", var_name="Metric", value_name="Score (%)")
                    )
                    low_score = max(0, math.floor(accuracy_chart_data["Score (%)"].min() - 1))
                    high_score = min(100, math.ceil(accuracy_chart_data["Score (%)"].max() + 1))
                    accuracy_chart = (
                        alt.Chart(accuracy_chart_data)
                        .mark_line(point=True, strokeWidth=3)
                        .encode(
                            x=alt.X(
                                "Epoch:Q",
                                title="Training epoch",
                                axis=alt.Axis(format="d", tickMinStep=1),
                            ),
                            y=alt.Y(
                                "Score (%):Q",
                                title="Validation score",
                                scale=alt.Scale(domain=[low_score, high_score]),
                                axis=alt.Axis(labelExpr="datum.value + '%'"),
                            ),
                            color=alt.Color(
                                "Metric:N",
                                scale=alt.Scale(
                                    domain=["Validation accuracy", "Validation macro F1"],
                                    range=["#ed684f", "#7052c4"],
                                ),
                                legend=alt.Legend(orient="top"),
                            ),
                            tooltip=[
                                alt.Tooltip("Epoch:Q", format=".0f"),
                                "Metric:N",
                                alt.Tooltip("Score (%):Q", format=".2f"),
                            ],
                        )
                        .properties(height=340, background="#ffffff")
                        .configure_axis(
                            labelColor="#51475c",
                            titleColor="#40334e",
                            gridColor="#eee8f5",
                        )
                        .configure_legend(labelColor="#51475c", title=None)
                        .configure_view(stroke=None)
                    )
                    st.altair_chart(
                        accuracy_chart,
                        alt="Validation accuracy and macro F1 by training epoch.",
                    )
                if st.download_button(
                    "⬇️ Download training history",
                    data=training_history.to_csv(index=False),
                    file_name="IntelliFresh_Validation_History.csv",
                    mime="text/csv",
                    key="download_training_history",
                ):
                    st.toast("Training history download is ready.")
        except (OSError, ValueError, TypeError) as exc:
            st.warning(f"Saved training history could not be displayed ({type(exc).__name__}).")

# ==============================================================================
# TAB 5: Architecture & Dataset Sources
# ==============================================================================
with tab_arch:
    st.markdown("#### Architecture & Data Sources")
    st.caption(
        "The inspection workflow combines image classification, environmental context, explainability, and "
        "shelf-life estimation."
    )

    st.markdown("##### Operational inspection")
    operational_col, life_col = st.columns(2)
    with operational_col:
        st.markdown("""
        - **MobileNetV2:** predicts the image label Fresh or Stale.
        - **EfficientNet-B0:** identifies produce from its checkpoint label list when that model is loaded.
        - **Gemini Vision:** can provide an additional opinion for borderline freshness results.
        """)
    with life_col:
        st.markdown("""
        - **Dual Vision AI mode (Recommended):** Combines EfficientNet-B0 (76 produce types) and MobileNetV2 (Fresh/Stale) to calculate dynamic shelf-life using environmental factors.
        - **MobileNetV2-only mode:** Focuses on standalone visual freshness classification (Fresh/Stale).
        """)

    st.markdown("##### Shelf-life estimate, in simple terms")
    st.markdown("""
    - **Start with the produce:** use its typical shelf-life baseline (7 days if no baseline is available).
    - **Adjust for storage:** a lower freshness score, temperatures above 20°C, or humidity farther from 65% reduce the estimate.
    - **Show remaining days:** the result is kept between 0.1 and 60 days.
    """)

    st.markdown("---")
    st.markdown("##### Dual Vision AI Operational Architecture")
    st.markdown(
        "In production, IntelliFresh AI runs **Dual Vision AI**: **EfficientNet-B0** identifies produce varieties across 76 classes, "
        "while **MobileNetV2** classifies visual freshness as Fresh or Stale. The combined predictions feed into a deterministic "
        "biological shelf-life heuristic calibrated by ambient temperature and relative humidity."
    )
    st.markdown("""
    ```
    Image (224 × 224 RGB) ─┬─► EfficientNet-B0 ─► Produce ID (76 classes) ──┐
                           └─► MobileNetV2    ─► Freshness (Fresh/Stale) ───┼─► Deterministic Shelf-Life Heuristic
    Temperature + Humidity (Ambient) ───────────────────────────────────────┘   (Produce Baseline × F_fresh × F_temp × F_humidity)
    ```
    """)
    arch_specs = pd.DataFrame([
        {"Component": "Produce Classifier", "Specification": "EfficientNet-B0 (224 × 224 RGB)", "Role": "Identifies produce across 76 varieties"},
        {"Component": "Freshness Classifier", "Specification": "MobileNetV2 (224 × 224 RGB)", "Role": "Evaluates visual Fresh vs Stale condition"},
        {"Component": "Object Detector", "Specification": "Faster R-CNN MobileNetV3-Large FPN", "Role": "Detects and counts supported fruits"},
        {"Component": "Shelf-Life Heuristic", "Specification": "Non-linear biological formula", "Role": "Calculates remaining days using baseline, decay & ambient T/H"},
        {"Component": "Explainability", "Specification": "Grad-CAM (layer features)", "Role": "Highlights image regions influencing freshness prediction"},
        {"Component": "Decision Support", "Specification": "Google Gemini Vision API", "Role": "Contextual storage recommendations & borderline audit"},
    ])
    st.dataframe(arch_specs, hide_index=True)

    st.markdown("---")
    st.markdown("##### Dataset and model overview")
    data_col1, data_col2 = st.columns(2)
    with data_col1:
        label_summary = (
            f"{produce_label_count} configured produce classes"
            if produce_label_count is not None
            else "Classes are defined by the classifier label list"
        )
        st.markdown(f"""
        **Operational image models**
        - Freshness labels: Fresh / Stale.
        - Produce classifier: {label_summary}.
        - Object detector: Apple, Banana, Orange localization and counts.
        """)
    with data_col2:
        st.markdown("""
        **Freshness44 image dataset**
        - Selected distinct images for Fresh / Stale classification.
        - Stratified Group Split: 80% training / 10% validation / 10% testing.
        - ImageNet channel normalization ($224 \\times 224$).
        """)

