"""
FDM 3D Printing – ML Dashboard
Run:  streamlit run dashboard.py
Design: Flat pastel light theme, zero gradients, Inter font, scientific palette.
"""

import os, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FDM 3D Print Quality Predictor",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>◈</text></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# DESIGN TOKENS  –  Single source of truth, zero gradients
# ══════════════════════════════════════════════════════════════════════════════
PRIMARY          = "#526C91"
PRIMARY_HOVER    = "#405878"
PRIMARY_SOFT     = "#EAF0F7"
SECONDARY        = "#5C9690"
SECONDARY_SOFT   = "#E7F2EF"
ACCENT_LAVENDER  = "#A89CC8"
ACCENT_SAGE      = "#94B49A"
ACCENT_ROSE      = "#D69AA5"
ACCENT_AMBER     = "#D6AD70"
BG_MAIN          = "#FFFFFF"
BG_SECONDARY     = "#F0F2F5"
SURFACE          = "#FFFFFF"
SIDEBAR_BG       = "#FFFFFF"
TEXT_PRIMARY     = "#263445"
TEXT_SECONDARY   = "#637083"
TEXT_MUTED       = "#8993A2"
TEXT_DISABLED    = "#A8B0BA"
BORDER           = "#E1E6EC"
BORDER_STRONG    = "#D1D9E2"
STATUS_SUCCESS   = "#6D9F83"
STATUS_WARNING   = "#D1A45E"
STATUS_ERROR     = "#C97F83"
STATUS_INFO      = "#7798C4"

# Scientific chart palette — colourblind-conscious, muted, ordered by contrast
CHART_COLORS = [
    "#526C91",  # Muted blue       (primary)
    "#5C9690",  # Muted teal
    "#A89CC8",  # Lavender
    "#D6AD70",  # Muted amber
    "#D69AA5",  # Dusty rose
    "#94B49A",  # Sage green
    "#7C91AA",  # Steel blue
    "#B7A28A",  # Muted taupe
]

# Per-material colours — harmonised with chart palette
MATERIAL_PALETTE = {
    "PLA+":            "#526C91",
    "PLA":             "#7C91AA",
    "PLA phosphorus":  "#5C9690",
    "PETG":            "#94B49A",
    "PP":              "#D6AD70",
    "TPU":             "#D69AA5",
    "ABS":             "#A89CC8",
    "PLA-CF":          "#405878",
    "rPET":            "#6D9F83",
    "PLA-transparent": "#7798C4",
}

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS  –  Inter font, flat surfaces, zero gradients
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

<style>
/* ── Design tokens ──────────────────────────────────────────────────── */
:root {{
    --primary:          {PRIMARY};
    --primary-hover:    {PRIMARY_HOVER};
    --primary-soft:     {PRIMARY_SOFT};
    --secondary:        {SECONDARY};
    --secondary-soft:   {SECONDARY_SOFT};
    --accent-amber:     {ACCENT_AMBER};
    --accent-lavender:  {ACCENT_LAVENDER};
    --accent-sage:      {ACCENT_SAGE};
    --accent-rose:      {ACCENT_ROSE};
    --bg:               {BG_MAIN};
    --bg-secondary:     {BG_SECONDARY};
    --surface:          {SURFACE};
    --sidebar-bg:       {SIDEBAR_BG};
    --text-primary:     {TEXT_PRIMARY};
    --text-secondary:   {TEXT_SECONDARY};
    --text-muted:       {TEXT_MUTED};
    --border:           {BORDER};
    --border-strong:    {BORDER_STRONG};
    --success:          {STATUS_SUCCESS};
    --warning:          {STATUS_WARNING};
    --error:            {STATUS_ERROR};
    --info:             {STATUS_INFO};
    --radius-sm:        0px;
    --radius-md:        0px;
    --radius-lg:        0px;
    --shadow-card:      0 1px 4px rgba(38, 52, 69, 0.06), 0 0 0 1px {BORDER};
    --shadow-card-hover:0 3px 10px rgba(38, 52, 69, 0.09), 0 0 0 1px {BORDER_STRONG};
    --transition:       150ms ease;
    --font-ui:          'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-heading:     'Manrope', 'Inter', sans-serif;
    --font-mono:        'JetBrains Mono', 'Fira Code', monospace;
}}

/* ── Global reset & base ─────────────────────────────────────────────── */
*, *::before, *::after {{ box-sizing: border-box; }}

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stBottom"],
[data-testid="stBottom"] > div {{
    background-color: #FFFFFF !important;
    color: var(--text-primary);
    font-family: var(--font-ui);
    font-size: 15px;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
}}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebarHeader"],
[data-testid="stSidebar"] > div {{
    background-color: #FFFFFF !important;
    border-right: 1px solid var(--border) !important;
}}
[data-testid="stSidebar"] > div:first-child {{
    padding-top: 0 !important;
}}
[data-testid="stSidebar"] * {{
    color: var(--text-primary) !important;
}}
[data-testid="stSidebar"] .stRadio label {{
    color: var(--text-secondary) !important;
    font-size: 0.9rem;
    font-weight: 500;
}}
[data-testid="stSidebar"] .stRadio div[data-testid="stMarkdownContainer"] p {{
    color: var(--text-secondary) !important;
}}

/* ── Main content padding ────────────────────────────────────────────── */
.block-container {{
    padding: 4.5rem 2.5rem 3rem !important;
    max-width: 1400px;
}}

/* ── Typography ──────────────────────────────────────────────────────── */
h1, h2, h3, h4 {{
    font-family: var(--font-heading);
    color: var(--text-primary);
    line-height: 1.25;
    font-weight: 700;
    margin: 0;
}}

/* ── Custom page title ───────────────────────────────────────────────── */
.page-title {{
    font-family: var(--font-heading);
    font-size: clamp(24px, 2.4vw, 36px);
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.5px;
    line-height: 1.2;
    margin-bottom: 4px;
}}
.page-subtitle {{
    font-size: clamp(13px, 1.1vw, 15px);
    color: var(--text-secondary);
    font-weight: 400;
    margin-bottom: 28px;
    line-height: 1.5;
}}

/* ── Section header ──────────────────────────────────────────────────── */
.section-header {{
    font-family: var(--font-heading);
    font-size: clamp(14px, 1.1vw, 16px);
    font-weight: 700;
    color: var(--text-primary);
    border-left: 3px solid var(--primary);
    padding-left: 10px;
    margin: 24px 0 12px 0;
    line-height: 1.4;
}}

/* ── KPI / Metric cards ──────────────────────────────────────────────── */
.metric-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 18px 20px;
    margin: 0;
    box-shadow: 0 1px 3px rgba(38,52,69,0.05);
    transition: box-shadow var(--transition), border-color var(--transition);
    height: 100%;
}}
.metric-card:hover {{
    box-shadow: 0 3px 10px rgba(38,52,69,0.08);
    border-color: var(--border-strong);
}}
.metric-card .mc-label {{
    font-size: 11px;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.7px;
    margin-bottom: 6px;
    font-family: var(--font-ui);
}}
.metric-card .mc-value {{
    font-family: var(--font-heading);
    font-size: clamp(22px, 2vw, 30px);
    font-weight: 700;
    color: var(--primary);
    line-height: 1.1;
}}
.metric-card .mc-sub {{
    font-size: 12px;
    color: var(--text-muted);
    margin-top: 4px;
    font-weight: 400;
}}

/* ── Sidebar brand block ─────────────────────────────────────────────── */
.sidebar-brand {{
    padding: 24px 16px 20px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
}}
.sidebar-brand .sb-mark {{
    font-size: 22px;
    color: var(--primary);
    font-weight: 800;
    letter-spacing: -0.5px;
    font-family: var(--font-heading);
    line-height: 1;
    margin-bottom: 4px;
}}
.sidebar-brand .sb-name {{
    font-size: 13px;
    font-weight: 600;
    color: var(--text-primary);
    font-family: var(--font-ui);
}}
.sidebar-brand .sb-desc {{
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 2px;
}}

/* ── Sidebar info block ──────────────────────────────────────────────── */
.sidebar-info {{
    background: var(--primary-soft);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 14px 16px;
    margin: 12px 0;
    font-size: 12px;
    color: var(--text-secondary);
    line-height: 1.65;
}}
.sidebar-info .si-label {{
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--primary);
    margin-bottom: 3px;
    display: block;
}}

/* ── Tabs ────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 4px;
    gap: 2px;
    box-shadow: none;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 0px !important;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: 500;
    color: var(--text-secondary);
    background: transparent;
    border: none;
    transition: background var(--transition), color var(--transition);
    font-family: var(--font-ui);
}}
.stTabs [data-baseweb="tab"]:hover {{
    background: var(--bg-secondary);
    color: var(--text-primary);
}}
.stTabs [aria-selected="true"] {{
    background: var(--primary) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}}
.stTabs [data-baseweb="tab-panel"] {{
    padding-top: 20px;
}}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton > button {{
    background-color: var(--primary) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--primary) !important;
    border-radius: var(--radius-sm) !important;
    padding: 9px 28px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    font-family: var(--font-ui) !important;
    box-shadow: none !important;
    transition: background-color var(--transition), border-color var(--transition) !important;
}}
.stButton > button:hover {{
    background-color: var(--primary-hover) !important;
    border-color: var(--primary-hover) !important;
    box-shadow: none !important;
    transform: none !important;
}}
.stButton > button:active {{
    background-color: {PRIMARY_HOVER} !important;
}}

/* ── Inputs & widgets ────────────────────────────────────────────────── */
[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-ui) !important;
    font-size: 14px !important;
    transition: border-color var(--transition) !important;
}}
[data-baseweb="select"] > div:focus-within,
[data-testid="stNumberInput"] input:focus,
[data-testid="stTextInput"] input:focus {{
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(82,108,145,0.12) !important;
    outline: none !important;
}}

/* Slider track */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
    background-color: var(--primary) !important;
    border: 2px solid var(--surface) !important;
    box-shadow: 0 0 0 1px var(--primary) !important;
}}
[data-testid="stSlider"] [data-baseweb="slider"] div[class*="Track"] {{
    background-color: var(--border-strong) !important;
}}

/* Radio buttons */
[data-testid="stRadio"] label {{
    font-size: 13px !important;
    color: var(--text-secondary) !important;
    font-family: var(--font-ui) !important;
}}

/* ── File uploader ───────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {{
    background: var(--surface);
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius-md);
    padding: 8px;
}}

/* ── DataFrames ──────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {{
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    overflow: hidden;
}}
[data-testid="stDataFrame"] table th {{
    background: var(--bg-secondary) !important;
    color: var(--text-secondary) !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}
[data-testid="stDataFrame"] table td {{
    color: var(--text-primary) !important;
    font-size: 13px !important;
    font-family: var(--font-mono) !important;
}}

/* ── Alert boxes ─────────────────────────────────────────────────────── */
[data-testid="stAlert"] {{
    border-radius: var(--radius-md) !important;
    border-width: 1px !important;
    font-size: 13.5px !important;
    font-family: var(--font-ui) !important;
}}

/* ── Plotly chart containers ─────────────────────────────────────────── */
[data-testid="stPlotlyChart"] {{
    border-radius: var(--radius-md);
    overflow: hidden;
    border: 1px solid var(--border);
    background: var(--surface);
}}

/* ── Dividers ────────────────────────────────────────────────────────── */
hr {{
    border: none;
    border-top: 1px solid var(--border);
    margin: 20px 0;
}}

/* ── Caption / helper text ───────────────────────────────────────────── */
[data-testid="stCaptionContainer"] p {{
    color: var(--text-muted) !important;
    font-size: 12px !important;
    font-family: var(--font-ui) !important;
}}

/* ── Predict result card ─────────────────────────────────────────────── */
.predict-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 18px 20px;
    margin: 0;
    transition: box-shadow var(--transition), border-color var(--transition);
}}
.predict-card:hover {{
    box-shadow: 0 3px 10px rgba(38,52,69,0.08);
    border-color: var(--border-strong);
}}
.predict-card .pc-symbol {{
    font-family: var(--font-mono);
    font-size: 13px;
    font-weight: 500;
    color: var(--secondary);
    background: var(--secondary-soft);
    display: inline-block;
    padding: 2px 8px;
    border-radius: 0px;
    margin-bottom: 8px;
    letter-spacing: 0.5px;
}}
.predict-card .pc-label {{
    font-size: 11px;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.7px;
    margin-bottom: 6px;
}}
.predict-card .pc-value {{
    font-family: var(--font-heading);
    font-size: clamp(20px, 1.8vw, 26px);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.1;
}}
.predict-card .pc-unit {{
    font-size: 13px;
    color: var(--text-secondary);
    font-weight: 400;
    margin-left: 4px;
}}
.predict-card .pc-r2 {{
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid var(--border);
    font-family: var(--font-mono);
}}

/* ── Config summary table ────────────────────────────────────────────── */
.config-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
}}
.config-table td {{
    padding: 7px 0;
    border-bottom: 1px solid var(--border);
}}
.config-table td:first-child {{
    color: var(--text-secondary);
    font-weight: 500;
    width: 48%;
}}
.config-table td:last-child {{
    color: var(--text-primary);
    font-weight: 600;
    font-family: var(--font-mono);
    font-size: 13px;
    text-align: right;
}}
.config-table tr:last-child td {{
    border-bottom: none;
}}

/* ── Reference range row ─────────────────────────────────────────────── */
.ref-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12.5px;
    padding: 6px 0;
    border-bottom: 1px solid var(--border);
    color: var(--text-secondary);
}}
.ref-row:last-child {{ border-bottom: none; }}
.ref-row .ref-name {{
    font-weight: 600;
    color: var(--text-primary);
}}
.ref-row .ref-vals {{
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--text-muted);
}}

/* ── Methodology card ────────────────────────────────────────────────── */
.method-card {{
    background: var(--primary-soft);
    border: 1px solid var(--border);
    border-left: 3px solid var(--primary);
    border-radius: var(--radius-md);
    padding: 16px 20px;
    font-size: 14px;
    color: var(--text-secondary);
    line-height: 1.65;
}}
.method-card b {{ color: var(--text-primary); }}

/* ── Footer ──────────────────────────────────────────────────────────── */
.footer {{
    text-align: center;
    font-size: 11.5px;
    color: var(--text-muted);
    padding: 12px 0 4px;
    border-top: 1px solid var(--border);
    font-family: var(--font-ui);
}}

/* ── Expander ────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {{
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    background: var(--surface) !important;
}}

/* ── Success/error/info colour overrides ─────────────────────────────── */
[data-testid="stAlert"][data-baseweb="notification"][kind="info"] {{
    background: #EEF4FB !important;
    border-color: {STATUS_INFO} !important;
    color: {TEXT_PRIMARY} !important;
}}
[data-testid="stAlert"][data-baseweb="notification"][kind="success"] {{
    background: #EDF5F0 !important;
    border-color: {STATUS_SUCCESS} !important;
}}
[data-testid="stAlert"][data-baseweb="notification"][kind="warning"] {{
    background: #FBF5EC !important;
    border-color: {STATUS_WARNING} !important;
}}
[data-testid="stAlert"][data-baseweb="notification"][kind="error"] {{
    background: #F9EEEE !important;
    border-color: {STATUS_ERROR} !important;
}}

/* ── Scrollbar ───────────────────────────────────────────────────────── */
::-webkit-scrollbar {{ width: 6px; height: 6px; }}
::-webkit-scrollbar-track {{ background: var(--bg-secondary); border-radius: 0px; }}
::-webkit-scrollbar-thumb {{ background: var(--border-strong); border-radius: 0px; }}
::-webkit-scrollbar-thumb:hover {{ background: var(--text-disabled); }}

/* ── Retro sharp corners across all rectangular widgets & containers ──── */
.metric-card,
.predict-card,
.sidebar-info,
.method-card,
[data-testid="stFileUploader"],
[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stAlert"],
[data-testid="stDataFrame"],
[data-testid="stPlotlyChart"],
[data-testid="stExpander"],
[data-testid="stExpander"] > details,
[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="tag"],
[data-testid="stNumberInput"] > div,
[data-testid="stNumberInput"] button,
[data-testid="stTextInput"] > div,
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button,
.stTabs [data-baseweb="tab-list"],
.stTabs [data-baseweb="tab"] {{
    border-radius: 0px !important;
}}

/* ── Responsive resizable Summary Statistics + Graphs split ───────────── */
[data-testid="stHorizontalBlock"]:has(.dv-split-stats) {{
    flex-wrap: wrap !important;
    align-items: stretch !important;
    gap: 0 !important;
}}
[data-testid="stHorizontalBlock"]:has(.dv-split-stats) > [data-testid="stColumn"]:first-child {{
    min-width: min(240px, 100%) !important;
}}
[data-testid="stHorizontalBlock"]:has(.dv-split-stats) > [data-testid="stColumn"]:last-child {{
    min-width: min(500px, 100%) !important;
}}
.dv-resizer {{
    width: 14px;
    flex: 0 0 14px;
    cursor: col-resize;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
    touch-action: none;
}}
.dv-resizer::before {{
    content: "";
    width: 2px;
    height: 100%;
    background: var(--border);
    transition: background-color 150ms ease, width 150ms ease;
}}
.dv-resizer::after {{
    content: "";
    position: absolute;
    width: 4px;
    height: 36px;
    border-radius: 0px;
    background: var(--border-strong);
    transition: background-color 150ms ease;
}}
.dv-resizer:hover::before,
.dv-resizer.dragging::before {{
    background: var(--primary);
    width: 2px;
}}
.dv-resizer:hover::after,
.dv-resizer.dragging::after {{
    background: var(--primary);
}}
@media (max-width: 1100px) {{
    [data-testid="stHorizontalBlock"]:has(.dv-split-stats) > [data-testid="stColumn"] {{
        flex: 1 1 100% !important;
        max-width: 100% !important;
        width: 100% !important;
        min-width: 100% !important;
    }}
    .dv-resizer {{ display: none !important; }}
}}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PLOTLY THEME  –  White surface, light gridlines, pastel palette, no gradients
# ══════════════════════════════════════════════════════════════════════════════
PLOTLY_LAYOUT = dict(
    paper_bgcolor=SURFACE,
    plot_bgcolor=SURFACE,
    font=dict(family="Inter, -apple-system, sans-serif", color=TEXT_PRIMARY, size=12),
    margin=dict(l=44, r=20, t=48, b=40),
    colorway=CHART_COLORS,
    xaxis=dict(
        gridcolor="#E8ECF1",
        linecolor="#D5DCE4",
        zerolinecolor="#E8ECF1",
        tickfont=dict(color=TEXT_SECONDARY, size=11),
        title_font=dict(color=TEXT_SECONDARY, size=12),
    ),
    yaxis=dict(
        gridcolor="#E8ECF1",
        linecolor="#D5DCE4",
        zerolinecolor="#E8ECF1",
        tickfont=dict(color=TEXT_SECONDARY, size=11),
        title_font=dict(color=TEXT_SECONDARY, size=12),
    ),
    hoverlabel=dict(
        bgcolor=SURFACE,
        bordercolor=BORDER_STRONG,
        font=dict(family="Inter, sans-serif", size=12, color=TEXT_PRIMARY),
    ),
    legend=dict(
        bgcolor=SURFACE,
        bordercolor=BORDER,
        borderwidth=1,
        font=dict(size=11, color=TEXT_SECONDARY),
    ),
)

def apply_theme(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig

def apply_theme_polar(fig):
    fig.update_layout(**{k: v for k, v in PLOTLY_LAYOUT.items()
                         if k not in ('xaxis', 'yaxis')})
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# DATA & MODEL HELPERS
# ══════════════════════════════════════════════════════════════════════════════
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

@st.cache_resource(show_spinner="Loading models...")
def load_models():
    try:
        enc  = joblib.load(os.path.join(MODEL_DIR, 'encoders.pkl'))
        mdls = joblib.load(os.path.join(MODEL_DIR, 'models.pkl'))
        metr = joblib.load(os.path.join(MODEL_DIR, 'metrics.pkl'))
        meta = joblib.load(os.path.join(MODEL_DIR, 'meta.pkl'))
        return enc, mdls, metr, meta
    except Exception as e:
        return None, None, None, str(e)

@st.cache_data(show_spinner=False)
def load_default_data():
    path = os.path.join(os.path.dirname(__file__), "3d printing parametres dataset.xlsx")
    df = pd.read_excel(path)
    df.columns = [c.strip().replace('\u200b', '').replace('  ', ' ') for c in df.columns]
    df['Printer Type']   = df['Printer Type'].str.strip().str.lower()
    df['Material']       = df['Material'].str.strip()
    df['Infill Pattern'] = df['Infill Pattern'].str.strip().str.lower()
    pattern_map = {
        'zig zag': 'zigzag', 'triangles': 'triangles', 'grid': 'grid',
        'lines': 'lines', 'cubic': 'cubic', 'quarter cubic': 'quarter cubic',
        'cross': 'cross', 'gyroid': 'gyroid', 'cubic subdivision': 'cubic subdivision',
        'tri hexagon': 'tri-hexagon', 'lightning': 'lightning', 'cross3d': 'cross3d',
        'concentric': 'concentric', 'octet': 'octet',
    }
    df['Infill Pattern'] = df['Infill Pattern'].map(lambda x: pattern_map.get(x, x))
    return df

def clean_uploaded(df):
    df.columns = [c.strip().replace('\u200b', '').replace('  ', ' ') for c in df.columns]
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()
    return df

# ══════════════════════════════════════════════════════════════════════════════
# UI COMPONENT HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def kpi_card(label, value, sub="", color=None):
    c = color or PRIMARY
    return f"""
    <div class="metric-card">
      <div class="mc-label">{label}</div>
      <div class="mc-value" style="color:{c}">{value}</div>
      <div class="mc-sub">{sub}</div>
    </div>"""

def section(title):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)

def card_wrap(html):
    """Wrap arbitrary HTML in a surface card."""
    return f'<div class="metric-card">{html}</div>'

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-brand">
      <div class="sb-mark">FDM Predictor</div>
      <div class="sb-name">3D Print Quality Dashboard</div>
      <div class="sb-desc">ML-based mechanical property prediction</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div style='font-size:10px; font-weight:700; text-transform:uppercase; "
        f"letter-spacing:0.9px; color:{TEXT_MUTED}; padding: 0 0 6px 2px;'>Navigation</div>",
        unsafe_allow_html=True,
    )
    page = st.radio(
        "", ["Overview", "Data Visualisation", "Predict Properties"],
        label_visibility="collapsed",
    )

    st.markdown("<div style='margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sidebar-info">
      <span class="si-label">Dataset</span>
      500 FDM samples &nbsp;·&nbsp; 10 materials<br>
      14 infill patterns &nbsp;·&nbsp; 6 outputs
      <br><br>
      <span class="si-label">Model Architecture</span>
      Stacking Ensemble<br>
      GBR + RF &rarr; Ridge meta-learner<br>5-fold cross-validation
      <br><br>
      <span class="si-label">Reference</span>
      Aktepe &amp; Ergun (2026)<br>
      <i>HMQ-ES-Stack-GBR</i> &mdash; Micromachines
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown('<div class="page-title">FDM 3D Printing Quality Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Fused Deposition Modelling parameter analysis and machine learning-based mechanical property prediction</div>',
        unsafe_allow_html=True,
    )

    overview_uploaded = st.file_uploader(
        "Select an Excel file (.xlsx / .xls) to inspect its overview",
        type=["xlsx", "xls"],
        key="overview_uploader",
    )
    if overview_uploaded:
        try:
            df = pd.read_excel(overview_uploaded)
            df = clean_uploaded(df)
            if 'Printer Type' in df.columns:
                df['Printer Type'] = df['Printer Type'].astype(str).str.strip().str.lower()
            if 'Infill Pattern' in df.columns:
                df['Infill Pattern'] = df['Infill Pattern'].astype(str).str.strip().str.lower()
            st.success(f"Loaded: {overview_uploaded.name}  —  {df.shape[0]} rows × {df.shape[1]} columns")
        except Exception as e:
            st.error(f"Could not read file: {e}")
            df = load_default_data()
    else:
        df = load_default_data()
        st.info("Showing default dataset (500 samples). Select an Excel file above to view an overview of custom data.")

    enc, mdls, metr, meta = load_models()

    # ── KPI row (computed dynamically from selected Excel file) ───────────────
    num_cols_df = [c for c in df.select_dtypes(include='number').columns if 'sample' not in c.lower()]
    cat_cols_df = df.select_dtypes(include='object').columns.tolist()
    mat_count   = str(df['Material'].nunique()) if 'Material' in df.columns else str(len(cat_cols_df))
    mat_sub     = "Polymer filaments" if 'Material' in df.columns else "Categorical columns"
    inf_count   = str(df['Infill Pattern'].nunique()) if 'Infill Pattern' in df.columns else "—"
    missing_cnt = f"{int(df.isnull().sum().sum()):,}"

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.markdown(kpi_card("Total Samples",    f"{len(df):,}", f"{df.shape[1]} columns"),                unsafe_allow_html=True)
    with c2: st.markdown(kpi_card("Materials",        mat_count,      mat_sub,              SECONDARY),          unsafe_allow_html=True)
    with c3: st.markdown(kpi_card("Infill Patterns",  inf_count,      "Print geometries",   ACCENT_LAVENDER),    unsafe_allow_html=True)
    with c4: st.markdown(kpi_card("Numeric Features", str(len(num_cols_df)), "Process & output", ACCENT_AMBER),  unsafe_allow_html=True)
    with c5: st.markdown(kpi_card("Missing Values",   missing_cnt,    "Across all cells",   ACCENT_SAGE),        unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Statistical Summary (full width, immediately visible) ─────────────────
    section("Statistical Summary")
    if num_cols_df:
        st.dataframe(df[num_cols_df].describe().T.round(3), use_container_width=True, height=360)
    else:
        st.info("No numeric columns available for statistical summary.")

    section("Dataset Preview (First 15 Rows)")
    st.dataframe(df.head(15), use_container_width=True, height=260)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Model performance ─────────────────────────────────────────────────────
    section("Pre-trained Model Performance — Stacking Ensemble (GBR + RF → Ridge, 80/20 Split)")
    if metr and not isinstance(meta, str):
        targets = list(metr.keys())
        r2s     = [metr[t]['R2']  for t in targets]
        maes    = [metr[t]['MAE'] for t in targets]
        short   = {
            'Roughness AVG': 'Roughness', 'Hardness AVG': 'Hardness',
            'Peak Load (N)': 'Peak Load', 'Peak Stress (kPa)': 'Peak Stress',
            'Strain at Break (mm/mm)': 'Strain @ Break', 'Modulus (MPa)': 'Modulus',
        }
        labels = [short.get(t, t) for t in targets]

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["R² Score by Output Property", "Mean Absolute Error by Property"],
            horizontal_spacing=0.14,
        )
        # R² bars with colour encoding by score
        bar_colors_r2 = [PRIMARY if v >= 0.9 else SECONDARY if v >= 0.8 else ACCENT_AMBER for v in r2s]
        fig.add_trace(go.Bar(
            x=labels, y=r2s, name="R²",
            marker_color=bar_colors_r2,
            marker_line_width=0,
            text=[f"{v:.3f}" for v in r2s],
            textposition='outside',
            textfont=dict(size=11, color=TEXT_SECONDARY),
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=labels, y=maes, name="MAE",
            marker_color=SECONDARY,
            marker_line_width=0,
            text=[f"{v:.2f}" for v in maes],
            textposition='outside',
            textfont=dict(size=11, color=TEXT_SECONDARY),
        ), row=1, col=2)
        fig.update_yaxes(range=[0, 1.18], row=1, col=1, title_text="R² Score",
                         gridcolor="#E8ECF1", linecolor="#D5DCE4")
        fig.update_yaxes(row=1, col=2, title_text="MAE",
                         gridcolor="#E8ECF1", linecolor="#D5DCE4")
        fig.update_layout(height=360, **PLOTLY_LAYOUT)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Evaluated on a 20% hold-out test split of the 500-sample benchmark. "
            "Note: 47 missing Strain at Break values (38 PETG, 9 PP) were excluded when training that target; "
            "17 Roughness AVG entries are recorded as 0.0 µm in the source data (including all 9 rPET samples)."
        )
    else:
        st.info("Models not yet trained. Run `python train_models.py` first.")

    # ── Dataset summary charts ────────────────────────────────────────────────
    cat_chart_col = 'Material' if 'Material' in df.columns else (cat_cols_df[0] if cat_cols_df else None)
    num_chart_col = 'Modulus (MPa)' if 'Modulus (MPa)' in df.columns else (num_cols_df[0] if num_cols_df else None)

    if cat_chart_col or num_chart_col:
        col1, col2 = st.columns(2)
        with col1:
            if cat_chart_col:
                section(f"Sample Distribution by {cat_chart_col}")
                cat_counts = df[cat_chart_col].value_counts().reset_index()
                cat_counts.columns = [cat_chart_col, 'Count']
                fig = px.bar(
                    cat_counts, x=cat_chart_col, y='Count',
                    color=cat_chart_col,
                    color_discrete_map=MATERIAL_PALETTE if cat_chart_col == 'Material' else None,
                    text='Count',
                )
                fig.update_traces(textposition='outside', marker_line_width=0,
                                  textfont=dict(size=11, color=TEXT_SECONDARY))
                fig.update_layout(height=330, **PLOTLY_LAYOUT)
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Sample Count")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No categorical column found for sample distribution.")

        with col2:
            if cat_chart_col and num_chart_col:
                section(f"{num_chart_col} Distribution by {cat_chart_col}")
                fig = px.box(
                    df, x=cat_chart_col, y=num_chart_col,
                    color=cat_chart_col,
                    color_discrete_map=MATERIAL_PALETTE if cat_chart_col == 'Material' else None,
                )
                fig.update_traces(marker_size=3, line_width=1.5)
                fig.update_layout(height=330, **PLOTLY_LAYOUT)
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=num_chart_col)
                st.plotly_chart(fig, use_container_width=True)
            elif num_chart_col:
                section(f"Distribution of {num_chart_col}")
                fig = px.histogram(df, x=num_chart_col, nbins=25, color_discrete_sequence=[PRIMARY])
                fig.update_layout(height=330, **PLOTLY_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)

    # ── Correlation heatmap ───────────────────────────────────────────────────
    section("Correlation Matrix — Process Parameters vs Mechanical Properties")
    num_cols_all = [
        'Layer Thickness (mm)', 'Infill Density (%)', 'Speed (mm/s)',
        'Width (mm)', 'Thickness (mm)',
        'Roughness AVG', 'Hardness AVG', 'Peak Load (N)',
        'Peak Stress (kPa)', 'Strain at Break (mm/mm)', 'Modulus (MPa)',
    ]
    corr_cols = [c for c in num_cols_all if c in df.columns]
    if len(corr_cols) < 2:
        corr_cols = num_cols_df
    if len(corr_cols) >= 2:
        corr = df[corr_cols].corr()
        fig = px.imshow(
            corr, text_auto=".2f",
            # Perceptually uniform sequential diverging palette — no rainbow
            color_continuous_scale=[[0, "#C97F83"], [0.5, "#FFFFFF"], [1, "#526C91"]],
            zmin=-1, zmax=1, aspect="auto",
        )
        fig.update_traces(textfont=dict(size=10, color=TEXT_PRIMARY))
        fig.update_layout(height=460, **PLOTLY_LAYOUT)
        fig.update_layout(coloraxis_colorbar=dict(
            title=dict(text="r", font=dict(size=12, color=TEXT_SECONDARY)),
            tickfont=dict(size=11, color=TEXT_SECONDARY),
            thickness=12, len=0.8,
        ))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("At least two numeric columns are required to compute a correlation matrix.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Data Visualisation":
    st.markdown('<div class="page-title">Data Visualisation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Upload any compatible Excel file or use the default dataset to explore FDM process data</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload Excel file (.xlsx)", type=["xlsx", "xls"])
    if uploaded:
        try:
            df = pd.read_excel(uploaded)
            df = clean_uploaded(df)
            st.success(f"Loaded: {uploaded.name}  —  {df.shape[0]} rows × {df.shape[1]} columns")
        except Exception as e:
            st.error(f"Could not read file: {e}")
            df = load_default_data()
    else:
        df = load_default_data()
        st.info("Using default dataset (500 samples). Upload your own file above to override.")

    # ── Dataset preview ───────────────────────────────────────────────────────
    section("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True, height=258)

    # ── Drag-resizable Summary Statistics & Graphs split ──────────────────────
    col_l, col_r = st.columns([30, 70])

    with col_l:
        st.markdown('<div class="dv-split-stats" style="display:none;"></div>', unsafe_allow_html=True)
        section("Summary Statistics")
        num_df = df.select_dtypes(include='number')
        st.dataframe(num_df.describe().T.round(3), use_container_width=True, height=400)

    components.html("""
    <script>
    (function() {
        const doc = window.parent.document;
        const win = window.parent;
        const STORAGE_KEY = "fdm_dv_stats_pct";

        function initSplitter() {
            const block = doc.querySelector('[data-testid="stHorizontalBlock"]:has(.dv-split-stats)');
            if (!block) return;
            const cols = Array.from(block.children).filter(el => el.getAttribute("data-testid") === "stColumn");
            if (cols.length < 2) return;
            const colL = cols[0];
            const colR = cols[cols.length - 1];

            let resizer = block.querySelector(".dv-resizer");
            if (!resizer) {
                resizer = doc.createElement("div");
                resizer.className = "dv-resizer";
                resizer.title = "Drag to resize Summary Statistics (double-click to reset)";
                block.insertBefore(resizer, colR);
            }

            function applyLayout(pct) {
                const rect = block.getBoundingClientRect();
                if (rect.width <= 0) return;
                const clamped = Math.max(18, Math.min(100, pct));
                const leftPx = (rect.width * clamped) / 100;
                const rightPx = rect.width - leftPx - 14;

                if (win.innerWidth <= 1100 || clamped >= 80 || rightPx < 500) {
                    // Full-width stacked layout (default, or when space is limited)
                    colL.style.flex = "1 1 100%";
                    colL.style.maxWidth = "100%";
                    colR.style.flex = "1 1 100%";
                    colR.style.maxWidth = "100%";
                    resizer.style.display = "none";
                } else {
                    colL.style.flex = "0 0 calc(" + clamped + "% - 7px)";
                    colL.style.maxWidth = "calc(" + clamped + "% - 7px)";
                    colR.style.flex = "0 0 calc(" + (100 - clamped) + "% - 7px)";
                    colR.style.maxWidth = "calc(" + (100 - clamped) + "% - 7px)";
                    resizer.style.display = "flex";
                }
            }

            const saved = parseFloat(win.sessionStorage.getItem(STORAGE_KEY));
            applyLayout(isNaN(saved) ? 100 : saved);

            if (!resizer.dataset.bound) {
                resizer.dataset.bound = "1";
                let dragging = false;

                resizer.addEventListener("pointerdown", function(e) {
                    e.preventDefault();
                    dragging = true;
                    resizer.classList.add("dragging");
                    doc.body.style.cursor = "col-resize";
                    doc.body.style.userSelect = "none";
                });

                doc.addEventListener("pointermove", function(e) {
                    if (!dragging) return;
                    const rect = block.getBoundingClientRect();
                    const pct = ((e.clientX - rect.left) / rect.width) * 100;
                    const clamped = Math.max(18, Math.min(82, pct));
                    win.sessionStorage.setItem(STORAGE_KEY, clamped.toFixed(2));
                    applyLayout(clamped);
                    win.dispatchEvent(new Event("resize"));
                });

                doc.addEventListener("pointerup", function() {
                    if (!dragging) return;
                    dragging = false;
                    resizer.classList.remove("dragging");
                    doc.body.style.cursor = "";
                    doc.body.style.userSelect = "";
                    win.dispatchEvent(new Event("resize"));
                });

                resizer.addEventListener("dblclick", function() {
                    win.sessionStorage.setItem(STORAGE_KEY, "30");
                    applyLayout(30);
                    win.dispatchEvent(new Event("resize"));
                });

                win.addEventListener("resize", function() {
                    const current = parseFloat(win.sessionStorage.getItem(STORAGE_KEY));
                    applyLayout(isNaN(current) ? 30 : current);
                });
            }
        }

        setTimeout(initSplitter, 120);
    })();
    </script>
    """, height=0)

    with col_r:
        vt1, vt2, vt3, vt4, vt5 = st.tabs([
            "Distributions", "Parameter Effects", "Material Comparison",
            "Infill Analysis", "Scatter Explorer",
        ])

        num_cols = [c for c in df.select_dtypes(include='number').columns
                    if 'sample' not in c.lower()]
        cat_cols = df.select_dtypes(include='object').columns.tolist()

        # ── Tab 1: Distributions ───────────────────────────────────────────────
        with vt1:
            section("Property Distribution by Material")
            sel = st.selectbox(
                "Select numeric property",
                num_cols,
                index=num_cols.index('Modulus (MPa)') if 'Modulus (MPa)' in num_cols else 0,
                key="dist_col",
            )
            col_hue = 'Material' if 'Material' in df.columns else None

            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=[f"{sel} — Histogram", f"{sel} — Box Plot"],
                horizontal_spacing=0.1,
            )
            if col_hue and col_hue in df.columns:
                for mat, grp in df.groupby(col_hue):
                    color = MATERIAL_PALETTE.get(mat, PRIMARY)
                    fig.add_trace(go.Histogram(
                        x=grp[sel], name=mat, opacity=0.65,
                        marker_color=color, marker_line_width=0, nbinsx=25,
                    ), row=1, col=1)
                    fig.add_trace(go.Box(
                        y=grp[sel], name=mat,
                        marker_color=color, line_color=color,
                        marker_size=3, line_width=1.5,
                        boxmean='sd',
                    ), row=1, col=2)
            else:
                fig.add_trace(go.Histogram(x=df[sel], marker_color=PRIMARY,
                                           marker_line_width=0, nbinsx=30), row=1, col=1)
                fig.add_trace(go.Box(y=df[sel], marker_color=PRIMARY, marker_size=3), row=1, col=2)
            fig.update_layout(height=410, barmode='overlay', **PLOTLY_LAYOUT)
            fig.update_layout(legend=dict(orientation="h", y=-0.18, font=dict(size=10)))
            st.plotly_chart(fig, use_container_width=True)

            # Descriptive stats cards
            section("Descriptive Statistics")
            q1  = df[sel].quantile(0.25)
            q3  = df[sel].quantile(0.75)
            iqr = q3 - q1
            outliers = df[(df[sel] < q1 - 1.5*iqr) | (df[sel] > q3 + 1.5*iqr)]
            kc1, kc2, kc3, kc4 = st.columns(4)
            with kc1: st.markdown(kpi_card("Mean",     f"{df[sel].mean():.3f}", sel), unsafe_allow_html=True)
            with kc2: st.markdown(kpi_card("Std Dev",  f"{df[sel].std():.3f}",  "±1σ", SECONDARY), unsafe_allow_html=True)
            with kc3: st.markdown(kpi_card("Median",   f"{df[sel].median():.3f}", "50th percentile", ACCENT_LAVENDER), unsafe_allow_html=True)
            with kc4: st.markdown(kpi_card("Outliers", str(len(outliers)), "IQR method", ACCENT_AMBER), unsafe_allow_html=True)

        # ── Tab 2: Parameter Effects ───────────────────────────────────────────
        with vt2:
            section("Process Parameter Effect on Output Properties")
            pe1, pe2, pe3 = st.columns(3)
            with pe1:
                mat_pe = st.selectbox(
                    "Filter by Material",
                    ["All Materials (Pooled)"] + (sorted(df['Material'].dropna().unique().tolist()) if 'Material' in df.columns else []),
                    key="pe_mat",
                )
            with pe2:
                xp = st.selectbox(
                    "Process parameter (X-axis)",
                    ['Layer Thickness (mm)', 'Infill Density (%)', 'Speed (mm/s)'],
                    key="pe_x",
                )
            with pe3:
                yp = st.selectbox(
                    "Output property (Y-axis)",
                    ['Modulus (MPa)', 'Peak Stress (kPa)', 'Peak Load (N)',
                     'Hardness AVG', 'Roughness AVG', 'Strain at Break (mm/mm)'],
                    key="pe_y",
                )

            df_pe = df if mat_pe == "All Materials (Pooled)" else df[df['Material'] == mat_pe]
            df_grp = df_pe.groupby(xp)[yp].agg(['mean', 'std', 'count']).reset_index()
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_grp[xp].astype(str), y=df_grp['mean'],
                error_y=dict(type='data', array=df_grp['std'].fillna(0),
                             visible=True, color=ACCENT_AMBER, thickness=1.8, width=6),
                marker_color=PRIMARY, marker_line_width=0, name='Mean ± Std',
                text=df_grp['mean'].round(2), textposition='outside',
                textfont=dict(size=11, color=TEXT_SECONDARY),
            ))
            fig.update_layout(
                height=360, xaxis_title=xp, yaxis_title=f"Mean {yp}",
                title=f"Effect of {xp} on {yp} ({mat_pe})", **PLOTLY_LAYOUT,
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            if mat_pe == "All Materials (Pooled)":
                st.caption("Tip: Select a single material above to isolate process-parameter effects without polymer-type confounding (Simpson's Paradox).")

            section("Infill Density × Layer Thickness — Mean Property Heatmap")
            hm_options = [c for c in ['Modulus (MPa)', 'Peak Stress (kPa)', 'Hardness AVG',
                                      'Peak Load (N)', 'Roughness AVG', 'Strain at Break (mm/mm)']
                          if c in df.columns]
            if not hm_options:
                hm_options = [c for c in num_cols if c not in ('Layer Thickness (mm)', 'Infill Density (%)')]
            hm_y = st.selectbox(
                "Property for heatmap",
                hm_options,
                key="hm_prop",
            )
            if 'Layer Thickness (mm)' in df.columns and 'Infill Density (%)' in df.columns and hm_y:
                pivot = df.pivot_table(
                    values=hm_y, index='Layer Thickness (mm)',
                    columns='Infill Density (%)', aggfunc='mean',
                ).sort_index().sort_index(axis=1)
                x_labels = [f"{int(v) if float(v).is_integer() else v}%" for v in pivot.columns]
                y_labels = [f"{v} mm" for v in pivot.index]
                fmt = ".3f" if "Strain" in hm_y else ".1f"
                fig = px.imshow(
                    pivot.values,
                    x=x_labels,
                    y=y_labels,
                    text_auto=fmt,
                    aspect="auto",
                    # Light sage → deep teal sequential — perceptually uniform
                    color_continuous_scale=[[0, "#E7F2EF"], [0.5, "#8ABAB3"], [1, "#3B756E"]],
                    labels={'x': 'Infill Density (%)', 'y': 'Layer Thickness (mm)', 'color': hm_y},
                )
                fig.update_traces(textfont=dict(size=13))
                fig.update_layout(height=360, **PLOTLY_LAYOUT)
                fig.update_layout(
                    margin=dict(l=70, r=30, t=30, b=50),
                    xaxis=dict(type="category", gridcolor="#E8ECF1", linecolor="#D5DCE4",
                               tickfont=dict(color=TEXT_SECONDARY, size=12),
                               title_font=dict(color=TEXT_SECONDARY, size=12)),
                    yaxis=dict(type="category", gridcolor="#E8ECF1", linecolor="#D5DCE4",
                               tickfont=dict(color=TEXT_SECONDARY, size=12),
                               title_font=dict(color=TEXT_SECONDARY, size=12)),
                    coloraxis_colorbar=dict(
                        thickness=12, len=0.8,
                        tickfont=dict(size=11, color=TEXT_SECONDARY),
                        title=dict(text=hm_y, font=dict(size=11, color=TEXT_SECONDARY)),
                    ),
                )
                st.plotly_chart(fig, use_container_width=True)

        # ── Tab 3: Material Comparison ─────────────────────────────────────────
        with vt3:
            section("Material Property Comparison")
            props = ['Modulus (MPa)', 'Peak Stress (kPa)', 'Hardness AVG',
                     'Roughness AVG', 'Peak Load (N)', 'Strain at Break (mm/mm)']
            props_avail = [p for p in props if p in df.columns]

            if 'Material' in df.columns:
                mat_sel = st.multiselect(
                    "Select materials to compare",
                    sorted(df['Material'].unique()),
                    default=sorted(df['Material'].unique())[:5],
                    key="mat_comp",
                )
                if mat_sel:
                    mat_grp  = df[df['Material'].isin(mat_sel)].groupby('Material')[props_avail].mean()
                    mat_norm = (mat_grp - mat_grp.min()) / (mat_grp.max() - mat_grp.min() + 1e-9)
                    fig = go.Figure()
                    for mat in mat_norm.index:
                        vals = mat_norm.loc[mat].tolist()
                        vals += [vals[0]]
                        cats = props_avail + [props_avail[0]]
                        short_cats = [c.split(' ')[0] for c in cats]
                        fig.add_trace(go.Scatterpolar(
                            r=vals, theta=short_cats,
                            fill='toself', name=mat,
                            line=dict(color=MATERIAL_PALETTE.get(mat, PRIMARY), width=1.8),
                            fillcolor=MATERIAL_PALETTE.get(mat, PRIMARY),
                            opacity=0.15,
                        ))
                    apply_theme_polar(fig)
                    fig.update_layout(
                        polar=dict(
                            bgcolor=SURFACE,
                            radialaxis=dict(visible=True, range=[0, 1],
                                            gridcolor="#E8ECF1", tickfont=dict(size=10, color=TEXT_MUTED)),
                            angularaxis=dict(gridcolor="#E8ECF1",
                                             tickfont=dict(size=11, color=TEXT_SECONDARY)),
                        ),
                        height=430,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(
                        "Radar axes are min-max normalised across the selected materials (0 = lowest selected mean, 1 = highest selected mean). "
                        "Note: In the source dataset, rPET has 0.0 µm recorded for Roughness AVG and PP has missing Strain at Break values."
                    )

                    section("Mean Values by Material")
                    st.dataframe(mat_grp.round(3), use_container_width=True)

            section("Bar Comparison Across All Materials")
            bar_prop = st.selectbox("Property", props_avail, key="bar_prop")
            mat_bar  = df.groupby('Material')[bar_prop].mean().sort_values(ascending=False).reset_index()
            fig = px.bar(
                mat_bar, x='Material', y=bar_prop,
                color='Material', color_discrete_map=MATERIAL_PALETTE,
                text=mat_bar[bar_prop].round(2),
            )
            fig.update_traces(textposition='outside', marker_line_width=0,
                              textfont=dict(size=11, color=TEXT_SECONDARY))
            fig.update_layout(height=360, **PLOTLY_LAYOUT)
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=f"Mean {bar_prop}")
            st.plotly_chart(fig, use_container_width=True)

        # ── Tab 4: Infill Analysis ─────────────────────────────────────────────
        with vt4:
            section("Infill Pattern Performance")
            if 'Infill Pattern' in df.columns:
                inf_c1, inf_c2 = st.columns(2)
                with inf_c1:
                    mat_inf = st.selectbox(
                        "Filter by Material",
                        ["All Materials (Pooled)"] + (sorted(df['Material'].dropna().unique().tolist()) if 'Material' in df.columns else []),
                        key="inf_mat",
                    )
                with inf_c2:
                    inf_prop = st.selectbox(
                        "Output property",
                        ['Modulus (MPa)', 'Peak Stress (kPa)', 'Peak Load (N)',
                         'Hardness AVG', 'Roughness AVG'],
                        key="inf_prop",
                    )
                df_inf = df if mat_inf == "All Materials (Pooled)" else df[df['Material'] == mat_inf]
                inf_grp = df_inf.groupby('Infill Pattern')[inf_prop].agg(['mean', 'std', 'count']).reset_index()
                inf_grp.columns = ['Infill Pattern', 'Mean', 'Std', 'N']
                inf_grp = inf_grp.sort_values('Mean', ascending=True)

                fig = go.Figure(go.Bar(
                    x=inf_grp['Mean'],
                    y=inf_grp['Infill Pattern'],
                    orientation='h',
                    error_x=dict(type='data', array=inf_grp['Std'].fillna(0),
                                 visible=True, color=ACCENT_AMBER, thickness=1.8, width=5),
                    marker_color=SECONDARY, marker_line_width=0,
                    text=inf_grp['Mean'].round(2), textposition='outside',
                    textfont=dict(size=10, color=TEXT_SECONDARY),
                ))
                fig.update_layout(
                    height=490, xaxis_title=f"Mean {inf_prop}", yaxis_title="",
                    **PLOTLY_LAYOUT,
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                section("Sample Count by Infill Pattern and Printer Type")
                if 'Printer Type' in df.columns:
                    ct = df.groupby(['Infill Pattern', 'Printer Type']).size().reset_index(name='Count')
                    fig = px.bar(
                        ct, x='Infill Pattern', y='Count', color='Printer Type',
                        barmode='stack',
                        color_discrete_map={'closed': PRIMARY, 'open': SECONDARY},
                    )
                    fig.update_traces(marker_line_width=0)
                    fig.update_layout(height=340, **PLOTLY_LAYOUT)
                    fig.update_layout(xaxis_title="", legend=dict(
                        orientation="h", y=-0.2, font=dict(size=11, color=TEXT_SECONDARY)))
                    st.plotly_chart(fig, use_container_width=True)

        # ── Tab 5: Scatter Explorer ────────────────────────────────────────────
        with vt5:
            section("Custom Scatter Explorer")
            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                sx = st.selectbox(
                    "X-axis", num_cols, key="sc_x",
                    index=num_cols.index('Infill Density (%)') if 'Infill Density (%)' in num_cols else 0,
                )
            with sc2:
                sy = st.selectbox(
                    "Y-axis", num_cols, key="sc_y",
                    index=num_cols.index('Modulus (MPa)') if 'Modulus (MPa)' in num_cols else 1,
                )
            with sc3:
                sz = st.selectbox("Point size by", ['None'] + num_cols, key="sc_z")
            with sc4:
                tl_mode = st.selectbox(
                    "OLS Trendline",
                    ["Overall (All Points)", "Per Material", "None"],
                    key="sc_tl",
                )

            hue_col = 'Material' if 'Material' in df.columns else None
            df_sc   = df[[c for c in [sx, sy]
                           + ([sz] if sz != 'None' else [])
                           + ([hue_col] if hue_col else [])
                           if c in df.columns]].dropna()

            tl_kwargs = {}
            if tl_mode == "Overall (All Points)":
                tl_kwargs = dict(trendline="ols", trendline_scope="overall", trendline_color_override=ACCENT_AMBER)
            elif tl_mode == "Per Material" and hue_col:
                tl_kwargs = dict(trendline="ols", trendline_scope="trace")

            fig = px.scatter(
                df_sc, x=sx, y=sy,
                color=hue_col if hue_col else None,
                color_discrete_map=MATERIAL_PALETTE,
                size=sz if sz != 'None' else None, size_max=14,
                opacity=0.7,
                hover_data=df_sc.columns.tolist(),
                **tl_kwargs,
            )
            fig.update_traces(marker=dict(line=dict(width=0)))
            fig.update_layout(height=440, **PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

            section(f"Top Correlations with {sy}")
            if sy in df.select_dtypes(include='number').columns:
                corr_vals = (
                    df.select_dtypes(include='number')
                    .corr()[sy].drop(sy)
                    .sort_values(key=abs, ascending=False)
                    .head(10)
                )
                # Colour: positive = teal, negative = dusty rose
                bar_colors = [SECONDARY if v >= 0 else ACCENT_ROSE for v in corr_vals.values]
                fig = go.Figure(go.Bar(
                    x=corr_vals.values, y=corr_vals.index,
                    orientation='h',
                    marker_color=bar_colors, marker_line_width=0,
                    text=[f"{v:.3f}" for v in corr_vals.values],
                    textposition='outside',
                    textfont=dict(size=10, color=TEXT_SECONDARY),
                ))
                fig.add_vline(x=0, line_color="#D5DCE4", line_width=1)
                fig.update_layout(
                    height=360, xaxis_title="Pearson r", yaxis_title="",
                    xaxis_range=[-1.15, 1.15], **PLOTLY_LAYOUT,
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT PROPERTIES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Predict Properties":
    st.markdown('<div class="page-title">Predict Mechanical Properties</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Set FDM process parameters and run the stacking ensemble model to predict output properties</div>',
        unsafe_allow_html=True,
    )

    enc, mdls, metr, meta = load_models()

    if isinstance(meta, str):
        st.error(f"Models not loaded: {meta}")
        st.info("Please run `python train_models.py` from the project folder first.")
        st.stop()
    if enc is None:
        st.warning("Models directory not found. Run `python train_models.py` first.")
        st.stop()

    # ── Model Accuracy & Validation Metrics Strip ─────────────────────────────
    if metr:
        mean_r2 = np.mean([metr[t]['R2'] for t in metr])
        section(f"Model Accuracy & Validation Metrics (80/20 Hold-Out Split · Mean R² = {mean_r2:.3f})")
        m_cols = st.columns(len(metr))
        short_names = {
            'Roughness AVG': 'Roughness (µm)',
            'Hardness AVG': 'Hardness (Shore)',
            'Peak Load (N)': 'Peak Load (N)',
            'Peak Stress (kPa)': 'Peak Stress (kPa)',
            'Strain at Break (mm/mm)': 'Strain @ Break',
            'Modulus (MPa)': 'Modulus (MPa)',
        }
        for idx, (t, vals) in enumerate(metr.items()):
            r2_val   = vals['R2']
            mae_val  = vals['MAE']
            rmse_val = float(vals['RMSE'])
            r2_color = PRIMARY if r2_val >= 0.90 else (SECONDARY if r2_val >= 0.80 else ACCENT_AMBER)
            with m_cols[idx]:
                st.markdown(f"""
                <div class="metric-card" style="padding:12px 14px;">
                  <div class="mc-label" style="font-size:10px;">{short_names.get(t, t)}</div>
                  <div class="mc-value" style="font-size:20px; color:{r2_color};">R² {r2_val:.3f}</div>
                  <div class="mc-sub" style="font-family:var(--font-mono); font-size:11px; line-height:1.45;">
                    MAE: {mae_val:.3g}<br>RMSE: {rmse_val:.3g}
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Input form ─────────────────────────────────────────────────────────────
    section("Process Parameters")
    col1, col2 = st.columns([1.1, 1])

    with col1:
        pr_type = st.selectbox(
            "Printer Type", options=["closed", "open"],
            format_func=lambda x: x.capitalize(),
        )
        material = st.selectbox("Material", options=sorted(meta['materials']))
        infill_pattern = st.selectbox("Infill Pattern", options=sorted(meta['infill_patterns']))

        sl1, sl2, sl3 = st.columns(3)
        with sl1:
            layer_t = st.number_input(
                "Layer Thickness (mm)",
                min_value=0.05, max_value=0.50, value=0.20, step=0.01, format="%.2f",
            )
        with sl2:
            infill_d = st.number_input(
                "Infill Density (%)",
                min_value=5, max_value=100, value=50, step=1,
            )
        with sl3:
            speed = st.number_input(
                "Print Speed (mm/s)",
                min_value=10, max_value=150, value=50, step=1,
            )

        st.markdown("<div style='margin-top:12px;'>", unsafe_allow_html=True)
        section("Specimen Dimensions")
        d1, d2 = st.columns(2)
        with d1: width_mm = st.number_input("Width (mm)",     min_value=4.0, max_value=10.0, value=6.2,  step=0.05, format="%.3f")
        with d2: thick_mm = st.number_input("Thickness (mm)", min_value=1.5, max_value=6.0,  value=3.2,  step=0.05, format="%.3f")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        section("Configuration Summary")
        st.markdown(f"""
        <div class="metric-card">
          <table class="config-table">
            <tr><td>Printer Type</td>  <td>{pr_type.capitalize()}</td></tr>
            <tr><td>Material</td>       <td>{material}</td></tr>
            <tr><td>Infill Pattern</td> <td>{infill_pattern.title()}</td></tr>
            <tr><td>Layer Thickness</td><td>{layer_t:.2f} mm</td></tr>
            <tr><td>Infill Density</td> <td>{infill_d} %</td></tr>
            <tr><td>Print Speed</td>    <td>{speed} mm/s</td></tr>
            <tr><td>Width</td>          <td>{width_mm:.3f} mm</td></tr>
            <tr><td>Thickness</td>      <td>{thick_mm:.3f} mm</td></tr>
          </table>
        </div>
        """, unsafe_allow_html=True)

        section("Dataset Reference Ranges")
        df_ref   = load_default_data()
        ref_props = ['Roughness AVG', 'Hardness AVG', 'Modulus (MPa)', 'Peak Stress (kPa)', 'Peak Load (N)']
        ref_html  = "".join(
            f'<div class="ref-row"><span class="ref-name">{p.split(" ")[0]}</span>'
            f'<span class="ref-vals">{df_ref[p].min():.1f} – {df_ref[p].max():.1f}'
            f' &nbsp; med&nbsp;{df_ref[p].median():.1f}</span></div>'
            for p in ref_props if p in df_ref.columns
        )
        st.markdown(f'<div class="metric-card">{ref_html}</div>', unsafe_allow_html=True)

    # ── Predict button / Progress bar state ────────────────────────────────────
    if "is_predicting" not in st.session_state:
        st.session_state.is_predicting = False
    if "pred_payload" not in st.session_state:
        st.session_state.pred_payload = None

    def _trigger_predict():
        st.session_state.is_predicting = True

    st.markdown("<div style='margin-top:20px;'>", unsafe_allow_html=True)
    pred_col, _ = st.columns([1, 2])
    with pred_col:
        btn_slot = st.empty()
        if not st.session_state.is_predicting:
            btn_slot.button(
                "Run Prediction",
                use_container_width=True,
                on_click=_trigger_predict,
                key="run_pred_btn",
            )
        else:
            btn_slot.empty()
    prog_slot = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.is_predicting:
        try:
            pbar = prog_slot.progress(0, text="Encoding process parameters...")
            input_dict = {
                'Printer Type': pr_type, 'Material': material,
                'Infill Pattern': infill_pattern,
                'Layer Thickness (mm)': layer_t, 'Infill Density (%)': infill_d,
                'Speed (mm/s)': speed, 'Width (mm)': width_mm, 'Thickness (mm)': thick_mm,
            }
            cat_col_names = meta['cat_cols']
            num_col_names = meta['num_cols']
            feature_cols  = meta['feature_cols']
            target_cols   = meta['target_cols']

            row = {}
            for col in cat_col_names:
                le  = enc[col]
                val = input_dict[col]
                row[col + '_enc'] = int(le.transform([val])[0]) if val in le.classes_ else 0
            for col in num_col_names:
                row[col] = input_dict.get(col, 0)
            X_input = np.array([[row[f] for f in feature_cols]])

            pbar.progress(15, text="Running stacking ensemble models...")
            results = {}
            n_targets = max(len(target_cols), 1)
            for idx_t, t in enumerate(target_cols):
                pct = 15 + int(((idx_t + 1) / n_targets) * 75)
                pbar.progress(pct, text=f"Predicting {t}...")
                val = float(mdls[t].predict(X_input)[0])
                # Enforce physical non-negativity and Shore hardness bounds [0, 100]
                if t == 'Hardness AVG':
                    val = max(0.0, min(100.0, val))
                else:
                    val = max(0.0, val)
                results[t] = val
                time.sleep(0.05)

            pbar.progress(95, text="Verifying mechanics consistency (σ = F / A)...")
            time.sleep(0.05)
            pbar.progress(100, text="Prediction complete.")

            st.session_state.pred_payload = {
                'results': results,
                'layer_t': layer_t,
                'infill_d': infill_d,
                'speed': speed,
                'width_mm': width_mm,
                'thick_mm': thick_mm,
            }
        except Exception as e:
            st.session_state.is_predicting = False
            prog_slot.empty()
            st.error(f"Prediction error: {e}")
            import traceback
            st.code(traceback.format_exc())
        else:
            st.session_state.is_predicting = False
            prog_slot.empty()
            st.rerun()

    if st.session_state.pred_payload is not None and not st.session_state.is_predicting:
        payload  = st.session_state.pred_payload
        results  = payload['results']
        p_layer  = payload['layer_t']
        p_infill = payload['infill_d']
        p_speed  = payload['speed']
        p_width  = payload['width_mm']
        p_thick  = payload['thick_mm']

        st.markdown("<hr>", unsafe_allow_html=True)
        section("Prediction Results")

        try:
            # Extrapolation warning if inputs are outside training parameter bounds
            out_of_bounds = []
            if not (0.1 <= p_layer <= 0.3):
                out_of_bounds.append(f"Layer Thickness ({p_layer:.2f} mm vs 0.10–0.30 mm)")
            if not (20 <= p_infill <= 80):
                out_of_bounds.append(f"Infill Density ({p_infill}% vs 20–80%)")
            if not (30 <= p_speed <= 70):
                out_of_bounds.append(f"Print Speed ({p_speed} mm/s vs 30–70 mm/s)")
            if out_of_bounds:
                st.warning(
                    "Extrapolation notice: " + ", ".join(out_of_bounds) +
                    " falls outside the experimental training domain. Tree-based ensembles clamp beyond training bounds."
                )

            # Mechanics consistency check: sigma = F / A
            area_mm2 = p_width * p_thick
            if 'Peak Load (N)' in results and 'Peak Stress (kPa)' in results and area_mm2 > 0:
                sigma_calc = (results['Peak Load (N)'] / area_mm2) * 1000.0
                sigma_ml   = results['Peak Stress (kPa)']
                rel_diff   = abs(sigma_ml - sigma_calc) / max(sigma_calc, 1e-6) * 100.0
                st.info(
                    f"Mechanics Consistency (σ = F / A): Cross-section A = {area_mm2:.2f} mm² | "
                    f"Analytical σ = F_pred / A = {sigma_calc:.1f} kPa vs ML σ_pred = {sigma_ml:.1f} kPa "
                    f"(Δ = {rel_diff:.2f}%)."
                )

            units  = {
                'Roughness AVG': 'µm', 'Hardness AVG': 'Shore',
                'Peak Load (N)': 'N', 'Peak Stress (kPa)': 'kPa',
                'Strain at Break (mm/mm)': 'mm/mm', 'Modulus (MPa)': 'MPa',
            }
            symbols = {
                'Roughness AVG': 'Ra', 'Hardness AVG': 'H',
                'Peak Load (N)': 'F', 'Peak Stress (kPa)': 'σ',
                'Strain at Break (mm/mm)': 'ε', 'Modulus (MPa)': 'E',
            }

            # ── Result cards ────────────────────────────────────────────────────
            col_a, col_b, col_c = st.columns(3)
            cols_cycle = [col_a, col_b, col_c]
            for i, (target, value) in enumerate(results.items()):
                unit   = units.get(target, '')
                symbol = symbols.get(target, '')
                r2     = metr[target]['R2'] if metr and target in metr else "—"
                mae    = metr[target]['MAE'] if metr and target in metr else "—"
                with cols_cycle[i % 3]:
                    st.markdown(f"""
                    <div class="predict-card">
                      <div class="pc-symbol">{symbol}</div>
                      <div class="pc-label">{target}</div>
                      <div>
                        <span class="pc-value">{value:.3f}</span>
                        <span class="pc-unit">{unit}</span>
                      </div>
                      <div class="pc-r2">R² = {r2} &nbsp;|&nbsp; MAE = {mae}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Gauge charts ────────────────────────────────────────────────────
            st.markdown("<div style='margin-top:24px;'>", unsafe_allow_html=True)
            section("Prediction vs Dataset Range")
            df_ref_local   = load_default_data()
            gauge_targets  = [t for t in ['Modulus (MPa)', 'Peak Stress (kPa)', 'Hardness AVG', 'Roughness AVG']
                               if t in results]
            fig = make_subplots(
                rows=1, cols=len(gauge_targets),
                subplot_titles=[t.split(' (')[0] for t in gauge_targets],
                specs=[[{'type': 'indicator'}] * len(gauge_targets)],
            )
            for i, target in enumerate(gauge_targets):
                pred_val = results[target]
                mn = df_ref_local[target].min() if target in df_ref_local.columns else 0
                mx = df_ref_local[target].max() if target in df_ref_local.columns else pred_val * 2
                med = df_ref_local[target].median() if target in df_ref_local.columns else pred_val
                fig.add_trace(go.Indicator(
                    mode="gauge+number",
                    value=round(pred_val, 2),
                    gauge=dict(
                        axis=dict(range=[mn, mx],
                                  tickfont=dict(size=10, color=TEXT_MUTED),
                                  tickcolor=BORDER_STRONG),
                        bar=dict(color=PRIMARY, thickness=0.3),
                        bgcolor=SURFACE,
                        borderwidth=1, bordercolor=BORDER,
                        steps=[
                            dict(range=[mn, mn + (mx-mn)*0.33], color="#F0F4F8"),
                            dict(range=[mn + (mx-mn)*0.33, mn + (mx-mn)*0.66], color="#E5EBF2"),
                            dict(range=[mn + (mx-mn)*0.66, mx], color="#D9E3EE"),
                        ],
                        threshold=dict(
                            line=dict(color=ACCENT_AMBER, width=2),
                            thickness=0.75, value=med,
                        ),
                    ),
                    number=dict(font=dict(color=TEXT_PRIMARY, size=16,
                                         family="Manrope, Inter, sans-serif")),
                ), row=1, col=i + 1)

            fig.update_layout(height=270, **PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Amber threshold = dataset median. Gauge range = dataset minimum to maximum.")
            st.markdown("</div>", unsafe_allow_html=True)

            # ── Methodology note ────────────────────────────────────────────────
            st.markdown("<hr>", unsafe_allow_html=True)
            section("Methodology")
            st.markdown(f"""
            <div class="method-card">
              These predictions use a <b>Stacking Ensemble</b> (Gradient Boosting Regressor + Random Forest
              &rarr; Ridge meta-learner), structured after the <i>HMQ-ES-Stack-GBR</i> architecture
              described in Aktepe &amp; Ergun (2026, <i>Micromachines</i>).
              Each output property is served by an independently trained stacked model,
              with 5-fold cross-validation on meta-features to control overfitting
              across all 10 polymer material types.
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")
            import traceback
            st.code(traceback.format_exc())

# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<div style='margin-top:32px;'>", unsafe_allow_html=True)
st.markdown(f"""
<div class="footer">
  FDM 3D Printing Quality Predictor &nbsp;&middot;&nbsp;
  Dataset: Aktepe &amp; Ergun (2026), <i>Micromachines</i> &nbsp;&middot;&nbsp;
  B.Tech Mechanical Engineering Major Project
</div>
""", unsafe_allow_html=True)
