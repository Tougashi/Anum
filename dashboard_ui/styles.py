"""Reusable Streamlit styling for the dashboard."""

import streamlit as st


def inject_styles(theme_mode: str = "dark") -> None:
    mode = (theme_mode or "dark").strip().lower()

    if mode == "light":
        css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.10), transparent 35%),
            radial-gradient(circle at top right, rgba(147, 51, 234, 0.08), transparent 30%),
            linear-gradient(180deg, #f5f8ff 0%, #edf3ff 100%);
        color: #1f2937;
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f6f9ff 0%, #edf2ff 100%);
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }

    section[data-testid="stSidebar"] * {
        color: #1f2937 !important;
    }

    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label {
        color: #334155 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    [data-testid="metric-container"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(248, 250, 252, 0.98));
        border: 1px solid rgba(15, 23, 42, 0.10);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.10);
    }

    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }

    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
    }

    [data-testid="stButton"] > button[kind="primary"] {
        width: 100%;
        background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%);
        border: 0;
        border-radius: 12px;
        padding: 0.6rem 1rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }

    [data-testid="stButton"] > button[kind="primary"]:hover {
        opacity: 0.92;
    }

    [data-testid="stButton"] > button[kind="primary"]:focus {
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.28);
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
    }

    [data-testid="stAlert"] > div {
        border-radius: 14px;
    }

    [data-testid="stExpander"] {
        border: 1px solid rgba(15, 23, 42, 0.10);
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.82);
    }

    [data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid rgba(15, 23, 42, 0.10);
    }

    .report-highlight-box {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #16a34a;
        border-radius: 10px;
        padding: 0.8rem 1rem 0.65rem 1rem;
        margin-top: 0.2rem;
        margin-bottom: 0.25rem;
        color: #0f172a;
    }

    .report-highlight-title {
        color: #0f172a;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }

    .report-highlight-box ul {
        margin: 0.1rem 0 0 1rem;
        padding: 0;
    }

    .report-highlight-box li {
        margin: 0.18rem 0;
        color: #1e293b;
    }

    hr {
        border-color: rgba(15, 23, 42, 0.12);
    }
</style>
"""
    else:
        css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(88, 166, 255, 0.08), transparent 28%),
            radial-gradient(circle at top right, rgba(191, 132, 255, 0.05), transparent 24%),
            linear-gradient(180deg, #0b1020 0%, #0f1528 100%);
        color: #e6edf3;
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10182d 0%, #0d1324 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }

    section[data-testid="stSidebar"] * {
        color: #d7deea !important;
    }

    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label {
        color: #98a2b3 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    [data-testid="metric-container"] {
        background: linear-gradient(180deg, rgba(18, 25, 43, 0.96), rgba(13, 19, 36, 0.98));
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 14px 30px rgba(0, 0, 0, 0.18);
    }

    [data-testid="stMetricLabel"] {
        color: #9aa5b5 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }

    [data-testid="stMetricValue"] {
        color: #eef2f7 !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
    }

    [data-testid="stButton"] > button[kind="primary"] {
        width: 100%;
        background: linear-gradient(135deg, #2f81f7 0%, #4b9fff 100%);
        border: 0;
        border-radius: 12px;
        padding: 0.6rem 1rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }

    [data-testid="stButton"] > button[kind="primary"]:hover {
        opacity: 0.92;
    }

    [data-testid="stButton"] > button[kind="primary"]:focus {
        box-shadow: 0 0 0 3px rgba(47, 129, 247, 0.28);
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
    }

    [data-testid="stAlert"] > div {
        border-radius: 14px;
    }

    [data-testid="stExpander"] {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        background: rgba(14, 20, 36, 0.7);
    }

    [data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .report-highlight-box {
        background: #1f2937;
        border: 1px solid #374151;
        border-left: 5px solid #22c55e;
        border-radius: 10px;
        padding: 0.8rem 1rem 0.65rem 1rem;
        margin-top: 0.2rem;
        margin-bottom: 0.25rem;
        color: #f9fafb;
    }

    .report-highlight-title {
        color: #f9fafb;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }

    .report-highlight-box ul {
        margin: 0.1rem 0 0 1rem;
        padding: 0;
    }

    .report-highlight-box li {
        margin: 0.18rem 0;
        color: #f3f4f6;
    }

    hr {
        border-color: rgba(255, 255, 255, 0.08);
    }
</style>
"""

    st.markdown(css, unsafe_allow_html=True)