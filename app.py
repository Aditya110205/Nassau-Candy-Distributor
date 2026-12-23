from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.routes import prepare

DATA_PATH = ROOT / "data" / "clean" / "orders_clean.csv"

st.set_page_config(
    page_title="Nassau Candy | Shipping Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# 2. DESIGN SYSTEM
# --------------------------------------------------

BG = "#F2F4F7"
CARD = "#111315"
CARD_ALT = "#171A1D"
TEXT = "#F4F6F8"
MUTED = "#A6ADB5"
BLUE = "#3987F6"
CYAN = "#35B8D5"
TEAL = "#25B99A"
AMBER = "#E9B949"
PINK = "#E64D9A"