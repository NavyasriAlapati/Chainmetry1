"""Central configuration: paths, real-world mappings, split dates, business costs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW, EXTERNAL, PROCESSED = DATA / "raw", DATA / "external", DATA / "processed"
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
FIGURES = REPORTS / "figures"

TEAM_RAW_FILE = RAW / "SupplyShield_50K_ML_Dataset.csv"
FIXED_FILE = PROCESSED / "supplyshield_20k_fixed.csv"
MODEL_READY_FILE = PROCESSED / "chainmetry_20k_model_ready.csv"
STATE_DAY_WX_FILE = EXTERNAL / "state_day_weather.csv"
GSCPI_FILE = EXTERNAL / "gscpi_monthly.csv"

SEED = 42
N_ROWS = 20_000  # professor's requested size
DATE_SHIFT_YEARS = 2  # team file spans 2024-12..2026-12 (future dates) -> 2022-12..2024-12

# Synthetic port IDs -> real ports. Chosen from the receiver-city routing pattern in the team file
# (e.g. Atlanta/Charlotte route ~100% to P012 -> Savannah). Documented assumption.
DEST_PORTS = {
    "P008": ("Seattle-Tacoma", "WA"),
    "P009": ("Los Angeles-Long Beach", "CA"),
    "P010": ("Houston", "TX"),
    "P011": ("New York-New Jersey", "NJ"),
    "P012": ("Savannah", "GA"),
}
ORIGIN_PORTS = {
    "P001": "Shanghai", "P002": "Shenzhen-Yantian", "P003": "Busan", "P004": "Singapore",
    "P005": "Rotterdam", "P006": "Hamburg", "P007": "Jebel Ali",
}
STATE_NAMES = {  # NOAA Storm Events uses upper-case full names
    "WA": "WASHINGTON", "CA": "CALIFORNIA", "TX": "TEXAS", "NJ": "NEW JERSEY", "GA": "GEORGIA",
    "MA": "MASSACHUSETTS", "NC": "NORTH CAROLINA", "NY": "NEW YORK", "AZ": "ARIZONA", "IL": "ILLINOIS",
}

# Weather window around the scheduled arrival date (ETA). Scoring time = ETA - 3 days,
# which matches the 0-72h horizon of NWS watches/warnings in the live feed.
WX_WINDOW_BEFORE_ETA, WX_WINDOW_AFTER_ETA = 3, 1

# Time-based split on order_date (after the date shift)
TRAIN_END, VAL_END = "2024-04-01", "2024-07-01"  # train < TRAIN_END <= val < VAL_END <= test

# Business costs for threshold selection (editable assumptions, stated on the poster)
COST_MISSED_LATE = 1000.0  # stockout / after-the-fact expediting / SLA penalty
COST_FALSE_ALERT = 400.0   # mitigation spent on a shipment that would have been on time
MAX_ALERT_RATE = 0.40      # planner capacity: at most 40% of shipments can be worked per week

import os
NWS_USER_AGENT = 'chainmetry-capstone/3.1 (academic supply-chain research prototype)' + (f"; contact: {os.environ['NWS_CONTACT']}" if os.environ.get('NWS_CONTACT') else '')
