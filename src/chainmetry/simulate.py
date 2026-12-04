"""Step 2 - build the model-ready 20K dataset.

  synthetic operations (team generator, repaired)  +  REAL external signals (NOAA Storm Events, NY Fed GSCPI)
  -> late_delivery regenerated from a documented structural mechanism, so real weather actually drives risk.

The mechanism (coefficients below) is saved to reports/label_mechanism.json and stated on the poster.
"""
import json

import numpy as np
import pandas as pd

from . import config as C

SERVICE_EFFECT = {"Standard": 0.35, "Expedited": 0.0, "Express": -0.25, "Priority": -0.45}
MODE_EFFECT = {"Air": -0.10, "Ocean": 0.0, "Ocean+Rail": 0.20}
COEF = {  # logit contributions; z() = standardized
    "z_supplier_risk_score": 0.35, "z_historical_otif": -0.25, "z_defect_rate_pct": 0.15,
    "z_financial_stress_score": 0.15, "inventory_shortage_flag": 0.45, "z_expected_backorder_days": 0.20,
    "z_port_congestion_index": 0.35, "z_avg_port_wait_hours": 0.10, "z_disruption_severity": 0.30,
    "z_news_event_score": 0.10, "wx_port_hinge_ocean": 2.00, "wx_dest_hinge": 1.20, "gscpi_lag1": 0.25,
    "shortage_x_congestion": 0.30,
}
WX_HINGE_START = 20.0  # ~one significant event in the window; below this weather does not move risk
TARGET_LATE_RATE = 0.35  # keep comparable to the team's 35.02%
LATENT_NOISE_SD = 0.30


# ---------- external joins (feature contract) ----------
def _window_tables(wx: pd.DataFrame):
    """Per state: rolling max severity and count of event-days over [d-B, d+A] (B/A = days before/after ETA)."""
    width = C.WX_WINDOW_BEFORE_ETA + C.WX_WINDOW_AFTER_ETA + 1
    piv = (wx.pivot_table(index="date", columns="state", values="wx_severity", aggfunc="max")
             .asfreq("D").fillna(0.0))
    sev = piv.rolling(width, min_periods=1).max().shift(-C.WX_WINDOW_AFTER_ETA)
    days = (piv > 0).astype(int).rolling(width, min_periods=1).sum().shift(-C.WX_WINDOW_AFTER_ETA)
    return sev, days


def _lookup(table: pd.DataFrame, dates, states) -> np.ndarray:
    stacked = table.stack()
    stacked.index.names = ["date", "state"]
    idx = pd.MultiIndex.from_arrays([pd.to_datetime(dates), states], names=["date", "state"])
    return stacked.reindex(idx).fillna(0.0).to_numpy()


def add_external(df: pd.DataFrame, wx: pd.DataFrame, gscpi: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    wx = wx.assign(date=pd.to_datetime(wx["date"]))
    sev, days = _window_tables(wx)
    df["port_wx_severity"] = _lookup(sev, df["eta_date"], df["dest_port_state"])
    df["dest_wx_severity"] = _lookup(sev, df["eta_date"], df["receiver_state"])
    df["wx_event_days"] = np.maximum(_lookup(days, df["eta_date"], df["dest_port_state"]),
                                     _lookup(days, df["eta_date"], df["receiver_state"]))
    g = gscpi.assign(month=pd.to_datetime(gscpi["month"])).set_index("month")["gscpi"]
    prev_month = (df["order_date"].dt.to_period("M") - 1).dt.to_timestamp()  # published with a lag
    df["gscpi_lag1"] = prev_month.map(g).astype(float)
    return df


# ---------- label mechanism ----------
def _z(s):
    return (s - s.mean()) / s.std(ddof=0)


def regenerate_label(df: pd.DataFrame, seed=C.SEED):
    rng = np.random.default_rng(seed)
    d = df.copy()
    X = pd.DataFrame(index=d.index)
    for c in ["supplier_risk_score", "historical_otif", "defect_rate_pct", "financial_stress_score",
              "expected_backorder_days", "port_congestion_index", "avg_port_wait_hours",
              "disruption_severity", "news_event_score"]:
        X[f"z_{c}"] = _z(d[c])
    X["inventory_shortage_flag"] = d["inventory_shortage_flag"]
    hinge = lambda s: ((s - WX_HINGE_START) / (100 - WX_HINGE_START)).clip(0, 1)
    X["wx_port_hinge_ocean"] = hinge(d["port_wx_severity"]) * d["transport_mode"].ne("Air")
    X["wx_dest_hinge"] = hinge(d["dest_wx_severity"])
    X["gscpi_lag1"] = d["gscpi_lag1"].fillna(0)
    X["shortage_x_congestion"] = d["inventory_shortage_flag"] * X["z_port_congestion_index"].clip(lower=0)

    eta = (X[list(COEF)] * pd.Series(COEF)).sum(axis=1)
    eta += d["shipping_service"].map(SERVICE_EFFECT) + d["transport_mode"].map(MODE_EFFECT)
    eta += rng.normal(0, LATENT_NOISE_SD, len(d))

    lo, hi = -10.0, 10.0  # bisection on the intercept to hit the target late rate
    for _ in range(60):
        b0 = (lo + hi) / 2
        if (1 / (1 + np.exp(-(b0 + eta)))).mean() > TARGET_LATE_RATE:
            hi = b0
        else:
            lo = b0
    p_true = 1 / (1 + np.exp(-(b0 + eta)))
    late = (rng.random(len(d)) < p_true).astype(int)

    # delay magnitude grows with latent risk; on-time shipments arrive -2..0 days vs ETA
    sev_scale = 1 + 4 * p_true
    delay = np.where(late == 1, 1 + rng.gamma(1.4, sev_scale), rng.integers(-2, 1, len(d)))
    delay = np.round(delay).astype(int)
    d["late_delivery"], d["delay_days"] = late, delay
    d["delay_severity"] = pd.cut(delay, [-99, 0, 2, 5, 999], labels=["On Time/Early", "Minor", "Moderate", "Severe"]).astype(str)
    d["actual_delivery_date"] = d["eta_date"] + pd.to_timedelta(delay, unit="D")
    mech = {"intercept": round(b0, 4), "coefficients": COEF, "service_effect": SERVICE_EFFECT,
            "mode_effect": MODE_EFFECT, "wx_hinge_start": WX_HINGE_START, "latent_noise_sd": LATENT_NOISE_SD,
            "target_late_rate": TARGET_LATE_RATE, "seed": seed}
    return d, p_true, mech


# ---------- leakage-safe history features ----------
def rolling_late_rate(df: pd.DataFrame, key: str, days: int = 90) -> pd.Series:
    """Late rate of the same `key` among shipments DELIVERED in (order_date - days, order_date).
    Only outcomes observable at order time are used."""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(key):
        done = g.sort_values("actual_delivery_date")
        t = done["actual_delivery_date"].to_numpy()
        cum_late = np.r_[0, done["late_delivery"].cumsum().to_numpy()]
        q = g["order_date"].to_numpy()
        hi = np.searchsorted(t, q, side="left")
        lo = np.searchsorted(t, q - np.timedelta64(days, "D"), side="right")
        n = hi - lo
        rate = np.where(n >= 5, (cum_late[hi] - cum_late[lo]) / np.maximum(n, 1), np.nan)
        out.loc[g.index] = rate
    return out


def build(wx: pd.DataFrame, gscpi: pd.DataFrame, fixed_file=C.FIXED_FILE):
    df = pd.read_csv(fixed_file, parse_dates=["order_date", "ship_date", "eta_date"])
    df = df.drop(columns=["weather_severity_index_synthetic"])  # replaced by real weather
    df = add_external(df, wx, gscpi)
    df, p_true, mech = regenerate_label(df)
    df["lane"] = df["origin_port_id"] + "->" + df["destination_port_id"]
    df["supplier_late_rate_90d"] = rolling_late_rate(df, "supplier_id")
    df["lane_late_rate_90d"] = rolling_late_rate(df, "lane")
    df["order_month"] = df["order_date"].dt.month
    df["eta_dow"] = df["eta_date"].dt.dayofweek
    sources = {"weather": sorted(wx["source"].unique()), "gscpi": sorted(gscpi["source"].unique())}
    mech["external_sources"] = sources
    return df, p_true, mech
