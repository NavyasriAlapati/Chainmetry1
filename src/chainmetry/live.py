"""Step 5 - live early warning.

Shadow order book: held-out shipments replayed with ETAs in the next 1-7 days, scored against
TODAY's real NWS alerts using the exact same feature contract as training.
Orders are replayed (labelled as such); weather is live.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import drift
from . import prescribe
from .model import ChainmetryModel, reason_text
from .simulate import _lookup, _window_tables
from .sources import nws


def shadow_book(n=300, seed=None, now=None) -> pd.DataFrame:
    test = pd.read_csv(C.REPORTS / "test_predictions.csv", parse_dates=["order_date", "ship_date", "eta_date"])
    rng = np.random.default_rng(seed)
    book = test.sample(n, random_state=seed).copy()
    today = pd.Timestamp(now) if now is not None else pd.Timestamp.now("UTC")
    today = (today.tz_convert(None) if today.tzinfo else today).normalize()
    book["eta_date"] = today + pd.to_timedelta(rng.integers(1, 8, n), unit="D")
    book["ship_date"] = book["eta_date"] - pd.to_timedelta(book["scheduled_transit_days"], unit="D")
    book["order_date"] = book["ship_date"] - pd.Timedelta(days=1)
    book["order_month"], book["eta_dow"] = book["order_date"].dt.month, book["eta_date"].dt.dayofweek
    return book.drop(columns=[c for c in ["late_delivery", "delay_days", "delay_severity", "actual_delivery_date",
                                          "risk_probability", "risk_band", "alert", "top_reasons", "reason_1"] if c in book])


def score(features=None, fixture: Path | None = None, n=300, seed=7) -> dict:
    model = ChainmetryModel.load()
    book = shadow_book(n, seed)
    states = sorted(set(book.dest_port_state) | set(book.receiver_state))
    if fixture:
        features = json.loads(Path(fixture).read_text())
        mode = f"FIXTURE ({Path(fixture).name})"
    elif features is None:
        features = nws.fetch(states)
        nws.snapshot(features)
        mode = "NWS_LIVE"
    else:
        mode = "NWS_LIVE"
    now = None
    if fixture:  # replay the fixture as if 'now' were its pull time
        now = pd.Timestamp(min(f["properties"].get("sent", "2026-01-01T00:00:00Z") for f in features))
        book = shadow_book(n, seed, now=now)
    # The active-alert feed is not a complete forecast. Its configured horizon is
    # the maximum lookahead, NOT a promise that every location/day has coverage.
    # Keep zero-valued model features for backward compatibility with the trained
    # model, but explicitly track unknown/out-of-horizon ETAs separately.
    reference = pd.Timestamp(now) if now is not None else pd.Timestamp.now("UTC")
    reference = (reference.tz_convert(None) if reference.tzinfo else reference).normalize()
    forecast_end = reference + pd.Timedelta(days=nws.HORIZON_DAYS)
    book["nws_within_horizon"] = book["eta_date"].dt.normalize().le(forecast_end)
    book["nws_beyond_horizon"] = ~book["nws_within_horizon"]
    # An absent alert does not imply full meteorological coverage.
    wx = nws.to_state_day(features, now=now)
    if wx.empty:
        book["port_wx_severity"] = book["dest_wx_severity"] = book["wx_event_days"] = 0.0
    else:
        sev, days = _window_tables(wx)
        book["port_wx_severity"] = _lookup(sev, book.eta_date, book.dest_port_state)
        book["dest_wx_severity"] = _lookup(sev, book.eta_date, book.receiver_state)
        book["wx_event_days"] = np.maximum(_lookup(days, book.eta_date, book.dest_port_state),
                                           _lookup(days, book.eta_date, book.receiver_state))
    train = pd.read_csv(C.MODEL_READY_FILE, parse_dates=["order_date"])
    # latest GSCPI available = value attached to the most recent historical order (refresh gscpi_monthly.csv monthly)
    book["gscpi_lag1"] = float(train.sort_values("order_date")["gscpi_lag1"].iloc[-1])

    p = model.proba(book)
    book["risk_probability"], book["risk_band"] = np.round(p, 4), model.band(p)
    book["alert"] = (p >= model.threshold).astype(int)
    book["top_reasons"] = [reason_text(r) for r in model.reasons(book)]
    plan = prescribe.recommend(model, book)
    alerts = nws.alert_table(features)

    out = C.REPORTS / "live"
    out.mkdir(parents=True, exist_ok=True)
    book.to_csv(out / "live_scored_orders.csv", index=False)
    plan.to_csv(out / "live_action_plan.csv", index=False)
    alerts.to_csv(out / "live_alerts.csv", index=False)
    weather_cols = ["port_wx_severity", "dest_wx_severity", "wx_event_days"]
    psi = {c: drift.psi(train[c], book[c]) for c in weather_cols}
    eligible = book[book["nws_within_horizon"]]
    coverage = {
        "source": "NWS active-alert feed (not a complete forecast)",
        "as_of_date": reference.date().isoformat(),
        "configured_horizon_days": nws.HORIZON_DAYS,
        "last_configured_horizon_date": forecast_end.date().isoformat(),
        "shipments_beyond_horizon": int(book["nws_beyond_horizon"].sum()),
        "shipments_within_horizon": int(book["nws_within_horizon"].sum()),
        "beyond_horizon_pct": round(float(book["nws_beyond_horizon"].mean() * 100), 2),
        "interpretation": "No active NWS alert is not evidence of safe weather, even within the configured horizon.",
    }
    conditional_psi = {
        c: drift.psi(train[c], eligible[c]) if len(eligible) else None
        for c in weather_cols
    }
    nonzero_coverage = {
        c: {
            "training_pct": round(float(train[c].gt(0).mean() * 100), 2),
            "live_all_pct": round(float(book[c].gt(0).mean() * 100), 2),
            "live_within_horizon_pct": round(float(eligible[c].gt(0).mean() * 100), 2) if len(eligible) else None,
        } for c in weather_cols
    }
    summary = {"mode": mode, "orders_scored": int(len(book)), "alerts_raised": int(book.alert.sum()),
               "high_risk": int((book.risk_band == "HIGH").sum()), "nws_alerts": int(len(alerts)),
               "states_with_alerts": sorted(alerts.state.unique().tolist()) if len(alerts) else [],
               "plan": prescribe.summary(plan), "drift_psi": psi,
               "drift_flag": {k: drift.flag(v) for k, v in psi.items()},
               "drift_psi_within_horizon": conditional_psi,
               "nonzero_weather_coverage": nonzero_coverage,
               "weather_coverage": coverage}
    (out / "live_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", type=Path, default=None)
    print(json.dumps(score(fixture=ap.parse_args().fixture), indent=2, default=str))
