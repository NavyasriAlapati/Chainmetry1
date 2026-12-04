"""Regression checks for NWS alert coverage diagnostics."""
import json
from pathlib import Path

import pandas as pd

from chainmetry import live
from chainmetry.sources import nws


def test_horizon_indicator_and_model_compatibility():
    book = live.shadow_book(n=300, seed=7, now="2026-10-14T12:00:00Z")
    end = pd.Timestamp("2026-10-14") + pd.Timedelta(days=nws.HORIZON_DAYS)
    indicator = book.eta_date.dt.normalize() > end
    assert indicator.any() and (~indicator).any()
    assert book.eta_date.max() > end


def test_nws_active_alerts_not_full_forecast():
    fixture = Path(__file__).parent / "fixtures/nws_alerts_sample.json"
    rows = nws.to_state_day(json.loads(fixture.read_text()), now="2026-10-12T12:00:00Z")
    assert (rows.wx_severity >= 0).all()
    # Missing state/date rows in an alert feed cannot establish fair weather.
    assert set(rows.columns) == {"state", "date", "wx_severity", "n_events", "source"}
