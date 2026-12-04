import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chainmetry import config as C, features as F, hazards as H, simulate as S
from chainmetry.sources import nws

FIX = Path(__file__).parent / "fixtures" / "nws_alerts_sample.json"


@pytest.mark.parametrize("name,fam", [
    ("Hurricane", "tropical"), ("Hurricane Warning", "tropical"), ("Tropical Storm Watch", "tropical"),
    ("Winter Storm Warning", "winter"), ("Blizzard", "winter"), ("Flash Flood", "flood"),
    ("Extreme Cold/Wind Chill", "heat_cold"), ("Thunderstorm Wind", "wind"), ("Gale Warning", "marine"),
    ("Red Flag Warning", "fire"), ("Hail", "hail"), ("Astronomical Low Tide", "other")])
def test_same_family_for_noaa_and_nws_names(name, fam):
    assert H.family(name) == fam


def test_severity_scale_bounded_and_monotonic():
    vals = [H.to_severity(x) for x in [0, 0.5, 1, 3, 10, 100]]
    assert vals == sorted(vals) and vals[0] == 0 and vals[-1] <= 100


def test_damage_parser():
    assert H.parse_damage("10.00K") == 10_000 and H.parse_damage("1.5M") == 1_500_000
    assert H.parse_damage("") == 0 and H.parse_damage(np.nan) == 0


def test_nws_fixture_contract():
    feats = json.loads(FIX.read_text())
    wx = nws.to_state_day(feats, now="2026-10-12T12:00:00Z")
    assert list(wx.columns) == ["state", "date", "wx_severity", "n_events", "source"]
    assert "NY" not in set(wx.state)              # status=Test is ignored
    assert wx.wx_severity.between(0, 100).all()
    tx = wx[wx.state == "TX"].wx_severity.max()
    il = wx[wx.state == "IL"].wx_severity.max()
    assert tx > il                                 # Extreme hurricane > Minor wind advisory


def test_no_leakage_in_any_feature_set():
    for cols in F.FEATURE_SETS.values():
        assert not (set(cols) | set(F.CAT)) & F.LEAKAGE


def test_rolling_rate_uses_only_past_deliveries():
    d = pd.DataFrame({"k": ["a"] * 8,
                      "order_date": pd.to_datetime(["2024-01-01"] * 6 + ["2024-03-01", "2024-01-02"]),
                      "actual_delivery_date": pd.to_datetime(["2024-01-20"] * 6 + ["2024-03-20", "2024-01-25"]),
                      "late_delivery": [1, 1, 1, 0, 0, 0, 1, 1]})
    r = S.rolling_late_rate(d, "k")
    assert np.isnan(r.iloc[0])            # nothing delivered before 2024-01-01
    assert r.iloc[6] == pytest.approx(4 / 7)  # order on 03-01 sees the 7 deliveries made in the prior 90 days
    assert np.isnan(r.iloc[7])            # order on 01-02 cannot see 01-20 deliveries


def test_fixed_file_is_clean():
    if not C.FIXED_FILE.exists():
        pytest.skip("run pipeline first")
    from chainmetry.fix_dataset import validate
    df = pd.read_csv(C.FIXED_FILE, parse_dates=["order_date", "ship_date"])
    validate(df)
    assert "Air Freight" not in set(df.shipping_service)


def test_noaa_parser_on_storm_events_format():
    from chainmetry.sources import noaa
    wx = noaa.to_state_day([Path(__file__).parent / "fixtures" / "stormevents_sample.csv.gz"])
    assert set(wx.state) == {"TX", "IL"}                       # KANSAS is outside our states
    tx = wx[wx.state == "TX"].set_index("date")
    assert len(tx) == 3                                         # 3-day tropical storm expanded per day
    assert tx.loc["2024-08-08", "n_events"] == 2                # storm + hail on the same day
    assert tx.loc["2024-08-08", "wx_severity"] > tx.loc["2024-08-07", "wx_severity"]
