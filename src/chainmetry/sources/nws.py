"""Live weather: National Weather Service Alerts API (https://api.weather.gov, no key, User-Agent required).

Active alerts -> the same feature-contract table as NOAA: state | date | wx_severity | n_events.
Each alert is spread over the days it is in force (onset..ends/expires), capped at a 5-day horizon.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .. import config as C
from .. import hazards as H

API = "https://api.weather.gov/alerts/active"
HORIZON_DAYS = 5


def fetch(states, session=None) -> list[dict]:
    s = session or requests.Session()
    s.headers.update({"User-Agent": C.NWS_USER_AGENT, "Accept": "application/geo+json"})
    feats = []
    for st in sorted(set(states)):
        r = s.get(API, params={"area": st}, timeout=30)
        r.raise_for_status()
        for f in r.json().get("features", []):
            f["properties"]["_query_state"] = st
            feats.append(f)
    return feats


def _state(p: dict) -> str:
    """State of an alert: the query that returned it, else the first UGC zone code (e.g. TXZ213 -> TX)."""
    return p.get("_query_state") or (p.get("geocode", {}).get("UGC") or ["??"])[0][:2]


def to_state_day(features, now=None) -> pd.DataFrame:
    now = pd.Timestamp(now or datetime.now(timezone.utc)).tz_convert("UTC")
    today, horizon = now.normalize(), now.normalize() + pd.Timedelta(days=HORIZON_DAYS)
    rows, seen = [], set()
    for f in features:
        p = f["properties"]
        if p.get("status") != "Actual" or p.get("urgency") == "Past" or p.get("messageType") == "Cancel":
            continue
        key = (p.get("id") or p.get("@id"), _state(p))
        if key in seen:
            continue
        seen.add(key)
        start = pd.Timestamp(p.get("onset") or p.get("effective") or now).tz_convert("UTC").normalize()
        end = pd.Timestamp(p.get("ends") or p.get("expires") or now).tz_convert("UTC").normalize()
        start, end = max(start, today), min(end, horizon)
        if end < start:
            continue
        score = H.event_score(p.get("event", ""), H.NWS_SEVERITY_MULT.get(p.get("severity"), 0.4))
        for d in pd.date_range(start, end, freq="D"):
            rows.append({"state": _state(p), "date": d.tz_localize(None), "score": score,
                         "family": H.family(p.get("event", "")),
                         "event": p.get("event"), "severity": p.get("severity")})
    if not rows:
        return pd.DataFrame(columns=["state", "date", "wx_severity", "n_events", "source"])
    return H.aggregate_state_day(pd.DataFrame(rows), "NWS_LIVE")


def alert_table(features) -> pd.DataFrame:
    """Flat alert list for the dashboard feed."""
    rows = [{"state": _state(f["properties"]), "event": f["properties"].get("event"),
             "severity": f["properties"].get("severity"), "urgency": f["properties"].get("urgency"),
             "family": H.family(f["properties"].get("event", "")),
             "onset": f["properties"].get("onset"), "ends": f["properties"].get("ends") or f["properties"].get("expires"),
             "area": f["properties"].get("areaDesc")} for f in features
            if f["properties"].get("status") == "Actual"]
    return pd.DataFrame(rows)


def snapshot(features, folder: Path = C.DATA / "live_snapshots") -> Path:
    """Persist every pull -> over the semester this becomes your own archive of live alerts."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"nws_{datetime.now(timezone.utc):%Y%m%dT%H%MZ}.json"
    path.write_text(json.dumps(features))
    return path
