"""Feature contract shared by the historical (NOAA Storm Events) and live (NWS Alerts) weather feeds.

Both feeds are reduced to the same table:  state | date | wx_severity (0-100) | n_events
so the model sees identical features in training and in production.
"""
import math
import re

# Supply-chain disruption weight per hazard family (0-1).
FAMILY_WEIGHT = {
    "tropical": 1.0, "winter": 0.9, "flood": 0.8, "tornado": 0.7, "marine": 0.6,
    "wind": 0.5, "fire": 0.5, "fog": 0.4, "heat_cold": 0.3, "hail": 0.3, "other": 0.2,
}

# Ordered regex rules (first match wins). Work on both NOAA EVENT_TYPE and NWS `event` strings,
# e.g. "Hurricane" (NOAA) and "Hurricane Warning" (NWS) both -> tropical.
_RULES = [
    ("tropical", r"hurricane|tropical|typhoon|storm surge"),
    ("winter", r"blizzard|winter|ice storm|heavy snow|lake-effect|sleet|freezing|snow squall"),
    ("flood", r"flood"),
    ("tornado", r"tornado|waterspout"),
    ("marine", r"marine|gale|storm warning|hazardous seas|high surf|rip current|small craft|sneakerwave"),
    ("heat_cold", r"heat|cold|chill|frost|freeze"),
    ("wind", r"wind|thunderstorm|derecho|dust"),
    ("fire", r"fire|red flag"),
    ("fog", r"fog|smoke"),
    ("hail", r"hail"),
]
_COMPILED = [(f, re.compile(p, re.I)) for f, p in _RULES]

NWS_SEVERITY_MULT = {"Extreme": 1.0, "Severe": 0.8, "Moderate": 0.55, "Minor": 0.4, "Unknown": 0.4}
SATURATION_K = 3.0
SPREAD_BONUS = 0.15          # extra weight when a hazard is reported in many counties
SKIP_EVENT_TYPES = {"Drought"}  # slow-onset; does not stop a shipment on a given day


def family(event_name: str) -> str:
    for fam, rx in _COMPILED:
        if rx.search(str(event_name)):
            return fam
    return "other"


def noaa_impact_mult(damage_usd: float, injuries: int, deaths: int) -> float:
    """NOAA has no 'severity' field -> derive one from recorded impact (0.4-1.0, same range as NWS)."""
    m = 0.4
    if damage_usd >= 100_000:
        m += 0.3
    if injuries + deaths > 0:
        m += 0.3
    return m


def event_score(event_name: str, mult: float) -> float:
    return FAMILY_WEIGHT[family(event_name)] * mult


def to_severity(total_score: float) -> float:
    """Saturating 0-100 scale for a state-day: many small events never exceed one huge one by much."""
    return round(100 * (1 - math.exp(-total_score / SATURATION_K)), 2)


_MULT = {"K": 1e3, "M": 1e6, "B": 1e9}


def parse_damage(x) -> float:
    """NOAA damage strings: '10.00K', '1.5M', '0', ''."""
    s = str(x).strip().upper()
    if not s or s == "NAN":
        return 0.0
    if s[-1] in _MULT:
        try:
            return float(s[:-1] or 1) * _MULT[s[-1]]
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def aggregate_state_day(daily, source: str):
    """One row per (state, date, event) with columns `family`, `score` -> one row per state-day.
    Each hazard family counts once (its worst report) with a log bonus for spread, then families are summed.
    Used identically for NOAA (historical) and NWS (live)."""
    import numpy as np
    fam = (daily.groupby(["state", "date", "family"])
                .agg(score=("score", "max"), n=("score", "size")).reset_index())
    fam["score"] = fam["score"] * (1 + SPREAD_BONUS * np.log(fam["n"]))
    out = (fam.groupby(["state", "date"])
              .agg(total=("score", "sum"), n_events=("n", "sum")).reset_index())
    out["wx_severity"] = out["total"].map(to_severity)
    out["source"] = source
    return out[["state", "date", "wx_severity", "n_events", "source"]]
