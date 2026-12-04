"""OFFLINE STAND-IN - used only when NOAA / NY Fed cannot be downloaded (e.g. a sandbox with no internet).

Produces the same feature-contract tables with a seasonal stochastic process.
Every row is tagged source=OFFLINE_SIMULATED and the pipeline stamps this on all reports.
Never report numbers from this mode as real-data results.
"""
import numpy as np
import pandas as pd

from .. import config as C
from .. import hazards as H

RATE_SCALE = 2.5  # NOAA logs many reports per state-day (each hail/wind report is an event)

# rough seasonal intensity: (family, months, daily rate) per state
_CLIMATE = {
    "TX": [("tropical", range(6, 12), .04), ("flood", range(1, 13), .10), ("wind", range(3, 10), .25), ("hail", range(3, 7), .15)],
    "GA": [("tropical", range(6, 12), .04), ("wind", range(3, 10), .20), ("flood", range(1, 13), .05)],
    "NC": [("tropical", range(6, 12), .04), ("wind", range(3, 10), .18), ("winter", [12, 1, 2], .05)],
    "NJ": [("winter", [12, 1, 2, 3], .12), ("tropical", range(8, 11), .02), ("wind", range(4, 9), .12), ("flood", range(1, 13), .06)],
    "NY": [("winter", [12, 1, 2, 3], .15), ("wind", range(4, 9), .15), ("flood", range(1, 13), .06)],
    "MA": [("winter", [12, 1, 2, 3], .15), ("marine", [10, 11, 12, 1, 2, 3], .05), ("wind", range(4, 9), .08)],
    "IL": [("winter", [12, 1, 2, 3], .15), ("tornado", range(3, 7), .05), ("wind", range(4, 9), .20)],
    "WA": [("winter", [11, 12, 1, 2], .08), ("marine", [10, 11, 12, 1, 2, 3], .10), ("flood", [11, 12, 1, 2], .06)],
    "CA": [("fire", range(6, 12), .08), ("flood", [12, 1, 2, 3], .05), ("heat_cold", range(6, 10), .05)],
    "AZ": [("heat_cold", range(5, 10), .12), ("wind", range(7, 10), .10), ("flood", range(7, 10), .05)],
}


def state_day_weather(start="2022-11-01", end="2025-03-31", seed=C.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    rows = []
    for st, specs in _CLIMATE.items():
        total = np.zeros(len(days)); n = np.zeros(len(days), dtype=int)
        for fam, months, rate in specs:
            mask = days.month.isin(list(months))
            k = rng.poisson(RATE_SCALE * rate * mask)
            # multi-day persistence for big systems
            if fam in ("tropical", "winter", "flood"):
                k = k + np.r_[0, k[:-1]] * (rng.random(len(days)) < .5)
            mult = rng.choice([.4, .7, 1.0], size=len(days), p=[.6, .3, .1])
            total += k * H.FAMILY_WEIGHT[fam] * mult
            n += k
        keep = n > 0
        for d, t, c in zip(days[keep], total[keep], n[keep]):
            rows.append({"state": st, "date": d, "wx_severity": H.to_severity(t), "n_events": int(c)})
    df = pd.DataFrame(rows)
    df["source"] = "OFFLINE_SIMULATED"
    return df


def gscpi(start="2022-01-01", end="2025-12-01", seed=C.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    months = pd.date_range(start, end, freq="MS")
    x, vals = 1.5, []
    for _ in months:  # mean-reverting AR(1), starts elevated like a post-shock period
        x = 0.85 * x + rng.normal(0, 0.3)
        vals.append(round(x, 3))
    return pd.DataFrame({"month": months, "gscpi": vals, "source": "OFFLINE_SIMULATED"})
