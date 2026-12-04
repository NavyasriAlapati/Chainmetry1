"""Historical weather: NOAA NCEI Storm Events Database (public domain).

Downloads StormEvents_details-ftp_v1.0_dYYYY_cYYYYMMDD.csv.gz for each year and reduces it to
the feature-contract table  state | date | wx_severity | n_events.
"""
import re
from pathlib import Path

import pandas as pd
import requests

from .. import config as C
from .. import hazards as H

BASE = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"


def download(years, dest: Path = C.EXTERNAL / "noaa") -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    paths, missing = [], []
    for y in years:  # reuse files already downloaded by hand
        have = sorted(dest.glob(f"StormEvents_details-ftp_v1.0_d{y}_c*.csv.gz"))
        (paths.append(have[-1]) if have else missing.append(y))
    if not missing:
        return paths
    index = requests.get(BASE, timeout=60).text
    for y in missing:
        names = sorted(set(re.findall(rf"StormEvents_details-ftp_v1\.0_d{y}_c\d{{8}}\.csv\.gz", index)))
        if not names:
            raise FileNotFoundError(f"NOAA has no details file for {y} yet")
        out = dest / names[-1]  # latest revision
        if not out.exists():
            out.write_bytes(requests.get(BASE + names[-1], timeout=300).content)
        paths.append(out)
    return paths


def _day_span(ym, d):
    ym = ym.astype(int).astype(str)
    return pd.to_datetime(ym + d.astype(int).astype(str).str.zfill(2), format="%Y%m%d")


def to_state_day(files, states: dict = C.STATE_NAMES) -> pd.DataFrame:
    cols = ["BEGIN_YEARMONTH", "BEGIN_DAY", "END_YEARMONTH", "END_DAY", "STATE", "EVENT_TYPE",
            "INJURIES_DIRECT", "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT", "DAMAGE_PROPERTY"]
    ev = pd.concat([pd.read_csv(f, usecols=cols, low_memory=False) for f in files], ignore_index=True)
    name_to_abbr = {v: k for k, v in states.items()}
    ev = ev[ev["STATE"].isin(name_to_abbr) & ~ev["EVENT_TYPE"].isin(H.SKIP_EVENT_TYPES)].copy()
    ev["state"] = ev["STATE"].map(name_to_abbr)
    ev["begin"] = _day_span(ev["BEGIN_YEARMONTH"], ev["BEGIN_DAY"])
    ev["end"] = _day_span(ev["END_YEARMONTH"], ev["END_DAY"]).clip(upper=ev["begin"] + pd.Timedelta(days=14))
    inj = ev[["INJURIES_DIRECT", "INJURIES_INDIRECT"]].fillna(0).sum(axis=1)
    dth = ev[["DEATHS_DIRECT", "DEATHS_INDIRECT"]].fillna(0).sum(axis=1)
    dmg = ev["DAMAGE_PROPERTY"].map(H.parse_damage)
    ev["family"] = ev["EVENT_TYPE"].map(H.family)
    ev["score"] = [H.event_score(t, H.noaa_impact_mult(d, i, k))
                   for t, d, i, k in zip(ev["EVENT_TYPE"], dmg, inj, dth)]
    # expand multi-day events to one row per day
    ev["date"] = [pd.date_range(b, e, freq="D") for b, e in zip(ev["begin"], ev["end"])]
    ev = ev.explode("date")
    return H.aggregate_state_day(ev, "NOAA_STORM_EVENTS")


def build(years=(2022, 2023, 2024, 2025)) -> pd.DataFrame:
    df = to_state_day(download(years))
    df.to_csv(C.STATE_DAY_WX_FILE, index=False)
    return df
