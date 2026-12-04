"""Macro signal: NY Fed Global Supply Chain Pressure Index (monthly, standard deviations from average).

Auto-download parses the NY Fed workbook defensively (the sheet layout has changed over time).
If it fails, download it manually from https://www.newyorkfed.org/research/policy/gscpi and save
two columns `month,gscpi` to data/external/gscpi_monthly.csv.
"""
import io

import pandas as pd
import requests

from .. import config as C

URL = "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"


def _parse_workbook(content: bytes) -> pd.DataFrame:
    # NY Fed serves an old-format (.xls) workbook under an .xlsx name -> pandas needs xlrd
    for sheet, raw in pd.read_excel(io.BytesIO(content), sheet_name=None, header=None).items():
        for i in range(min(10, len(raw))):
            df = raw.iloc[i + 1:].copy()
            df.columns = [str(h).strip() for h in raw.iloc[i]]
            date_col = next((c for c in df.columns if "date" in c.lower()), None)
            val_col = next((c for c in df.columns if "gscpi" in c.lower()), None)
            if date_col and val_col:
                out = pd.DataFrame({"month": pd.to_datetime(df[date_col], errors="coerce"),
                                    "gscpi": pd.to_numeric(df[val_col], errors="coerce")}).dropna()
                if len(out) > 100:
                    out["month"] = out["month"].dt.to_period("M").dt.to_timestamp()
                    return out
    raise ValueError("Could not find Date/GSCPI columns in NY Fed workbook")


def build() -> pd.DataFrame:
    if C.GSCPI_FILE.exists():
        return load()
    local = C.EXTERNAL / "gscpi_data.xlsx"  # manually downloaded copy, if present
    if local.exists():
        df = _parse_workbook(local.read_bytes())
        df["source"] = "NYFED_GSCPI"
        df.to_csv(C.GSCPI_FILE, index=False)
        return df
    r = requests.get(URL, timeout=60, headers={"User-Agent": C.NWS_USER_AGENT})
    r.raise_for_status()
    df = _parse_workbook(r.content)
    df["source"] = "NYFED_GSCPI"
    df.to_csv(C.GSCPI_FILE, index=False)
    return df


def load() -> pd.DataFrame:
    df = pd.read_csv(C.GSCPI_FILE, parse_dates=["month"])
    if "source" not in df:
        df["source"] = "NYFED_GSCPI"
    return df
