"""Inference bundle: calibrated probability, risk band, SHAP reason codes."""
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from . import config as C
from . import features as F

BUNDLE_PATH = C.MODELS / "chainmetry_bundle.joblib"


@dataclass
class ChainmetryModel:
    booster: xgb.XGBClassifier
    columns: list
    num_cols: list
    calibrator: object  # IsotonicRegression fitted on validation
    threshold: float     # locked on validation (cost-based)
    meta: dict = field(default_factory=dict)
    _explainer: object = None

    def matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        return F.design_matrix(df, self.num_cols, self.columns)

    def raw_proba(self, df):
        return self.booster.predict_proba(self.matrix(df))[:, 1]

    def proba(self, df) -> np.ndarray:
        return self.calibrator.predict(self.raw_proba(df))

    def band(self, p):
        p = np.asarray(p)
        return np.select([p >= max(self.threshold + 0.2, 0.6), p >= self.threshold], ["HIGH", "ELEVATED"], "LOW")

    def reasons(self, df: pd.DataFrame, k: int = 3) -> list[list[dict]]:
        """Top-k risk-INCREASING drivers per shipment (SHAP, log-odds), one-hots merged to source feature."""
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.booster)
        X = self.matrix(df)
        sv = pd.DataFrame(self._explainer.shap_values(X), columns=X.columns, index=df.index)
        sv = sv.T.groupby(F.base_feature).sum().T
        out = []
        for i, row in sv.iterrows():
            top = row[row > 0].sort_values(ascending=False).head(k)
            out.append([{"feature": f, "label": F.LABELS.get(f, f.replace("_", " ")),
                         "value": _fmt(df.at[i, f]), "impact": round(float(v), 3)} for f, v in top.items()])
        return out

    def save(self, path=BUNDLE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._explainer = None
        joblib.dump(self, path)

    @staticmethod
    def load(path=BUNDLE_PATH) -> "ChainmetryModel":
        return joblib.load(path)


def _fmt(v):
    if pd.isna(v):
        return None
    if isinstance(v, (float, np.floating)):
        return round(float(v), 2)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def reason_text(reasons: list[dict]) -> str:
    return "; ".join(f"{r['label']} = {r['value']}" for r in reasons)
