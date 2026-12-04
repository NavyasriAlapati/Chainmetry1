"""Population Stability Index: live feature distribution vs training distribution."""
import numpy as np
import pandas as pd


def psi(expected: pd.Series, actual: pd.Series, bins=10) -> float:
    e, a = pd.Series(expected).dropna().to_numpy(), pd.Series(actual).dropna().to_numpy()
    if not len(e) or not len(a):
        raise ValueError("PSI requires nonempty reference and observed samples")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # mostly-zero feature -> fixed bins
        edges = np.array([-np.inf, 0.0, 10, 25, 50, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e) + 1e-4
    pa = np.histogram(a, edges)[0] / max(len(a), 1) + 1e-4
    return round(float(np.sum((pa - pe) * np.log(pa / pe))), 4)


def flag(v: float) -> str:
    return "stable" if v < 0.1 else "watch" if v < 0.25 else "DRIFT"
