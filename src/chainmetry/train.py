"""Step 3 - ablation ladder, calibration, cost-based threshold, evaluation, explainability."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from . import config as C
from . import features as F
from .model import ChainmetryModel, reason_text

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical slots 1-4 (light)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
XGB_PARAMS = dict(n_estimators=800, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=1.0, eval_metric="logloss", early_stopping_rounds=60,
                  random_state=C.SEED, n_jobs=4)


def split(df):
    tr = df[df.order_date < C.TRAIN_END]
    va = df[(df.order_date >= C.TRAIN_END) & (df.order_date < C.VAL_END)]
    te = df[df.order_date >= C.VAL_END]
    return tr, va, te


def fit(tr, va, num_cols):
    Xtr = F.design_matrix(tr, num_cols)
    Xva = F.design_matrix(va, num_cols, Xtr.columns)
    m = xgb.XGBClassifier(**XGB_PARAMS)
    m.fit(Xtr, tr[F.TARGET], eval_set=[(Xva, va[F.TARGET])], verbose=False)
    return m, list(Xtr.columns)


def cls_metrics(y, p, t):
    yhat = (p >= t).astype(int)
    return {"threshold": round(float(t), 3), "precision": round(precision_score(y, yhat, zero_division=0), 4),
            "recall": round(recall_score(y, yhat), 4), "f1": round(f1_score(y, yhat), 4),
            "alert_rate": round(float(yhat.mean()), 4)}


def expected_cost(y, p, t):
    yhat = p >= t
    return float(((~yhat) & (y == 1)).sum() * C.COST_MISSED_LATE + (yhat & (y == 0)).sum() * C.COST_FALSE_ALERT)


def pick_threshold(y, p):
    """Min expected cost on validation, subject to the planner-capacity cap on alert rate."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = np.array([expected_cost(y, p, t) for t in grid])
    feasible = np.array([(p >= t).mean() <= C.MAX_ALERT_RATE for t in grid])
    best = int(np.argmin(np.where(feasible, costs, np.inf)))
    return float(grid[best]), grid, costs


def paired_bootstrap_auc(y, p_a, p_b, n=1000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_b[i]) - roc_auc_score(y[i], p_a[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(np.mean(diffs)), 4), round(float(lo), 4), round(float(hi), 4)


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED); ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


def run(df: pd.DataFrame, p_true: np.ndarray, mech: dict, offline: bool) -> dict:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    df = df.assign(_p_true=p_true)
    tr, va, te = split(df)
    yva, yte = va[F.TARGET].to_numpy(), te[F.TARGET].to_numpy()

    results, test_raw, models = {}, {}, {}
    for name, cols in F.FEATURE_SETS.items():
        m, columns = fit(tr, va, cols)
        p = m.predict_proba(F.design_matrix(te, cols, columns))[:, 1]
        test_raw[name], models[name] = p, (m, columns, cols)
        results[name] = {"roc_auc": round(roc_auc_score(yte, p), 4), "pr_auc": round(average_precision_score(yte, p), 4),
                         "brier_raw": round(brier_score_loss(yte, p), 4), "at_0.50": cls_metrics(yte, p, 0.5),
                         "n_features": len(columns), "best_iteration": int(m.best_iteration)}

    # ---- full model: calibrate + lock threshold on VALIDATION, then evaluate once on TEST
    m, columns, cols = models[F.FULL]
    p_va_raw = m.predict_proba(F.design_matrix(va, cols, columns))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_va_raw, yva)
    p_va = iso.predict(p_va_raw)
    thr, grid, costs = pick_threshold(yva, p_va)
    bundle = ChainmetryModel(m, columns, cols, iso, thr, meta={"offline_demo": offline, "mechanism": mech})
    p_te = bundle.proba(te)

    base = F.FULL.replace("M3 Chainmetry (full)", "M0 Baseline")
    full_eval = {
        "roc_auc": round(roc_auc_score(yte, p_te), 4), "pr_auc": round(average_precision_score(yte, p_te), 4),
        "brier_calibrated": round(brier_score_loss(yte, p_te), 4),
        "at_locked_threshold": cls_metrics(yte, p_te, thr),
        "expected_cost_test": expected_cost(yte, p_te, thr),
        "cost_if_no_model_alerts_none": float(yte.sum() * C.COST_MISSED_LATE),
        "cost_if_alert_all": float((yte == 0).sum() * C.COST_FALSE_ALERT),
    }
    base_cost = min(full_eval["cost_if_no_model_alerts_none"], full_eval["cost_if_alert_all"])
    full_eval["cost_saved_vs_best_naive_pct"] = round(100 * (1 - full_eval["expected_cost_test"] / base_cost), 2)
    p0_raw = test_raw["M0 Baseline"]
    d, lo, hi = paired_bootstrap_auc(yte, p0_raw, test_raw[F.FULL])
    d2, lo2, hi2 = paired_bootstrap_auc(yte, test_raw["M1 + Synthetic ops signals"], test_raw[F.FULL])

    metrics = {
        "DATA_MODE": "OFFLINE_DEMO (simulated weather) - rerun with --weather noaa for real results" if offline else "REAL NOAA + NY Fed external data",
        "split": {"train": [str(tr.order_date.min().date()), str(tr.order_date.max().date()), len(tr)],
                  "validation": [str(va.order_date.min().date()), str(va.order_date.max().date()), len(va)],
                  "test": [str(te.order_date.min().date()), str(te.order_date.max().date()), len(te)]},
        "late_rate": {"train": round(tr[F.TARGET].mean(), 4), "test": round(float(yte.mean()), 4)},
        "oracle_auc_test": round(roc_auc_score(yte, te["_p_true"]), 4),
        "ablation_test": results,
        "chainmetry_final_test": full_eval,
        "auc_lift_full_vs_baseline_95ci": {"mean": d, "lo": lo, "hi": hi},
        "auc_lift_from_real_external_95ci": {"mean": d2, "lo": lo2, "hi": hi2},
        "costs": {"missed_late": C.COST_MISSED_LATE, "false_alert": C.COST_FALSE_ALERT,
                  "max_alert_rate": C.MAX_ALERT_RATE},
    }

    # ---- explainability on test
    rs = bundle.reasons(te)
    out = te.drop(columns=["_p_true"]).copy()
    out["risk_probability"] = np.round(p_te, 4)
    out["risk_band"] = bundle.band(p_te)
    out["alert"] = (p_te >= thr).astype(int)
    out["top_reasons"] = [reason_text(r) for r in rs]
    out["reason_1"] = [r[0]["label"] if r else "" for r in rs]
    out.to_csv(C.REPORTS / "test_predictions.csv", index=False)
    driver_freq = out.loc[out.alert == 1, "reason_1"].value_counts(normalize=True).head(10).round(4).to_dict()
    metrics["top_alert_driver_share"] = driver_freq

    import shap
    X = bundle.matrix(te)
    sv = pd.DataFrame(shap.TreeExplainer(m).shap_values(X), columns=X.columns)
    imp = sv.abs().T.groupby(F.base_feature).sum().T.mean().sort_values(ascending=False)
    metrics["global_importance_mean_abs_shap"] = imp.head(15).round(4).to_dict()

    _figures(yte, test_raw, p_te, p_va, yva, grid, costs, thr, imp, offline)
    bundle.save()
    (C.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (C.REPORTS / "label_mechanism.json").write_text(json.dumps(mech, indent=2, default=str))
    return metrics


def _figures(yte, test_raw, p_te, p_va, yva, grid, costs, thr, imp, offline):
    tag = "\nOFFLINE DEMO - simulated weather" if offline else ""
    # ROC
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for (name, p), c in zip(test_raw.items(), PALETTE):
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name}  AUC {roc_auc_score(yte, p):.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    _style(ax, "ROC - time-based test set" + tag, "False positive rate", "True positive rate")
    ax.legend(frameon=False, fontsize=8, loc="lower right"); fig.tight_layout()
    fig.savefig(C.FIGURES / "roc_ablation.png", dpi=200); plt.close(fig)
    # PR
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for (name, p), c in zip(test_raw.items(), PALETTE):
        pr, rc, _ = precision_recall_curve(yte, p)
        ax.plot(rc, pr, color=c, lw=2, label=f"{name}  AP {average_precision_score(yte, p):.3f}")
    ax.axhline(yte.mean(), color=MUTED, lw=1, ls="--")
    _style(ax, "Precision-Recall" + tag, "Recall", "Precision")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(C.FIGURES / "pr_ablation.png", dpi=200); plt.close(fig)
    # Calibration
    fig, ax = plt.subplots(figsize=(5.4, 5))
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p_te, bins) - 1, 0, 9)
    xs = [p_te[idx == b].mean() for b in range(10) if (idx == b).sum() >= 30]
    ys = [yte[idx == b].mean() for b in range(10) if (idx == b).sum() >= 30]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.plot(xs, ys, color=PALETTE[0], lw=2, marker="o", ms=7)
    _style(ax, "Calibration (isotonic, test)" + tag, "Predicted probability", "Observed late rate")
    fig.tight_layout(); fig.savefig(C.FIGURES / "calibration.png", dpi=200); plt.close(fig)
    # Cost curve
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(grid, costs / 1e3, color=PALETTE[0], lw=2)
    ax.axvline(thr, color=PALETTE[1], lw=2)
    t_free = grid[int(np.argmin(costs))]
    ax.axvline(t_free, color=MUTED, lw=1, ls=":")
    ax.annotate(f"locked {thr:.2f}\n(<= {C.MAX_ALERT_RATE:.0%} of shipments alerted)", (thr, costs.max() / 1e3),
                xytext=(8, -28), textcoords="offset points", color=INK, fontsize=8)
    ax.annotate(f"cost-only min {t_free:.2f}", (t_free, costs.max() / 1e3), xytext=(-8, -12),
                textcoords="offset points", color=MUTED, fontsize=8, ha="right")
    _style(ax, "Expected cost vs threshold (validation)" + tag, "Alert threshold", "Expected cost ($K)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "cost_threshold.png", dpi=200); plt.close(fig)
    # Importance
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 5))
    ext = set(F.EXT_NUM)
    ax.barh([F.LABELS.get(i, i) for i in top.index], top.values, height=0.6,
            color=[PALETTE[1] if i in ext else PALETTE[0] for i in top.index])
    _style(ax, "Top drivers (mean |SHAP|)" + tag, "Mean |SHAP| (log-odds)", "")
    ax.text(0.99, 0.02, "orange = real external signal (NOAA/NWS, NY Fed)", transform=ax.transAxes,
            ha="right", fontsize=8, color=MUTED)
    fig.tight_layout(); fig.savefig(C.FIGURES / "shap_importance.png", dpi=200); plt.close(fig)
