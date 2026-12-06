"""
src/burnrec/analysis/results.py
Primary results + robustness: SHAP importance, residual variogram, spatial map,
fire-weighting and response sensitivity. All local, no GEE.

Honest framing baked in: recovery is driven by several factors acting largely
ADDITIVELY (severity > aridity > pre-fire state), with only WEAK interactions.
Report weak effects as weak.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score

PRETTY = {"dNBR": "Burn severity (dNBR)", "NDVI_pre": "Pre-fire NDVI",
          "pdsi_recovery": "PDSI recovery", "pdsi_establish": "PDSI establishment",
          "aridity_p_pet": "Aridity (P/PET)", "elevation": "Elevation", "slope": "Slope",
          "northness": "Northness", "eastness": "Eastness", "is_resprouter": "Resprouter",
          "origin_native": "Origin: native", "origin_agroforestry": "Origin: agroforestry",
          "dist_edge_m": "Dist. to fire edge", "log_fire_ha": "log Fire size"}
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33,
                 n_jobs=-1, random_state=0)


def shap_importance(rf, X, n_sub=2000, seed=0):
    import shap
    Xs = X.sample(min(n_sub, len(X)), random_state=seed)
    sv = shap.TreeExplainer(rf).shap_values(Xs)
    return (pd.Series(np.abs(sv).mean(0), index=X.columns)
            .sort_values(ascending=False)), sv, Xs


def oof_residuals(d, X, resp, group="fire_id", params=RF_PARAMS):
    y, g = d[resp].values, d[group].values
    oof = np.empty(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        oof[te] = RandomForestRegressor(**params).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return y - oof, oof


def residual_variogram(d, resid, bins=None, max_per_fire=100, seed=0):
    bins = np.arange(0, 2100, 150) if bins is None else bins
    dd = d.assign(_r=resid)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sv = []
        for _, sub in dd.groupby("fire_id"):
            if len(sub) < 10:
                continue
            s = sub.sample(min(len(sub), max_per_fire), random_state=seed)
            xy = s[["x_3035", "y_3035"]].values; r = s["_r"].values
            D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
            m = (D >= lo) & (D < hi) & np.triu(np.ones_like(D, bool), 1)
            if m.sum():
                sv.append(0.5 * ((r[:, None] - r[None, :])[m] ** 2).mean())
        if sv:
            rows.append((int((lo + hi) / 2), np.mean(sv)))
    return pd.DataFrame(rows, columns=["lag_m", "semivariance"])


def fire_weighted_r2(d, X, resp, group="fire_id", params=RF_PARAMS):
    """LOFO R2 with each FIRE weighted equally (robustness vs point-weighted)."""
    y, g = d[resp].values, d[group].values
    w = d.groupby(group)[resp].transform("size").rdiv(1.0).values  # 1/n_fire
    oof = np.empty(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        rf = RandomForestRegressor(**params).fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        oof[te] = rf.predict(X.iloc[te])
    return r2_score(y, oof, sample_weight=w)


def tune_stability(d, X, resp, group="fire_id",
                   grid=None, n_estimators=200):
    """LOFO R2 across a hyperparameter grid -> stability check (report the range).
    Small range = robust; the ~0.23 ceiling is data-limited, not tuning-limited."""
    import itertools
    grid = grid or {"min_samples_leaf": [3, 5, 10], "max_features": [0.33, 0.5]}
    y, g = d[resp].values, d[group].values
    rows = []
    for msl, mf in itertools.product(grid["min_samples_leaf"], grid["max_features"]):
        oof = np.empty(len(y))
        for tr, te in LeaveOneGroupOut().split(X, y, g):
            oof[te] = RandomForestRegressor(
                n_estimators=n_estimators, min_samples_leaf=msl, max_features=mf,
                n_jobs=-1, random_state=0).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        rows.append((msl, mf, round(r2_score(y, oof), 3)))
    out = pd.DataFrame(rows, columns=["min_samples_leaf", "max_features", "LOFO_R2"])
    return out, round(out.LOFO_R2.max() - out.LOFO_R2.min(), 3)
