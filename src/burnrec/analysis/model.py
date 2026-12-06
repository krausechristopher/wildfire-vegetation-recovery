"""
src/burnrec/analysis/model.py
Nested Random Forest with Leave-One-Fire-Out -- the core explanatory analysis.

Reports, for a chosen response (lead with R80P_NDVI; RRI_NDVI as companion):
  * nested delta-R2 : add predictor blocks in order, report how much each ADDS
    to out-of-fold (LOFO) R2. Order-DEPENDENT (blocks are correlated).
  * block permutation importance : order-INDEPENDENT; permute a whole block in
    the held-out fire and measure the R2 drop. The honest importance under
    collinearity.
  * LOYO : leave-one-YEAR-out, a secondary robustness check (does it generalise
    across years, esp. the 2017-dominated set, not just across fires?).

All validation is fire- or year-grouped: never split a fire across train/test.
LOFO R2 will look LOW (~0.2-0.4) -- that is the honest number for predicting a
never-seen fire under fire-level dependence, not a weak model.

Note: functional block delta-R2 is small BY CONSTRUCTION -- regen_strategy is
near-constant within a fire, so it adds little CROSS-fire predictive power. The
severity x strategy INTERACTION is a separate question -> see PDP/SHAP, not dR2.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score

BLOCKS = {
    "severity":   ["dNBR"],
    "ecosystem":  ["NDVI_pre"],
    "climate":    ["pdsi_recovery", "pdsi_establish", "aridity_p_pet"],
    "topography": ["elevation", "slope", "northness", "eastness"],
    "landscape":  ["dist_edge_m", "log_fire_ha"],
    "functional": ["regen_strategy", "stand_origin"],
}
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33,
                 n_jobs=-1, random_state=0)


def encode(d, cols):
    num = [c for c in cols if c not in ("regen_strategy", "stand_origin")]
    X = d[num].copy()
    if "regen_strategy" in cols:
        X["is_resprouter"] = (d.regen_strategy == "resprouter").astype(int)
    if "stand_origin" in cols:                       # planted_seminatural = reference
        for lev in ["native", "agroforestry"]:
            X[f"origin_{lev}"] = (d.stand_origin == lev).astype(int)
    return X


def min_points_floor(d, min_pts=10, fire="fire_id"):
    c = d.groupby(fire).size()
    return d[d[fire].isin(c[c >= min_pts].index)].reset_index(drop=True)


def _oof(d, cols, resp, group, params=RF_PARAMS):
    X, y, g = encode(d, cols), d[resp].values, d[group].values
    oof = np.empty(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        oof[te] = RandomForestRegressor(**params).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return oof, y


def nested_deltaR2(d, resp, group="fire_id", order=None):
    order = order or list(BLOCKS)
    cum, rows, prev = [], [], 0.0
    for b in order:
        cum += BLOCKS[b]
        oof, y = _oof(d, cum, resp, group)
        r2 = r2_score(y, oof)
        rows.append((b, len(encode(d, cum).columns), round(r2, 3), round(r2 - prev, 3)))
        prev = r2
    return pd.DataFrame(rows, columns=["+block", "n_pred", "LOFO_R2", "dR2"])


def loyo(d, resp, year="fire_year"):
    cols = sum(BLOCKS.values(), [])
    oof, y = _oof(d, cols, resp, year)
    per = {int(v): round(r2_score(y[d[year].values == v], oof[d[year].values == v]), 3)
           for v in sorted(d[year].unique())}
    return round(r2_score(y, oof), 3), per


def block_importance(d, resp, group="fire_id", n_repeats=5, seed=0):
    cols = sum(BLOCKS.values(), [])
    X, y, g = encode(d, cols), d[resp].values, d[group].values
    bcols = {b: encode(d, BLOCKS[b]).columns.tolist() for b in BLOCKS}
    rng = np.random.default_rng(seed)
    base, idx, perm = [], [], {b: [] for b in BLOCKS}
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        rf = RandomForestRegressor(**RF_PARAMS).fit(X.iloc[tr], y[tr])
        Xte = X.iloc[te]; base.append(rf.predict(Xte)); idx.append(te)
        for b, bc in bcols.items():
            reps = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                for c in bc:
                    Xp[c] = rng.permutation(Xp[c].values)
                reps.append(rf.predict(Xp))
            perm[b].append(np.mean(reps, axis=0))
    yte = y[np.concatenate(idx)]; r2b = r2_score(yte, np.concatenate(base))
    imp = {b: round(r2b - r2_score(yte, np.concatenate(perm[b])), 3) for b in BLOCKS}
    return round(r2b, 3), dict(sorted(imp.items(), key=lambda x: -x[1]))
