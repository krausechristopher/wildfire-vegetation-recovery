"""
src/burnrec/analysis/interaction.py
Test the hypothesis's INTERACTIONS claim: does the severity effect on recovery
differ by regeneration strategy, and which pairwise interactions are strongest?

Block importance sees only MAIN effects; a variable can be flat there yet matter
through an interaction. This module surfaces interactions three ways:
  1. severity x strategy PDP  -- predicted recovery vs dNBR, separately for
     seeders and resprouters. Diverging curves = the interaction the hypothesis
     predicts (resprouters buffering severe burns).
  2. SHAP dependence (dNBR)   -- SHAP of severity coloured by strategy.
  3. SHAP interaction ranking -- |interaction| averaged over a subsample; which
     pairs interact most.

CONFOUND (state prominently): regen_strategy is ~constant within a fire and
confounded with pine-vs-oak SITE differences (lowland plantation vs upland
montado). The PDP forces strategy onto all sites, so the strategy curves partly
reflect site, not strategy alone. Interpret as 'seeder/pine systems vs
resprouter/oak systems', not a clean trait manipulation.

Requires: scikit-learn, shap, numpy, pandas.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

RF_PARAMS = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33,
                 n_jobs=-1, random_state=0)


def encode(d, cols):
    num = [c for c in cols if c not in ("regen_strategy", "stand_origin")]
    X = d[num].copy()
    if "regen_strategy" in cols:
        X["is_resprouter"] = (d.regen_strategy == "resprouter").astype(int)
    if "stand_origin" in cols:
        for lev in ["native", "agroforestry"]:
            X[f"origin_{lev}"] = (d.stand_origin == lev).astype(int)
    return X


def fit_full(d, resp, predictors):
    X = encode(d, predictors)
    rf = RandomForestRegressor(**RF_PARAMS).fit(X, d[resp].values)
    return rf, X


def severity_by_strategy_pdp(rf, X, grid_n=25, q=(0.02, 0.98)):
    """Predicted response vs dNBR, separately for seeder (0) and resprouter (1)."""
    grid = np.linspace(X.dNBR.quantile(q[0]), X.dNBR.quantile(q[1]), grid_n)
    out = {"dNBR": grid}
    for name, val in [("seeder", 0), ("resprouter", 1)]:
        Xt = X.copy(); Xt["is_resprouter"] = val; preds = []
        for g in grid:
            Xt = Xt.assign(dNBR=g); preds.append(rf.predict(Xt).mean())
        out[name] = np.array(preds)
    return pd.DataFrame(out)


def shap_interactions(rf, X, n_sub=300, seed=0):
    """Ranked |SHAP interaction| for each predictor pair (subsampled)."""
    import shap
    Xs = X.sample(min(n_sub, len(X)), random_state=seed)
    svi = shap.TreeExplainer(rf).shap_interaction_values(Xs)
    names = list(X.columns); F = len(names)
    inter = np.abs(svi).mean(0); np.fill_diagonal(inter, 0)
    pairs = [(names[i], names[j], inter[i, j])
             for i in range(F) for j in range(i + 1, F)]
    return pd.DataFrame(sorted(pairs, key=lambda x: -x[2]),
                        columns=["feat_a", "feat_b", "mean_abs_interaction"])
