"""Primary results + robustness figures. Local, no GEE.
Run: pixi run python code/scripts/12_results.py
"""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from burnrec.analysis.model import BLOCKS, min_points_floor
from burnrec.analysis.interaction import fit_full
from burnrec.analysis.results import (shap_importance, oof_residuals,
                                       residual_variogram, fire_weighted_r2, PRETTY)

ROOT = Path(__file__).resolve().parents[2]
d = min_points_floor(pd.read_csv(ROOT/"data/processed/portugal/modelling_table_eda.csv"), 10)
FIGS = ROOT/"figures"; FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi":130,"font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"savefig.bbox":"tight"})
preds = sum(BLOCKS.values(), []); RESP="R80P_NDVI"
rf, X = fit_full(d, RESP, preds)

# --- SHAP importance (primary results figure) ---
imp,_,_ = shap_importance(rf, X)
imp_p = imp.rename(index=PRETTY)[::-1]
fig,a=plt.subplots(figsize=(6,4.8)); a.barh(imp_p.index, imp_p.values, color="#4C72B0")
a.set_xlabel("Mean |SHAP value| (impact on predicted R80P)")
fig.tight_layout(); fig.savefig(FIGS/"fig5_shap_importance.png"); plt.close()
print("SHAP importance:\n", imp.rename(index=PRETTY).round(4).to_string())

# --- residual variogram + spatial map (robustness / spatial variability) ---
resid, oof = oof_residuals(d, X, RESP)
vg = residual_variogram(d, resid)
fig,a=plt.subplots(figsize=(5.5,4))
a.plot(vg.lag_m, vg.semivariance, "o-", color="#4C72B0")
a.axhline(resid.var(), ls="--", color="#C44E52", label="residual variance (sill)")
a.set_xlabel("Lag distance (m)"); a.set_ylabel("Semivariance"); a.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGS/"fig7_residual_variogram.png"); plt.close()

fig,a=plt.subplots(figsize=(6,6.5)); v=np.percentile(np.abs(resid),95)
sc=a.scatter(d.x_3035,d.y_3035,c=resid,cmap="RdBu_r",vmin=-v,vmax=v,s=4,alpha=.6)
a.set_xlabel("Easting (m)"); a.set_ylabel("Northing (m)"); a.set_aspect("equal")
plt.colorbar(sc,label="Out-of-fold residual",shrink=.7)
fig.tight_layout(); fig.savefig(FIGS/"fig6_residual_map.png"); plt.close()

# --- fire-weighting robustness ---
fw = fire_weighted_r2(d, X, RESP)
print(f"\nfire-weighted LOFO R2: {fw:.3f}  (compare point-weighted ~0.25)")

# --- response sensitivity ---
from burnrec.analysis.model import _oof
print("\nresponse sensitivity (full-model LOFO R2):")
from sklearn.metrics import r2_score
for r in ["R80P_NDVI","RRI_NDVI","RVI_NDVI","R80P_EVI","R80P_NBR"]:
    o,y=_oof(d, preds, r, "fire_id"); print(f"  {r:12s} {r2_score(y,o):.3f}")
print(f"\nfigures -> {FIGS}/")

# --- hyperparameter stability (defensibility) ---
from burnrec.analysis.results import tune_stability
tab, rng = tune_stability(d, X, RESP)
print("\nhyperparameter stability (LOFO R2):")
print(tab.to_string(index=False))
print(f"R2 range across settings: {rng}  (small = robust, data-limited ceiling)")

# --- management sensitivity: drop points flagged by the post-fire management screen ---
dm = min_points_floor(d[d.management_flagged != 1], 10)
o, y = _oof(dm, preds, RESP, "fire_id")
print(f"\nwithout management-flagged points: {len(dm)} points, LOFO R2 {r2_score(y, o):.3f}")

# --- driver robustness across indices: SHAP rank (direction) per response ---
import shap
from scipy.stats import spearmanr
cols = {}
for r in ["R80P_NDVI", "R80P_NBR", "R80P_EVI"]:
    rf_r, X_r = fit_full(d, r, preds)
    Xs = X_r.sample(min(1500, len(X_r)), random_state=0)
    sv = shap.TreeExplainer(rf_r).shap_values(Xs)
    rank = pd.Series(np.abs(sv).mean(0), index=X_r.columns).rank(ascending=False).astype(int)
    sign = [np.sign(spearmanr(Xs.iloc[:, j].to_numpy(), sv[:, j])[0]) for j in range(X_r.shape[1])]
    cols[r] = [f"{rank[c]:>2} ({'+' if s > 0 else '-'})" for c, s in zip(X_r.columns, sign)]
print("\nSHAP rank (direction) by response index:")
print(pd.DataFrame(cols, index=X_r.columns).sort_values("R80P_NDVI").to_string())
