"""Exploratory data analysis / pre-modelling audit. Local, no GEE.
Run: pixi run python code/scripts/09_eda.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from burnrec.analysis.prep import load_and_clean, LABELS, PREDICTORS_NUM

ROOT = Path(__file__).resolve().parents[2]
IN   = ROOT / "data/processed/portugal/modelling_table_analysis.csv"
OUT  = ROOT / "data/processed/portugal/modelling_table_eda.csv"
FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi":120,"font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"savefig.bbox":"tight"})

d = load_and_clean(IN); L = LABELS
print(f"analysis-ready: {len(d)} points, {d.fire_id.nunique()} fires")
print("\n=== response (NDVI) ===")
print(d[["RRI_NDVI","R80P_NDVI","RVI_NDVI"]].describe().loc[["mean","50%","std","min","max"]].round(2).to_string())
preds = [p for p in PREDICTORS_NUM if p in d.columns]
cm = d[preds].corr("pearson")
print("\n=== collinearity (|r|>0.6) ===")
for i in range(len(preds)):
    for j in range(i+1,len(preds)):
        if abs(cm.iloc[i,j])>0.6: print(f"  {preds[i]:18s}{preds[j]:18s} r={cm.iloc[i,j]:+.2f}")
print("\n=== corr with RRI_NDVI: Pearson vs Spearman ===")
for c in preds:
    p=d[c].corr(d.RRI_NDVI,"pearson"); s=d[c].corr(d.RRI_NDVI,"spearman")
    print(f"  {c:18s} P={p:+.2f} S={s:+.2f}"+("  <- non-linear?" if abs(s)-abs(p)>0.08 else ""))
print("\n=== severity x regen_strategy ==="); print(pd.crosstab(d.severity_class,d.regen_strategy).to_string())
per=d.groupby("fire_id").size(); print(f"\npoints/fire: median {per.median():.0f}, min {per.min()}, max {per.max()}")

fig,ax=plt.subplots(1,3,figsize=(10,3))
for a,m in zip(ax,["RRI_NDVI","R80P_NDVI","RVI_NDVI"]):
    a.hist(d[m],bins=40,color="#4C72B0",edgecolor="white",linewidth=.3)
    a.axvline(d[m].median(),color="#C44E52",lw=1.2,ls="--"); a.set_xlabel(L[m]); a.set_ylabel("Points")
fig.tight_layout(); fig.savefig(FIGS/"fig1_response_dist.png"); plt.close()
fig,a=plt.subplots(figsize=(6.5,5.5))
sns.heatmap(cm,annot=True,fmt=".2f",cmap="RdBu_r",center=0,vmin=-1,vmax=1,square=True,
            cbar_kws={"label":"Pearson r"},annot_kws={"size":7},
            xticklabels=[L.get(p,p) for p in preds],yticklabels=[L.get(p,p) for p in preds],ax=a, linewidths=.5, linecolor="white")
a.set_xticklabels(a.get_xticklabels(),rotation=45,ha="right",fontsize=7); a.set_yticklabels(a.get_yticklabels(),fontsize=7)
fig.tight_layout(); fig.savefig(FIGS/"fig2_collinearity.png"); plt.close()
fig,a=plt.subplots(figsize=(6.5,4))
sns.boxplot(data=d,x="severity_class",y="RRI_NDVI",hue="regen_strategy",order=["low","mod-low","mod-high","high"],
            palette={"resprouter":"#55A868","seeder":"#C44E52"},fliersize=0,linewidth=.8,ax=a)
a.set_xlabel("Severity class (dNBR)"); a.set_ylabel(L["RRI_NDVI"]); a.legend(title="Regeneration strategy",frameon=False)
fig.tight_layout(); fig.savefig(FIGS/"fig3_recovery_strategy_severity.png"); plt.close()
d.to_csv(OUT,index=False); print(f"\nfigures -> {FIGS}/  |  table -> {OUT}")
