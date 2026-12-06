"""Severity x strategy interaction (hypothesis test): PDP + SHAP. Local, no GEE.
Run: pixi run python code/scripts/11_interaction.py
"""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from burnrec.analysis.model import BLOCKS, min_points_floor
from burnrec.analysis.interaction import fit_full, severity_by_strategy_pdp, shap_interactions

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data/processed/portugal/modelling_table_eda.csv"
FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi":130,"font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"savefig.bbox":"tight"})

d = min_points_floor(pd.read_csv(TABLE), 10)
predictors = sum(BLOCKS.values(), [])
RESP = "R80P_NDVI"
rf, X = fit_full(d, RESP, predictors)

# --- severity x strategy PDP (headline hypothesis figure) ---
pdp = severity_by_strategy_pdp(rf, X)
fig, a = plt.subplots(figsize=(6, 4))
a.plot(pdp.dNBR, pdp.seeder, color="#C44E52", lw=2, label="Seeder (pine)")
a.plot(pdp.dNBR, pdp.resprouter, color="#55A868", lw=2, label="Resprouter (oak)")
a.set_xlabel("Burn severity (dNBR)"); a.set_ylabel("Predicted R80P (NDVI)")
a.legend(frameon=False, title="Regeneration strategy")
fig.tight_layout(); fig.savefig(FIGS/"fig4_severity_strategy_pdp.png"); plt.close()
print("severity slopes (low->high):")
print(f"  seeder     {pdp.seeder.iloc[-1]-pdp.seeder.iloc[0]:+.3f}")
print(f"  resprouter {pdp.resprouter.iloc[-1]-pdp.resprouter.iloc[0]:+.3f}")

# --- SHAP interaction ranking ---
print("\ncomputing SHAP interactions (subsampled; may take a minute)...")
inter = shap_interactions(rf, X, n_sub=300)
print(inter.head(8).to_string(index=False))
rank = inter.index[(inter.feat_a.isin(["dNBR","is_resprouter"])) &
                   (inter.feat_b.isin(["dNBR","is_resprouter"]))]
if len(rank): print(f"\ndNBR x is_resprouter rank: #{rank[0]+1} of {len(inter)}")
inter.to_csv(ROOT/"data/processed/portugal/shap_interactions.csv", index=False)
print(f"\nfigure -> {FIGS}/fig4_severity_strategy_pdp.png")
