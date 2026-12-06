"""Remaining paper figures -> figures/ (PNG + PDF). Run: pixi run python code/scripts/14_figures.py"""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from burnrec.analysis.model import BLOCKS, min_points_floor, nested_deltaR2, block_importance, loyo, _oof
from burnrec.analysis.interaction import fit_full
from burnrec.analysis.results import oof_residuals
from burnrec.analysis import figures as F

ROOT = Path(__file__).resolve().parents[2]; FIGS = ROOT/"figures"; FIGS.mkdir(exist_ok=True)
d = min_points_floor(pd.read_csv(ROOT/"data/processed/portugal/modelling_table_eda.csv"), 10)
preds = sum(BLOCKS.values(), []); RESP = "R80P_NDVI"
rf, X = fit_full(d, RESP, preds)

print("creating beeswarm plot")
F.shap_beeswarm(rf, X, str(FIGS/"fig5_shap_beeswarm"))
nested = nested_deltaR2(d, RESP); r2b, _ = block_importance(d, RESP)
print("creating delta R2 bar plot")
F.deltaR2_bar(nested, str(FIGS/"fig8_deltaR2_blocks"), full_r2=r2b)
oof, y = _oof(d, preds, RESP, "fire_id")
print("creating predicted vs. observed scatter plot")
F.pred_vs_obs(y, oof, str(FIGS/"fig12_pred_obs"))
print("creating shap interaction bar")
F.shap_interaction_bar(rf, X, str(FIGS/"figA1_shap_interactions"))
print("creating metric scheme plot")
F.metric_schematic(d, str(FIGS/"fig0_metric_schematic"))
print("figures written (PNG+PDF) to", FIGS)
