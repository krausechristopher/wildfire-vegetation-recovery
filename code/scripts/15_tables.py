"""Paper tables -> tables/ (LaTeX + CSV). Run: pixi run python code/scripts/15_tables.py"""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.metrics import r2_score
from burnrec.analysis.model import BLOCKS, min_points_floor, nested_deltaR2, block_importance, loyo, _oof
from burnrec.analysis.interaction import fit_full
from burnrec.analysis.results import fire_weighted_r2, tune_stability
from burnrec.analysis import tables as T

ROOT = Path(__file__).resolve().parents[2]; TAB = ROOT/"tables"; TAB.mkdir(exist_ok=True)
d = min_points_floor(pd.read_csv(ROOT/"data/processed/portugal/modelling_table_eda.csv"), 10)
preds = sum(BLOCKS.values(), []); RESP = "R80P_NDVI"

T.abbreviations_table(str(TAB/"tab0_abbreviations"))
T.data_summary(d, str(TAB/"tab1_data_summary"))
T.predictor_table(str(TAB/"tab2_predictors"))
T.indices_table(str(TAB/"tab_indices"))

print("nested deltaR2")
nested = nested_deltaR2(d, RESP); r2b, imp = block_importance(d, RESP)
lo, _ = loyo(d, RESP)
T.model_results(nested, imp, r2b, lo, str(TAB/"tab3_model_results"))

rf, X = fit_full(d, RESP, preds)
resp_r2 = {}
for r in ["R80P_NDVI","RRI_NDVI","RVI_NDVI","R80P_EVI","R80P_NBR"]:
    o,y=_oof(d, preds, r, "fire_id"); resp_r2[r]=r2_score(y,o)
fw = fire_weighted_r2(d, X, RESP)
_, hp_rng = tune_stability(d, X, RESP)
T.robustness_table(resp_r2, fw, hp_rng, str(TAB/"tab4_robustness"))
print("tables written (LaTeX + CSV) to", TAB)
