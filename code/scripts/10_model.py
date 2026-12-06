"""Nested RF with LOFO + LOYO + block importance. Local, no GEE.
Run: pixi run python code/scripts/10_model.py
"""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from burnrec.analysis.prep import load_and_clean
from burnrec.analysis.model import (min_points_floor, nested_deltaR2, loyo,
                                     block_importance)

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data/processed/portugal/modelling_table_eda.csv"

# load already-cleaned analysis table (or re-clean the climate table)
d = pd.read_csv(TABLE) if TABLE.exists() else load_and_clean(
    ROOT / "data/processed/portugal/modelling_table_analysis.csv")
d = min_points_floor(d, min_pts=10)
print(f"modelling on {len(d)} points, {d.fire_id.nunique()} fires\n")

for RESP in ["R80P_NDVI", "RRI_NDVI"]:
    print(f"################  response = {RESP}  ################")
    print("--- nested delta-R2 (LOFO) ---")
    print(nested_deltaR2(d, RESP).to_string(index=False))
    r2b, imp = block_importance(d, RESP)
    print(f"\n--- block permutation importance (full-model LOFO R2={r2b}) ---")
    for b, v in imp.items(): print(f"  {b:11s} {v}")
    o, per = loyo(d, RESP)
    print(f"\n--- LOYO robustness: overall R2={o} | per-year {per} ---\n")
