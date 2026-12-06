"""Add landscape-context predictors (distance-to-edge, fire size) to the table.
Run: pixi run python code/scripts/08_landscape.py

Local, no GEE. Uses the fire perimeters + the sample points (or rebuilds point
geometries from x/y). Writes the modelling table WITH the landscape block.
"""
from pathlib import Path
import pandas as pd
import geopandas as gpd

from burnrec.analysis.landscape import add_landscape, points_from_table

ROOT   = Path(__file__).resolve().parents[2]
TABLE  = ROOT / "data/processed/portugal/modelling_table_climate.csv"
POINTS = ROOT / "data/processed/portugal/sample_points.parquet"
FIRES  = ROOT / "data/interim/portugal/fires/icnf_candidates.parquet"
OUT    = ROOT / "data/processed/portugal/modelling_table_analysis.csv"   # overwrite in place

mt = pd.read_csv(TABLE)
fires = gpd.read_parquet(FIRES)

# prefer the real sample points; fall back to rebuilding from x/y
if POINTS.exists():
    pts = gpd.read_parquet(POINTS)
    if "point_id" not in pts.columns:
        pts = points_from_table(mt)
else:
    pts = points_from_table(mt)

mt2 = add_landscape(mt, pts, fires)
print("landscape block added:")
print(mt2[["dist_edge_m","fire_ha","log_fire_ha"]].describe().loc[["mean","50%","min","max"]].round(1).to_string())
print("\nnull dist_edge_m:", int(mt2["dist_edge_m"].isna().sum()))
mt2.to_csv(OUT, index=False)
print(f"\nwrote {OUT} ({mt2.shape[0]} rows, {mt2.shape[1]} cols)")
