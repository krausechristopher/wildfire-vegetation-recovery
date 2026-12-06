"""Study-area / strategy / residual maps + main-effect PDP + delta-R2 bar.
Run: pixi run python code/scripts/13_maps.py   (needs contextily for terrain base;
falls back to Portugal outline otherwise -> `pixi add contextily` if wanted)
"""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, geopandas as gpd
from burnrec.analysis.model import BLOCKS, min_points_floor
from burnrec.analysis.interaction import fit_full
from burnrec.analysis.results import oof_residuals
from burnrec.analysis.maps import (study_area_map, strategy_map, residual_map, main_effect_pdp)

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT/"figures"; FIGS.mkdir(exist_ok=True)
d = min_points_floor(pd.read_csv(ROOT/"data/processed/portugal/modelling_table_eda.csv"), 10)
pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.x_3035, d.y_3035), crs="EPSG:3035")
fires = gpd.read_parquet(ROOT/"data/interim/portugal/fires/icnf_candidates.parquet")

study_area_map(fires, pts, FIGS/"fig9_study_area.png")
strategy_map(pts, FIGS/"fig10_strategy_map.png")

rf, X = fit_full(d, "R80P_NDVI", sum(BLOCKS.values(), []))
resid, _ = oof_residuals(d, X, "R80P_NDVI")
residual_map(d, resid, FIGS/"fig6_residual_map.png")
main_effect_pdp(rf, X, FIGS/"fig11_main_effect_pdp.png")
print("maps + PDP written to", FIGS)

# README overview figure: location, study fires by year, example fire with points
from burnrec.analysis.maps import study_area_overview
print("overview figure, example fire:", study_area_overview(fires, pts, FIGS/"study_area_overview.png"))
