"""Per-fire climate covariates (TerraClimate) -> join onto the modelling table.
Run: pixi run python code/scripts/07_climate.py

Uses the uploaded fire_perimeters asset. One small getInfo (67 fires), then a
local join by Cod_SGIF. Point the MODELLING path at your management-merged table.
"""
from pathlib import Path
import pandas as pd
import ee

from burnrec.climate.terraclimate import climate_table

EE_PROJECT  = "your-gee-project"
FIRES_ASSET = "projects/your-gee-project/assets/fire_perimeters"
ee.Initialize(project=EE_PROJECT)

ROOT = Path(__file__).resolve().parents[2]
MODELLING = ROOT / "data/processed/portugal/modelling_table_management_flags.csv"   # mgmt-merged
OUT_CLIM  = ROOT / "data/processed/portugal/climate_by_fire.csv"
OUT_FINAL = ROOT / "data/processed/portugal/modelling_table_climate.csv"

print("computing per-fire climate from TerraClimate...", flush=True)
fires_fc = ee.FeatureCollection(FIRES_ASSET)
clim = climate_table(fires_fc)
clim.to_csv(OUT_CLIM, index=False)
print(f"  climate for {len(clim)} fires:")
print(clim.describe()[["drought_recovery", "drought_establish", "map_mm", "aridity_idx"]].round(2).to_string())

print("\njoining onto modelling table...", flush=True)
mt = pd.read_csv(MODELLING)
merged = mt.merge(clim, on="Cod_SGIF", how="left")
miss = merged["drought_recovery"].isna().sum()
if miss:
    print(f"  WARNING: {miss} rows got no climate (check fire id match / TerraClimate lag)")
merged.to_csv(OUT_FINAL, index=False)
print(f"wrote {OUT_FINAL}  ({merged.shape[0]} rows, {merged.shape[1]} cols)")
print("\nthis is the full modelling table: response + severity + traits + topo + management + climate")
