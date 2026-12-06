"""Sample the recovery image + topography at the sample points (GEE) -> export table.
Run: pixi run python code/scripts/05_extract.py

CHECK ALSO: 05_extract_GEE_file_conversion.py

ONE-TIME SETUP (assets, because 12k points can't go inline):
  1. run prep below -> writes data/processed/portugal/points_ee.parquet (NaN-clean, x/y added)
  2. upload as assets (Code Editor uploader, or `earthengine upload table`):
       projects/your-gee-project/assets/sample_points     (the points)
       projects/your-gee-project/assets/fire_perimeters    (fires: needs fire_year, pre_year)
  3. set the asset ids below, comment out the prep block, run to launch the export.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import ee

from burnrec.sampling.extract import sample_recovery_at_points, EXPORT_SELECTORS
from burnrec.recovery.landsat import PHENO_END_DOY

EE_PROJECT   = "your-gee-project"
POINTS_ASSET = "projects/your-gee-project/assets/sample_points"
FIRES_ASSET  = "projects/your-gee-project/assets/fire_perimeters"
DRIVE_FOLDER = "burnrec_export2" # needed to change that temporarly as GEE had suddenly issues with exporting to "burnrec_export", tasks finished, but no CSV were delivered to the GoogleDrive folder

ROOT   = Path(__file__).resolve().parents[2]
POINTS = ROOT / "data/processed/portugal/sample_points.parquet"
FIRES  = ROOT / "data/interim/portugal/fires/icnf_candidates.parquet"


# ---- STEP 1: prep upload-ready files (run once, then upload, then comment out) ----
def prep_assets():
    pts = gpd.read_parquet(POINTS)
    xy = pts.geometry  # already EPSG:3035
    pts["x_3035"], pts["y_3035"] = xy.x, xy.y
    # NaN-clean point properties (GEE rejects NaN); serotiny NaN -> -1 sentinel
    for c in ("resprout_capacity", "postfire_seeder", "serotiny"):
        if c in pts.columns:
            pts[c] = pts[c].fillna(-1.0)
    for c in ("stand_origin", "sp_name"):
        pts[c] = pts[c].fillna("unknown").astype(str)
    pts.to_crs("EPSG:4326").to_parquet(ROOT / "data/processed/portugal/points_ee.parquet")

    fires = gpd.read_parquet(FIRES)
    fires["fire_year"] = fires["Ano"].astype(int)
    doy = pd.to_datetime(fires["DH_Inicio"]).dt.dayofyear
    fires["pre_year"] = np.where(doy > PHENO_END_DOY, fires["fire_year"], fires["fire_year"] - 1)
    fires["Cod_SGIF"] = fires["Cod_SGIF"].fillna("").astype(str)
    fires[["Cod_SGIF", "fire_year", "pre_year", "geometry"]].to_crs("EPSG:4326").to_parquet(
        ROOT / "data/processed/portugal/fires_ee.parquet")
    print("wrote points_ee.parquet + fires_ee.parquet -> convert to shp/zip and upload as assets")


ee.Initialize(project=EE_PROJECT)

# --- run once to make upload files, then upload & comment this out ---
#prep_assets()

# ---- STEP 2: extract at points and export (uncomment after assets exist) ----
points_fc = ee.FeatureCollection(POINTS_ASSET)
fires_fc  = ee.FeatureCollection(FIRES_ASSET)
print("points:", points_fc.size().getInfo(), "| fires:", fires_fc.size().getInfo())

table = sample_recovery_at_points(points_fc, fires_fc, scale=30)
ee.batch.Export.table.toDrive(
     collection=table, description="burnrec_modelling_table",
     folder=DRIVE_FOLDER, fileNamePrefix="modelling_table",
     fileFormat="CSV", selectors=EXPORT_SELECTORS).start()
print("export started -> check GEE Tasks tab, then Drive folder:", DRIVE_FOLDER)
