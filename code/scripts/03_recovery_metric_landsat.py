"""Landsat recovery metric -- check all years, now with EVI + clear-obs counts.
Run: pixi run python code/scripts/03_recovery_metric_landsat.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import ee
 
from burnrec.recovery.landsat import (fire_recovery_image, recovery_collection,
                                       PHENO_END_DOY)
 
EE_PROJECT = "your-gee-project"
EE_ASSET   = ""     # "projects/your-gee-project/assets/fire_perimeters" for the full run
ee.Initialize(project=EE_PROJECT)
 
ROOT  = Path(__file__).resolve().parents[2]
print(f"Root directory: {ROOT}")
FIRES = ROOT / "data/interim/portugal/fires/icnf_candidates.parquet"
 
 
def prep_fires_for_ee(fires, simplify_m=0.001):
    f = fires.copy()
    f["fire_year"] = f["Ano"].astype(int)
    doy = pd.to_datetime(f["DH_Inicio"]).dt.dayofyear
    f["pre_year"] = np.where(doy > PHENO_END_DOY, f["fire_year"], f["fire_year"] - 1)
    f["Cod_SGIF"] = f["Cod_SGIF"].fillna("").astype(str)
    f = f[["Cod_SGIF", "fire_year", "pre_year", "geometry"]].to_crs("EPSG:4326")
    if simplify_m:
        f["geometry"] = f.geometry.simplify(simplify_m)
    return f
 
 
def to_ee_inline(f):
    feats = []
    for _, r in f.iterrows():
        geom = ee.Geometry(r.geometry.__geo_interface__)
        props = {"Cod_SGIF": str(r["Cod_SGIF"]),
                 "fire_year": int(r["fire_year"]), "pre_year": int(r["pre_year"])}
        feats.append(ee.Feature(geom, props))
    return ee.FeatureCollection(feats)
 
 
if EE_ASSET:
    fc = ee.FeatureCollection(EE_ASSET)
    print("using asset:", EE_ASSET, "| fires:", fc.size().getInfo())
else:
    fires = prep_fires_for_ee(gpd.read_parquet(FIRES))
    fc = to_ee_inline(fires)
    print(f"{len(fires)} fires prepared inline (simplified)")
 
print("\n=== per-year check: NDVI + EVI baselines, dNBR, clear-obs counts ===")
for yr in (2016, 2017, 2018, 2019, 2020):
    sub = fc.filter(ee.Filter.eq("fire_year", yr))
    if sub.size().getInfo() == 0:
        continue
    t = ee.Feature(sub.first())
    try:
        s = fire_recovery_image(t).select(
            ["NDVI_pre", "EVI_pre", "dNBR", "RRI_NDVI", "R80P_NDVI",
             "nobs_pre", "nobs_rec"]).reduceRegion(
            ee.Reducer.mean(), t.geometry(), scale=100, maxPixels=1e9, bestEffort=True).getInfo()
        print(f"{yr}: NDVI_pre={s['NDVI_pre']:.3f} EVI_pre={s['EVI_pre']:.3f} "
              f"dNBR={s['dNBR']:.0f} R80P={s['R80P_NDVI']:.2f} "
              f"| clear obs pre={s['nobs_pre']:.1f} rec={s['nobs_rec']:.1f}")
    except Exception as e:
        print(f"{yr}: ERROR {str(e)[:70]}")
 
# --- STEP 2 (asset path): coll = recovery_collection(fc) ---