"""
Convert sampling outputs to GEE usable file formats.

Run: pixi run python code/scripts/05_extract_GEE_file_conversion.py

"""

import geopandas as gpd
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORTUGAL_DATA = Path("data/processed/portugal")

# --- POINTS -> CSV (lon/lat preserved, all property names intact) ---
pts = gpd.read_parquet(PORTUGAL_DATA / "points_ee.parquet")     # already EPSG:4326
df = pts.drop(columns="geometry").copy()
df["lon"] = pts.geometry.x
df["lat"] = pts.geometry.y
df.to_csv(PORTUGAL_DATA / "points_ee.csv", index=False)
print(f"points_ee.csv: {len(df)} rows, cols: {list(df.columns)}")

# --- FIRES -> zipped shapefile ---
fires = gpd.read_parquet(PORTUGAL_DATA / "fires_ee.parquet")    # EPSG:4326
shp_dir = PORTUGAL_DATA / "fires_shp"
shp_dir.mkdir(exist_ok=True)
fires.to_file(shp_dir / "fires_ee.shp")
shutil.make_archive(str(PORTUGAL_DATA / "fires_ee"), "zip", shp_dir)
print(f"fires_ee.zip written ({len(fires)} fires)")