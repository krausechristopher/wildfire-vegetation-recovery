"""
00_data_acquisition / cos_to_geoparquet.py
Convert the ~1 GB COS2015/2018 national shapefile to a slim GeoParquet.

Why: shapefiles are uncompressed, split across sidecar files, and cap field
names at 10 chars. GeoParquet is one compressed columnar file (typically 5-10x
smaller here) that geopandas reads far faster -- the right working format.

What it does: reads only the columns we need (via pyogrio for speed), reprojects
to a common CRS, and writes GeoParquet. Reprojecting to ETRS89-LAEA (EPSG:3035,
European equal-area) keeps areas correct AND lets Portugal + Spain share one CRS
later. For Portugal-only work you may keep native ETRS89/PT-TM06 (EPSG:3763).

Memory note: the national layer is large. `columns=` keeps only what we need so
the read stays lighter; if RAM is tight, read in bbox tiles and append.

Requires: geopandas, pyogrio, pyarrow

Run: pixi run python code/scripts/00_cos_to_geoparquet.py
"""
from pathlib import Path
import geopandas as gpd

# Add project root (adjust if notebook or script depth changes)
def get_project_root() -> Path:
    """Works both as a script (__file__) and inside a Jupyter notebook."""
    if "__file__" in globals():
        return Path(__file__).resolve().parents[2] # adjust based on your script location, otherwise data folder will be placed inside     your script folder, check with "print(ROOT)"
    return Path.cwd()

ROOT  = get_project_root()
print(ROOT)

COS_SHP    = Path(ROOT / "data/raw/portugal/cos/COS2015v2-S1-shp/COS2015v2-S1.shp")     # <- set to your path
OUT_PARQUET = Path(ROOT / "data/interim/portugal/cos/cos2015.parquet")
TARGET_CRS = "EPSG:3035"        # ETRS89-LAEA (European equal-area). 3763 for PT-only.

# keep the class hierarchy (codes + labels), area, id, geometry; drop the rest
KEEP = ["ID", "COS15n1_L", "COS15n4_C", "COS15n4_L", "Area_ha"]


def convert(shp=COS_SHP, out=OUT_PARQUET, keep=KEEP, target_crs=TARGET_CRS):
    # pyogrio + columns= => fast, low-memory read of only needed fields
    gdf = gpd.read_file(shp, columns=keep, engine="pyogrio")
    print(f"read {len(gdf):,} polygons | source CRS {gdf.crs}")

    if gdf.crs is None:
        raise ValueError("Source has no CRS; set it before reprojecting.")
    if gdf.crs.to_string() != target_crs:
        gdf = gdf.to_crs(target_crs)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(out, index=False)

    src_mb = sum(p.stat().st_size for p in shp.parent.glob(shp.stem + ".*")) / 1e6
    print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB, from ~{src_mb:.0f} MB shapefile)")
    print(f"CRS: {target_crs} | columns: {list(gdf.columns)}")
    return gdf


if __name__ == "__main__":
    convert()
