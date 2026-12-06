"""
src/burnrec/fire/icnf.py
Download Portugal burned-area perimeters from ICNF (open, no application).

ICNF serves ONE dataset per year, both as an ArcGIS REST layer and as a direct
zipped shapefile. We use the direct annual downloads -- simplest and robust:

    https://si.icnf.pt/shp/ardida_{year}      # zipped shapefile per year

Confirmed rich attributes (per fire), which we keep:
    Ano                     fire year
    AreaHaPoly              total SIG area (ha)      -- ICNF's own area
    AreaHaPov               forest-stand area (ha)   -- 'povoamentos'
    AreaHaMato              shrubland area (ha)      -- 'mato'
    AreaHaAgri              agricultural area (ha)
    DH_Inicio / DH_Fim      fire start / end datetime  -> anniversary anchoring
    PI_NUTS3 / PI_Distrit   region / district        -> Mediterranean split
    Causa_Tipo              cause type
    Cod_SGIF                fire id

Native CRS is EPSG:3763 (ETRS89/PT-TM06). We keep it; scope.py reprojects to
equal-area for measurement.

NOT run against the live service from here -- treat the first download as the
check: run download_year(2017, dest) alone and confirm you get an openable zip.

Requires: requests, geopandas, pandas
"""
from pathlib import Path
import requests
import geopandas as gpd
import pandas as pd

SHP_URL = "https://si.icnf.pt/shp/ardida_{year}"
ICNF_CRS = "EPSG:3763"


def download_year(year, dest_dir, timeout=300):
    """Download one annual ICNF burned-area zip (cached: skip if present)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"ardida_{year}.zip"
    if not out.exists():
        r = requests.get(SHP_URL.format(year=year), timeout=timeout)
        r.raise_for_status()
        out.write_bytes(r.content)
    return out


def load_icnf_years(years, dest_dir, year_col="Ano"):
    """Download (if needed) and stack annual ICNF fires into one GeoDataFrame.

    The file IS the year; we stamp `year_col` from the loop if the attribute is
    missing, so downstream code always has a reliable year column.
    """
    parts = []
    for y in years:
        z = download_year(y, dest_dir)
        g = gpd.read_file(f"zip://{z}")
        if year_col not in g.columns:
            g[year_col] = y
        else:
            g[year_col] = g[year_col].fillna(y)
        if g.crs is None:
            g = g.set_crs(ICNF_CRS)
        parts.append(g.to_crs(ICNF_CRS))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=ICNF_CRS)
