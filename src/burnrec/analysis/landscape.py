"""
src/burnrec/analysis/landscape.py
Landscape-context predictors -- the block the hypothesis names but the model
was thin on. Computed locally from fire perimeters + sample points (no GEE).

  dist_edge_m : distance from each point to its fire's perimeter boundary.
                Points near the edge are close to the UNBURNED matrix (external
                seed source, edge effects); interior points are far -> harder
                recolonisation, especially for wind-dispersed SEEDERS. This is
                the standard core-vs-edge / distance-to-seed-source proxy.
  fire_ha     : total fire size (larger fire -> more isolated interior).
  log_fire_ha : log10 fire size (size is heavy-tailed: 517-67,911 ha).

CAVEAT: dist_edge_m measures distance to the unburned *matrix* (whatever is
outside the perimeter), not specifically unburned *forest*. A distance-to-
unburned-forest refinement (COS forest minus burns) is possible but heavier;
dist_edge_m is the standard, defensible first landscape variable. State this.

Requires: geopandas, pandas, numpy.
"""
import numpy as np
import pandas as pd
import geopandas as gpd

EQUAL_AREA = "EPSG:3035"


def distance_to_edge(points, fires, fire_id="Cod_SGIF"):
    """Per-point distance (m) to its own fire's perimeter boundary."""
    points = points.to_crs(EQUAL_AREA)
    fires = fires.to_crs(EQUAL_AREA)
    out = []
    for fid, sub in points.groupby(fire_id):
        fg = fires[fires[fire_id] == fid]
        if len(fg) == 0:
            continue
        boundary = fg.geometry.boundary.union_all()
        s = sub[["point_id"]].copy()
        s["dist_edge_m"] = sub.geometry.distance(boundary).values
        out.append(s)
    return pd.concat(out, ignore_index=True)


def add_landscape(modelling_df, points, fires, fire_id="Cod_SGIF"):
    """Join dist_edge_m + fire_ha + log_fire_ha onto the modelling table."""
    fires = fires.to_crs(EQUAL_AREA).copy()
    fires["fire_ha"] = fires.geometry.area / 1e4

    de = distance_to_edge(points, fires, fire_id)
    m = modelling_df.merge(de, on="point_id", how="left")
    m = m.merge(fires[[fire_id, "fire_ha"]], left_on="fire_id" if "fire_id" in m else fire_id,
                right_on=fire_id, how="left")
    m["log_fire_ha"] = np.log10(m["fire_ha"].clip(lower=1))
    return m


def points_from_table(modelling_df):
    """Rebuild point geometries from x_3035/y_3035 (if a points file isn't handy)."""
    return gpd.GeoDataFrame(
        modelling_df[["point_id", "fire_id"]].rename(columns={"fire_id": "Cod_SGIF"}),
        geometry=gpd.points_from_xy(modelling_df.x_3035, modelling_df.y_3035),
        crs=EQUAL_AREA)
