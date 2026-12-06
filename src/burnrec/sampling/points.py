"""
src/burnrec/sampling/points.py
Generate the stratified, capped, spatially-thinned sample points.

Draws points INSIDE the typed forest patches within each fire (the sampling
frame from 02_clip_composition), then:
  * CAPS at n_per_fire  -> a 68,000 ha mega-fire contributes no more than a
    600 ha fire, so the giants can't dominate (with Leave-One-Fire-Out, this is
    what keeps a few 2017 mega-fires from being the whole dataset);
  * THINS to a minimum spacing -> reduces spatial autocorrelation /
    pseudoreplication (recovery is correlated over ~100s of m);
  * TAGS each point with its patch's traits + fire id (for LOFO grouping).

Severity-based stratification is deferred to AFTER extraction (dNBR isn't known
until the GEE step); here points are area-weighted within forest, which
naturally represents the functional composition, and each point keeps its
functional traits so post-hoc balancing is possible.

Output points are sampled at Landsat scale later; keep min_spacing >= ~90 m
(3 x 30 m pixels) so neighbouring points aren't the same pixel neighbourhood.

Requires: geopandas, numpy, pandas, scipy
"""
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EQUAL_AREA = "EPSG:3035"
TRAIT_COLS = ("Ano", "resprout_capacity", "postfire_seeder", "serotiny",
              "stand_origin", "sp_name", "veg_class", "typing_level")


def _greedy_thin(coords, min_dist, cap):
    """Greedily keep points that are >= min_dist from all already-kept points."""
    kept_idx, kept_xy = [], []
    for i in range(len(coords)):
        if not kept_xy:
            kept_idx.append(i); kept_xy.append(coords[i]); continue
        d, _ = cKDTree(np.asarray(kept_xy)).query(coords[i])
        if d >= min_dist:
            kept_idx.append(i); kept_xy.append(coords[i])
            if len(kept_idx) >= cap:
                break
    return kept_idx


def sample_points(frame, n_per_fire=200, min_spacing_m=90, oversample=6,
                  fire_col="Cod_SGIF", trait_cols=TRAIT_COLS, seed=42):
    """Return a GeoDataFrame of sample points (one row per point)."""
    frame = frame.to_crs(EQUAL_AREA)
    cols = [c for c in trait_cols if c in frame.columns]
    out = []

    for fid, patches in frame.groupby(fire_col):
        area_geom = patches.union_all()
        n_cand = n_per_fire * oversample
        cand = (gpd.GeoSeries([area_geom], crs=EQUAL_AREA)
                .sample_points(n_cand, rng=seed).explode(index_parts=False)
                .reset_index(drop=True))
        if len(cand) == 0:
            continue
        xy = np.column_stack([cand.geometry.x.values, cand.geometry.y.values])
        # shuffle so thinning isn't biased by generation order
        order = np.random.default_rng(seed).permutation(len(xy))
        xy, cand = xy[order], cand.iloc[order].reset_index(drop=True)
        keep = _greedy_thin(xy, min_spacing_m, n_per_fire)

        pts = gpd.GeoDataFrame(geometry=cand.geometry.iloc[keep].values, crs=EQUAL_AREA)
        pts[fire_col] = fid
        # recover each point's patch traits (which patch it fell inside)
        pts = gpd.sjoin(pts, patches[cols + ["geometry"]], predicate="within",
                        how="left").drop(columns=["index_right"])
        pts = pts[~pts.index.duplicated(keep="first")]   # boundary safety
        out.append(pts)

    result = gpd.GeoDataFrame(pd.concat(out, ignore_index=True), crs=EQUAL_AREA)
    result["point_id"] = [f"{r[fire_col]}_{i}" for i, r in result.iterrows()]
    return result


def sampling_report(points, fire_col="Cod_SGIF"):
    print("=== sampling report ===")
    print(f"total points: {len(points)}  across {points[fire_col].nunique()} fires")
    per = points.groupby(fire_col).size()
    print(f"points/fire: median {per.median():.0f}, min {per.min()}, max {per.max()}")
    if "stand_origin" in points.columns:
        print("\npoints by stand_origin:")
        print(points["stand_origin"].value_counts().to_string())
    if "resprout_capacity" in points.columns:
        rp = (points["resprout_capacity"] >= 0.5).sum()
        print(f"\nresprouter points: {rp} | seeder-ish points: {len(points) - rp}")
