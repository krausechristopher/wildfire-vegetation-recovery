"""
src/burnrec/fire/scope.py
Scope raw ICNF fire perimeters down to a usable study inventory.

Filters (configurable), applied efficiently -- the expensive COS overlay and the
re-burn check run only on size-passing candidates, not the tens of thousands of
tiny national fires:
  1. fire year in the study window        (candidate_years)
  2. big enough to sample                 (min_area_ha)      <- cheap pre-filter
  3. forest-dominated                     (min_forest_frac)  <- authoritative: COS overlay
  4. NOT re-burned within recovery window (recovery_years)
  5. (optional) Mediterranean             (med_zone polygon OR nuts3_keep list)

All geometry work is in ETRS89-LAEA (EPSG:3035) so hectares/overlaps are correct.
ICNF's own AreaHaPov/AreaHaPoly is kept as a FREE cross-check (icnf_forest_frac),
but the COS-derived forest_frac -- tied to the species you actually type -- is
the one the 'keep' decision uses. DH_Inicio (fire date) rides through to output
for later Sentinel-2 anniversary anchoring.

Requires: geopandas, pandas, numpy
"""
import geopandas as gpd
import numpy as np
import pandas as pd

EQUAL_AREA = "EPSG:3035"
FOREST_CLASSES = ("forest", "agroforestry")


def _equal_area(gdf):
    if gdf.crs is None:
        raise ValueError("GeoDataFrame has no CRS; set it before scoping.")
    return gdf.to_crs(EQUAL_AREA)


def cos_forest_frac(cand_ea, forest_typed, forest_classes=FOREST_CLASSES):
    """Authoritative forest fraction per fire, from the COS-typed polygons."""
    cand = cand_ea.copy()
    cand["_fid"] = np.arange(len(cand))
    forest = _equal_area(forest_typed)
    forest = forest[forest["veg_class"].isin(forest_classes)][["geometry"]]
    inter = gpd.overlay(cand[["_fid", "geometry"]], forest, how="intersection")
    if len(inter):
        inter["_a"] = inter.geometry.area
        fa = inter.groupby("_fid")["_a"].sum()
    else:
        fa = pd.Series(dtype=float)
    cand["forest_area_ha"] = cand["_fid"].map(fa).fillna(0.0) / 1e4
    cand["forest_frac"] = cand["forest_area_ha"] / (cand.geometry.area / 1e4)
    return cand


def flag_reburn(fires_ea, evaluate_mask, year_col, recovery_years=5,
                min_overlap_frac=0.02):
    """Re-burn flag for the evaluated (candidate) fires vs ALL later fires."""
    geoms = fires_ea.geometry.values
    years = fires_ea[year_col].values
    areas = fires_ea.geometry.area.values
    sidx = fires_ea.sindex
    reburn = np.zeros(len(fires_ea), dtype=bool)
    for i in np.where(np.asarray(evaluate_mask))[0]:
        geom, y, a = geoms[i], years[i], areas[i]
        if a <= 0:
            continue
        ov = 0.0
        for j in sidx.intersection(geom.bounds):
            if j == i:
                continue
            yj = years[j]
            if yj <= y or yj > y + recovery_years:
                continue
            g = geoms[j]
            if geom.intersects(g):
                ov += geom.intersection(g).area
        reburn[i] = (ov / a) >= min_overlap_frac
    return reburn


def scope_fires(fires, forest_typed, year_col="Ano", candidate_years=range(2016, 2021),
                min_area_ha=500, min_forest_frac=0.5, recovery_years=5,
                med_zone=None, nuts3_keep=None, forest_classes=FOREST_CLASSES):
    """Return all fires with scoping columns + a 'keep' flag."""
    f = _equal_area(fires).reset_index(drop=True).copy()
    f["area_ha"] = f.geometry.area / 1e4

    # ICNF native forest fraction -- free cross-check (not the decision).
    # Total-area field name drifts between years: AreaHaSIG (shp) / AreaHaPoly (REST).
    total_col = next((c for c in ("AreaHaSIG", "AreaHaPoly") if c in f.columns), None)
    if total_col and "AreaHaPov" in f.columns:
        denom = f[total_col].replace(0, np.nan)
        f["icnf_forest_frac"] = (f["AreaHaPov"] / denom).clip(0, 1)

    f["in_window"] = f[year_col].isin(set(candidate_years))
    f["big_enough"] = f["area_ha"] >= min_area_ha
    cand_mask = (f["in_window"] & f["big_enough"]).to_numpy()

    # authoritative COS forest fraction -- candidates only (the expensive step)
    f["forest_frac"] = np.nan
    f["forest_area_ha"] = np.nan
    if cand_mask.any():
        cand = cos_forest_frac(f.loc[cand_mask], forest_typed, forest_classes)
        f.loc[cand_mask, "forest_frac"] = cand["forest_frac"].to_numpy()
        f.loc[cand_mask, "forest_area_ha"] = cand["forest_area_ha"].to_numpy()
    f["forest_ok"] = f["forest_frac"] >= min_forest_frac

    # re-burn -- candidates checked against ALL later fires
    f["reburned"] = flag_reburn(f, cand_mask, year_col, recovery_years)

    # Mediterranean filter: explicit polygon, else NUTS-III whitelist, else keep all
    if med_zone is not None:
        mz = _equal_area(med_zone).union_all()
        f["in_med"] = f.geometry.centroid.within(mz)
    elif nuts3_keep is not None and "PI_NUTS3" in f.columns:
        f["in_med"] = f["PI_NUTS3"].isin(set(nuts3_keep))
    else:
        f["in_med"] = True

    f["keep"] = (f["in_window"] & f["big_enough"] & f["forest_ok"]
                 & (~f["reburned"]) & f["in_med"])
    return f


def scope_report(scoped, year_col="Ano"):
    s = scoped[scoped["in_window"]]
    print("=== ICNF fire scoping (candidate years) ===")
    print(f"fires in window:           {len(s)}")
    if len(s):
        print(f"  >= size threshold:       {int(s.big_enough.sum())} "
              f"(median {s.loc[s.big_enough,'area_ha'].median():.0f} ha)")
        print(f"  forest-dominated (COS):  {int((s.forest_ok).sum())}")
        if "icnf_forest_frac" in s.columns:
            both = s[s.big_enough]
            print(f"  (ICNF cross-check: median forest frac "
                  f"{both['icnf_forest_frac'].median():.2f})")
        print(f"  re-burned (excluded):    {int(s.reburned.sum())}")
        print(f"  in Mediterranean zone:   {int(s.in_med.sum())}")
    keep = scoped[scoped["keep"]]
    print(f"\n>>> USABLE fires: {len(keep)} <<<")
    if len(keep):
        print("\nper year:")
        print(keep[year_col].value_counts().sort_index().to_string())
        print(f"\narea_ha: median {keep.area_ha.median():.0f}, "
              f"min {keep.area_ha.min():.0f}, max {keep.area_ha.max():.0f}")
    return keep
