"""
src/burnrec/fire/compose.py
Clip COS-typed forest to fire perimeters -> per-fire functional composition
+ the typed-forest-within-fires layer that becomes the sampling frame.

Two outputs:
  forest_in_fires : every typed forest/agroforestry COS patch inside a burn,
                    carrying its traits + fire id. This is the SAMPLING FRAME.
  composition     : one row per fire -- % resprouter/seeder, dominant species &
                    origin, typed-forest area. The readable answer to
                    "what regeneration strategy dominates each burn".

All areas in ETRS89-LAEA (EPSG:3035). Traits come from cos2015_typed.parquet;
fire perimeters + ICNF context (AreaHaPov/Mato/Agri) from the scoped inventory.

Requires: geopandas, pandas, numpy
"""
import geopandas as gpd
import numpy as np
import pandas as pd

EQUAL_AREA = "EPSG:3035"
FOREST_CLASSES = ("forest", "agroforestry")
TRAIT_COLS = ["veg_class", "stand_origin", "resprout_capacity",
              "postfire_seeder", "serotiny", "sp_name", "typing_level"]


def _ea(gdf):
    if gdf.crs is None:
        raise ValueError("missing CRS")
    return gdf.to_crs(EQUAL_AREA) if gdf.crs.to_string() != EQUAL_AREA else gdf


def _wmean(vals, w):
    """Weighted mean ignoring NaN values."""
    v = np.asarray(vals, float); ww = np.asarray(w, float)
    m = ~np.isnan(v)
    return np.average(v[m], weights=ww[m]) if m.any() and ww[m].sum() > 0 else np.nan


def clip_forest_to_fires(cos_typed, fires, fire_id_col="Cod_SGIF",
                         forest_classes=FOREST_CLASSES, typed_only=True):
    """Return typed forest patches clipped to fire perimeters (the sampling frame)."""
    cos = _ea(cos_typed)
    fires = _ea(fires)

    forest = cos[cos["veg_class"].isin(forest_classes)].copy()
    if typed_only:
        forest = forest[forest["resprout_capacity"].notna()]
    forest = forest[[c for c in TRAIT_COLS if c in forest.columns] + ["geometry"]]

    fire_cols = [fire_id_col] + (["Ano"] if "Ano" in fires.columns else [])
    fsub = fires[fire_cols + ["geometry"]]

    # pre-filter forest to patches touching any fire (huge speed-up), then clip
    touch = gpd.sjoin(forest[["geometry"]], fsub[["geometry"]],
                      predicate="intersects").index.unique()
    forest_near = forest.loc[touch]
    clip = gpd.overlay(forest_near, fsub, how="intersection")
    clip["patch_ha"] = clip.geometry.area / 1e4
    return clip[clip["patch_ha"] > 0].reset_index(drop=True)


def fire_composition(clip, fires, fire_id_col="Cod_SGIF"):
    """Per-fire functional composition table (one row per fire)."""
    g = clip.copy()
    g["is_resprouter"] = g["resprout_capacity"] >= 0.5
    g["is_seeder"] = (g["resprout_capacity"] < 0.5) & (g["postfire_seeder"] > 0)

    fires_ea = _ea(fires)
    fire_area = (fires_ea.set_index(fire_id_col).geometry.area / 1e4)
    icnf_ctx = [c for c in ("AreaHaPov", "AreaHaMato", "AreaHaAgri")
                if c in fires.columns]
    ctx = fires.set_index(fire_id_col)[icnf_ctx] if icnf_ctx else None

    rows = []
    for fid, s in g.groupby(fire_id_col):
        A = s["patch_ha"].sum()
        rec = {
            fire_id_col: fid,
            "Ano": s["Ano"].iloc[0] if "Ano" in s.columns else None,
            "fire_area_ha": round(float(fire_area.get(fid, np.nan)), 1),
            "typed_forest_ha": round(A, 1),
            "mean_resprout": round(_wmean(s["resprout_capacity"], s["patch_ha"]), 3),
            "mean_seeder": round(_wmean(s["postfire_seeder"], s["patch_ha"]), 3),
            "mean_serotiny": round(_wmean(s["serotiny"], s["patch_ha"]), 3),
            "pct_resprouter": round(s.loc[s.is_resprouter, "patch_ha"].sum() / A, 3),
            "pct_seeder": round(s.loc[s.is_seeder, "patch_ha"].sum() / A, 3),
            "dominant_species": s.groupby("sp_name")["patch_ha"].sum().idxmax(),
            "dominant_origin": s.groupby("stand_origin")["patch_ha"].sum().idxmax(),
            "pct_native": round(s.loc[s.stand_origin == "native", "patch_ha"].sum() / A, 3),
            "pct_plantation": round(s.loc[s.stand_origin == "plantation", "patch_ha"].sum() / A, 3),
            "pct_invasive": round(s.loc[s.stand_origin == "invasive", "patch_ha"].sum() / A, 3),
            "n_patches": len(s),
        }
        if ctx is not None and fid in ctx.index:
            for c in icnf_ctx:
                rec[c] = ctx.loc[fid, c]
        rows.append(rec)

    comp = pd.DataFrame(rows)
    comp["typed_forest_frac"] = (comp["typed_forest_ha"] / comp["fire_area_ha"]).round(3)
    return comp


def composition_summary(comp):
    print("=== per-fire functional composition ===")
    print(f"fires with typed forest: {len(comp)}")
    print("\npct_resprouter across fires (distribution):")
    print(comp["pct_resprouter"].describe()[["min", "25%", "50%", "75%", "max"]].round(2).to_string())
    print("\ndominant species (fires per class):")
    print(comp["dominant_species"].value_counts().to_string())
    print("\ndominant stand origin (fires per class):")
    print(comp["dominant_origin"].value_counts().to_string())
    resp_dom = (comp["pct_resprouter"] > comp["pct_seeder"]).sum()
    print(f"\nresprouter-dominated fires: {resp_dom} | seeder-dominated: {len(comp) - resp_dom}")
