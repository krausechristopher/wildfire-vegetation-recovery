"""Clip COS-typed forest to the usable fires -> sampling frame + composition.
Run: pixi run python code/scripts/02_clip_composition.py
"""
from pathlib import Path
import geopandas as gpd

from burnrec.fire.compose import (clip_forest_to_fires, fire_composition,
                                   composition_summary)

ROOT = Path(__file__).resolve().parents[2]
COS   = ROOT / "data/processed/portugal/cos/cos2015_typed.parquet"
FIRES = ROOT / "data/interim/portugal/fires/icnf_candidates.parquet"
OUT_FRAME = ROOT / "data/processed/portugal/forest_in_fires.parquet"
OUT_COMP  = ROOT / "data/processed/portugal/fire_composition.csv"

print("loading COS-typed forest + usable fires...", flush=True)
cos = gpd.read_parquet(COS)
fires = gpd.read_parquet(FIRES)
print(f"  {len(cos):,} COS polygons | {len(fires)} fires", flush=True)

print("clipping forest to fires (sampling frame)...", flush=True)
frame = clip_forest_to_fires(cos, fires, fire_id_col="Cod_SGIF")
print(f"  {len(frame):,} typed forest patches inside fires", flush=True)

print("building per-fire composition...", flush=True)
comp = fire_composition(frame, fires, fire_id_col="Cod_SGIF")

OUT_FRAME.parent.mkdir(parents=True, exist_ok=True)
frame.to_parquet(OUT_FRAME, index=False)
comp.to_csv(OUT_COMP, index=False)

composition_summary(comp)
print(f"\nwrote sampling frame -> {OUT_FRAME}")
print(f"wrote composition    -> {OUT_COMP}")
