"""Portugal fire inventory from ICNF. Run: pixi run python code/scripts/01_fire_inventory.py

Downloads ICNF annual burned-area shapefiles, scopes them to usable study fires
using the COS-typed forest polygons, and writes the candidate inventory.

Run: pixi run python code/scripts/01_fire_inventory.py
"""
from pathlib import Path
import geopandas as gpd

from burnrec.fire.icnf import load_icnf_years
from burnrec.fire.scope import scope_fires, scope_report

ROOT     = Path(__file__).resolve().parents[2]
FOREST   = ROOT / "data/processed/portugal/cos/cos2015_typed.parquet"
ICNF_DIR = ROOT / "data/raw/portugal/icnf"
OUT      = ROOT / "data/interim/portugal/fires/icnf_candidates.parquet"

CANDIDATE_YEARS = range(2016, 2021)   # 5 undisturbed post-fire years <= 2025
FETCH_YEARS     = range(2016, 2026)   # wider span so the re-burn check sees later fires

print("downloading + loading ICNF perimeters (first run fetches ~10 zips)...", flush=True)
fires = load_icnf_years(FETCH_YEARS, ICNF_DIR, year_col="Ano")
print(f"  {len(fires):,} raw fires {FETCH_YEARS.start}-{FETCH_YEARS.stop-1}", flush=True)
print("  columns:", list(fires.columns), flush=True)   # eyeball the ICNF schema once

print("loading COS-typed forest...", flush=True)
forest = gpd.read_parquet(FOREST)

print("scoping...", flush=True)
scoped = scope_fires(fires, forest, year_col="Ano",
                     candidate_years=CANDIDATE_YEARS,
                     min_area_ha=500, min_forest_frac=0.5, recovery_years=5,
                     med_zone=None)      # later: pass a Koppen Csa/Csb polygon

OUT.parent.mkdir(parents=True, exist_ok=True)
scoped[scoped["keep"]].to_parquet(OUT, index=False)
scope_report(scoped, year_col="Ano")
print(f"\nwrote usable fires -> {OUT}")
