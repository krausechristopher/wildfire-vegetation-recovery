"""Generate stratified, capped, spaced sample points inside burned forest.
Run: pixi run python code/scripts/04_sampling.py
"""
from pathlib import Path
import geopandas as gpd

from burnrec.sampling.points import sample_points, sampling_report

ROOT  = Path(__file__).resolve().parents[2]
FRAME = ROOT / "data/processed/portugal/forest_in_fires.parquet"
OUT   = ROOT / "data/processed/portugal/sample_points.parquet"

N_PER_FIRE   = 200     # cap per fire (mega-fires can't dominate)
MIN_SPACING  = 90      # metres (>= 3 Landsat pixels) -> less spatial autocorrelation

print("loading sampling frame...", flush=True)
frame = gpd.read_parquet(FRAME)
print(f"  {len(frame):,} forest patches across {frame['Cod_SGIF'].nunique()} fires", flush=True)

print("generating sample points...", flush=True)
pts = sample_points(frame, n_per_fire=N_PER_FIRE, min_spacing_m=MIN_SPACING, seed=42)

OUT.parent.mkdir(parents=True, exist_ok=True)
pts.to_parquet(OUT, index=False)
sampling_report(pts)
print(f"\nwrote {len(pts):,} points -> {OUT}")
print("Next: export these to GEE and sample the recovery image + predictors at each point.")
