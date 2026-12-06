"""Type COS2015 polygons with BROT post-fire traits. 

Use after converting shapefile to geoparquet. 

Run: python code/scripts/00_type_vegetation.py

"""
from pathlib import Path
import geopandas as gpd

from burnrec.brot import crosswalk as B
from burnrec.brot.resolver import make_trait_resolver
from burnrec.typing.cos import type_cos_polygons, typing_report

ROOT = Path(__file__).resolve().parents[2]
print(f"Root directory: {ROOT}")
BROT = ROOT / "data/raw/brot"
COS  = ROOT / "data/interim/portugal/cos/cos2015.parquet"
OUT  = ROOT / "data/processed/portugal/cos/cos2015_typed.parquet"

# 1) BROT lookup -> resolver
dat = B.read_robust(BROT / "BROT2_dat.csv")
tax = B.read_robust(BROT / "BROT2_tax.csv")
syn = B.read_robust(BROT / "BROT2_syn.csv")
name2id, genus2ids = B.build_name_resolver(tax, syn)
resolve = make_trait_resolver(B.build_lookup(dat, tax, syn), name2id, genus2ids)

# 2) type COS
cos = gpd.read_parquet(COS)
typed = type_cos_polygons(cos, resolve, label_col="COS15n4_L")

# 3) save
OUT.parent.mkdir(parents=True, exist_ok=True)
typed.to_parquet(OUT, index=False)
typing_report(typed)
print(f"\nwrote {OUT}")
