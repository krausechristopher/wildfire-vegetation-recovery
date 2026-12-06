import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
mt = pd.read_csv("data/processed/portugal/modelling_table.csv")
mf = pd.read_csv("data/processed/portugal/management_flags.csv")   # from Drive
mt = mt.merge(mf[["point_id","management_flagged","post_drop_mag"]], on="point_id", how="left")
mt.to_csv("data/processed/portugal/modelling_table_management_flags.csv", index=False)
print("flagged overall:", mt.management_flagged.mean().round(3))
print("\nflagged fraction by stand_origin:")
print(mt.groupby("stand_origin").management_flagged.mean().round(3))