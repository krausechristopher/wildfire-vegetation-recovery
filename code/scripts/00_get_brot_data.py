"""
Script to download all relevant species trait data. Adjust paths if needed.

Run: pixi run python code/scripts/00_get_brot_data.py
"""

import requests
import sys
import pathlib
from pathlib import Path

# Add project root (adjust if notebook or script depth changes)
def get_project_root() -> Path:
    """Works both as a script (__file__) and inside a Jupyter notebook."""
    if "__file__" in globals():
        return Path(__file__).resolve().parents[2] # adjust based on your script location, otherwise data folder will be placed inside     your script folder, check with "print(ROOT)"
    return Path.cwd().parents[2]

ROOT  = get_project_root()
print(ROOT)


COLLECTION_ID = 3843841
out = pathlib.Path(ROOT / "data/raw/brot"); out.mkdir(parents=True, exist_ok=True)

arts = requests.get(
    f"https://api.figshare.com/v2/collections/{COLLECTION_ID}/articles",
    params={"page_size": 100}).json()

print("-----------------------------------------------------")
print(arts)
print("-----------------------------------------------------")

for a in arts:
    det = requests.get(f"https://api.figshare.com/v2/articles/{a['id']}").json()
    for f in det["files"]:
        r = requests.get(f["download_url"]); r.raise_for_status()
        (out / f["name"]).write_bytes(r.content)
        print("saved", f["name"])