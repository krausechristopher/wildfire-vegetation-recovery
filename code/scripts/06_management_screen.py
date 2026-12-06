"""Post-fire management/disturbance screen -> management_flagged per point.
Run: pixi run python code/scripts/06_management_screen.py
 
Uses the SAME uploaded assets as extraction. One-fire check first, then export.
Join management_flags.csv onto the modelling table by point_id.
"""
import ee
from burnrec.recovery.screen import (management_image, sample_flags_at_points,
                                      DROP_THRESHOLD)
 
EE_PROJECT   = "your-gee-project"
POINTS_ASSET = "projects/your-gee-project/assets/sample_points"
FIRES_ASSET  = "projects/your-gee-project/assets/fire_perimeters"
DRIVE_FOLDER = "burnrec_export2" # needed to change that temporarly as GEE had suddenly issues with exporting to "burnrec_export", tasks finished, but no CSV were delivered to the GoogleDrive folder
 
ee.Initialize(project=EE_PROJECT)
 
points_fc = ee.FeatureCollection(POINTS_ASSET)
fires_fc  = ee.FeatureCollection(FIRES_ASSET)
print("points:", points_fc.size().getInfo(), "| fires:", fires_fc.size().getInfo())
 
# --- sanity: flagged fraction on a few fires (expect small-ish, e.g. 0.02-0.4) ---
#print("\none-fire-per check (flagged fraction):")
#for i in range(3):
#    f = ee.Feature(fires_fc.toList(3).get(i))
#    frac = management_image(f).select("management_flagged").reduceRegion(
#        ee.Reducer.mean(), f.geometry(), scale=100, maxPixels=1e9, bestEffort=True).getInfo()
#    print(f"  {f.get('Cod_SGIF').getInfo()}: {frac}")
 
# --- full export (uncomment once the fractions look ecologically plausible) ---
table = sample_flags_at_points(points_fc, fires_fc, scale=30)
ee.batch.Export.table.toDrive(
    collection=table, description="burnrec_mgmt_flags",
    folder=DRIVE_FOLDER, fileNamePrefix="management_flags",
    fileFormat="CSV",
    selectors=["point_id", "Cod_SGIF", "management_flagged", "post_drop_mag"]).start()
print("export started -> join management_flags.csv onto the modelling table by point_id")