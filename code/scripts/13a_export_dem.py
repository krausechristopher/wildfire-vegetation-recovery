"""Export a 200 m Copernicus GLO-30 DEM of mainland Portugal (PT-TM06, EPSG:3763)
for the hillshade in the study area figure. Optional; run once:

    EE_PROJECT=<your-gee-project> pixi run python code/scripts/13a_export_dem.py

then download pt_dem_200m.tif from Google Drive into data/boundaries/.
"""
import os
import ee

EE_PROJECT   = os.environ.get("EE_PROJECT", "your-gee-project")
DRIVE_FOLDER = "burnrec_export2"
ee.Initialize(project=EE_PROJECT)

col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
dem = col.mosaic().setDefaultProjection(col.first().projection())
region = ee.Geometry.Rectangle([-9.8, 36.8, -6.0, 42.3])

ee.batch.Export.image.toDrive(
    image=dem.unmask(0).toInt16(), description="pt_dem_200m", folder=DRIVE_FOLDER,
    fileNamePrefix="pt_dem_200m", region=region, crs="EPSG:3763", scale=200,
    maxPixels=1e9).start()
print("export started -> check the GEE Tasks tab, then download pt_dem_200m.tif "
      f"from the Drive folder '{DRIVE_FOLDER}' into data/boundaries/")
