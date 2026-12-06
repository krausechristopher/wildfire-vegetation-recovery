"""
src/burnrec/sampling/extract.py
Sample the Landsat recovery image + topography at the sample points (GEE).
 
For each fire: build its per-fire recovery image (response + severity + QC),
add the global topography block, sampleRegions at that fire's points, merge.
 
Topography (Copernicus GLO-30 DEM): elevation, slope, northness=cos(aspect),
eastness=sin(aspect). Climate (SPEI/aridity) is fire-level -> joined separately.
 
Requires: earthengine-api (ee); imports the recovery image builder.
"""
import ee
from burnrec.recovery.landsat import fire_recovery_image
 
 
def topography_image():
    """Elevation + slope + aspect(N/E) from Copernicus GLO-30, computed in the
    DEM's NATIVE projection so slope/aspect are correct (mosaicking drops the
    projection -> Terrain would otherwise compute at the wrong scale and mask
    a large fraction of pixels). Sentinel -9999 for genuinely masked pixels."""
    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    proj = dem_col.first().projection()               # native ~30 m projection
    dem = dem_col.mosaic().setDefaultProjection(proj)  # <-- the fix
 
    terrain = ee.Terrain.products(dem)                 # elevation/slope/aspect/hillshade
    slope = terrain.select("slope").rename("slope")
    aspect = terrain.select("aspect").multiply(3.14159265 / 180.0)
 
    topo = (dem.rename("elevation")
            .addBands([slope,
                       aspect.cos().rename("northness"),
                       aspect.sin().rename("eastness")]))
    return topo.unmask(-9999)
 
 
def sample_recovery_at_points(points_fc, fires_fc, scale=30, tile_scale=4,
                              fire_id="Cod_SGIF"):
    """FeatureCollection of sampled points (recovery + topography + traits)."""
    topo = topography_image()
 
    def per_fire(fire):
        fire = ee.Feature(fire)
        fid = fire.get(fire_id)
        img = fire_recovery_image(fire).addBands(topo)
        pts = points_fc.filter(ee.Filter.eq(fire_id, fid))
        return img.sampleRegions(collection=pts, scale=scale,
                                 tileScale=tile_scale, geometries=True)
 
    return ee.FeatureCollection(fires_fc.map(per_fire)).flatten()
 
 
RESPONSE_BANDS = [
    "RRI_NDVI", "R80P_NDVI", "RVI_NDVI", "RRI_EVI", "R80P_EVI", "RVI_EVI",
    "RRI_NBR", "R80P_NBR", "RVI_NBR", "dNBR", "RdNBR",
    "NDVI_pre", "NDVI_post", "NDVI_rec", "nobs_pre", "nobs_post", "nobs_rec",
]
TOPO_BANDS = ["elevation", "slope", "northness", "eastness"]
POINT_PROPS = ["point_id", "Cod_SGIF", "Ano", "resprout_capacity",
               "postfire_seeder", "serotiny", "stand_origin", "sp_name",
               "x_3035", "y_3035"]
EXPORT_SELECTORS = POINT_PROPS + RESPONSE_BANDS + TOPO_BANDS