"""
src/burnrec/recovery/sentinel.py
Sentinel-2 post-fire RECOVERY (response variable) + burn SEVERITY, in GEE.
 
RESPONSE VARIABLE -- recovery measured as a PROCESS, not a snapshot:
  Vpre  = pre-fire greenness   (phenology-matched growing season before the fire)
  Vpost = post-fire low        (first post-fire growing season)
  Vrec  = recovery value       (MEAN over post-fire years 3-5 -- a WINDOW, so a
                                single dry year like 2022 can't dominate; this is
                                the fix for the 2017-fires-measured-in-2022 problem)
  RRI  = (Vrec - Vpost)/(Vpre - Vpost)   Relative Recovery Indicator [primary]
                                          = fraction of LOST vegetation regained
  R80P =  Vrec / (0.8*Vpre)               reached 80% of pre-fire?  (>=1 = yes)
  RVI  =  Vrec / Vpre                     recovery ratio (relative state)
Computed for NDVI (primary) and NBR (spectral-recovery sensitivity).
 
SEVERITY (a predictor): extended dNBR = NBR_pre - NBR_post1 (Key & Benson
"extended assessment", using the next growing season -- captures delayed
mortality and needs no exact fire-date window). RdNBR too.
 
KEY CHOICES (state these in Methods):
  * Phenological anchoring: composite the SAME day-of-year window every year, so
    pre/post/recovery are seasonally comparable. Default = peak greenness before
    Mediterranean summer drought (DOY ~105-165). TUNE if your fires' regions
    green earlier/later.
  * Traits are species-level constants (from BROT), so WITHIN a pure-pine fire
    every pixel shares functional type; recovery variation within such fires is
    driven by severity/topography/climate, not functional type.
  * NOT YET climate-normalised by an unburned reference. The 3-5yr window is the
    first-line climate control; reference-normalisation is a documented
    robustness step to add later.
 
CANNOT be run against live GEE from the dev sandbox. First-run plan:
  1. run build for ONE fire, print band stats (03_recovery_metric.py does this),
  2. sanity-check ranges (NDVI_pre ~0.6-0.9 forest; RRI ~0-1; dNBR positive in burn),
  3. then build the collection for all fires (feeds the sampling step).
 
Requires: earthengine-api (ee), authenticated, a Cloud project.
"""
import ee
 
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
PHENO_START_DOY = 105   # ~mid-April  (peak greenness, pre-summer-drought)
PHENO_END_DOY = 165     # ~mid-June
RECOVERY_YEARS = (3, 4, 5)      # post-fire years averaged for Vrec
MAX_CLOUD = 80          # scene-level cloud prefilter (%)
 
 
def mask_s2_sr(img):
    """SCL-based cloud/shadow/snow mask; scale SR to reflectance."""
    scl = img.select("SCL")
    bad = (scl.eq(1).Or(scl.eq(3)).Or(scl.eq(8)).Or(scl.eq(9))
           .Or(scl.eq(10)).Or(scl.eq(11)))     # sat, shadow, cloud med/high, cirrus, snow
    return img.updateMask(bad.Not()).divide(10000).copyProperties(img, ["system:time_start"])
 
 
def _add_indices(img):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    nbr = img.normalizedDifference(["B8", "B12"]).rename("NBR")
    return img.addBands([ndvi, nbr])
 
 
def season_composite(geom, year, start_doy=PHENO_START_DOY, end_doy=PHENO_END_DOY):
    """Cloud-masked median NDVI/NBR over a day-of-year window of one year."""
    year = ee.Number(year)
    col = (ee.ImageCollection(S2_COLLECTION)
           .filterBounds(geom)
           .filter(ee.Filter.calendarRange(year, year, "year"))
           .filter(ee.Filter.calendarRange(start_doy, end_doy, "day_of_year"))
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD))
           .map(mask_s2_sr).map(_add_indices))
    return col.select(["NDVI", "NBR"]).median()
 
 
def _recovery(vpre, vpost, vrec, tag):
    """RRI / R80P / RVI images for one index."""
    rri = vrec.subtract(vpost).divide(vpre.subtract(vpost)).rename("RRI_" + tag)
    r80 = vrec.divide(vpre.multiply(0.8)).rename("R80P_" + tag)
    rvi = vrec.divide(vpre).rename("RVI_" + tag)
    return ee.Image([rri, r80, rvi])
 
 
def fire_recovery_image(fire, start_doy=PHENO_START_DOY, end_doy=PHENO_END_DOY,
                        recovery_years=RECOVERY_YEARS):
    """Build the per-fire multiband recovery + severity image.
 
    Requires the feature to carry NUMERIC properties (set them in Python before
    sending to GEE, to avoid fragile date parsing):
        fire_year : int   -- year of the fire (from Ano)
        pre_year  : int   -- year whose growing season is pre-fire
                             (fire_year if fire postdates the pheno window, else fire_year-1)
    """
    geom = fire.geometry()
    fy = ee.Number(fire.get("fire_year"))
    py = ee.Number(fire.get("pre_year"))
 
    pre = season_composite(geom, py, start_doy, end_doy)
    post1 = season_composite(geom, fy.add(1), start_doy, end_doy)     # recovery low
    rec = (ee.ImageCollection(ee.List(list(recovery_years))
           .map(lambda k: season_composite(geom, fy.add(ee.Number(k)), start_doy, end_doy)))
           .mean())
 
    ndvi_pre, nbr_pre = pre.select("NDVI"), pre.select("NBR")
    ndvi_post, nbr_post = post1.select("NDVI"), post1.select("NBR")
    ndvi_rec, nbr_rec = rec.select("NDVI"), rec.select("NBR")
 
    # extended dNBR (next-season post-fire NBR); scaled x1000 per convention
    dnbr = nbr_pre.subtract(nbr_post).multiply(1000).rename("dNBR")
    rdnbr = dnbr.divide(nbr_pre.abs().sqrt().max(ee.Image(0.001))).rename("RdNBR")
 
    bands = ee.Image([
        ndvi_pre.rename("NDVI_pre"), ndvi_post.rename("NDVI_post"), ndvi_rec.rename("NDVI_rec"),
        nbr_pre.rename("NBR_pre"), nbr_post.rename("NBR_post"), nbr_rec.rename("NBR_rec"),
        dnbr, rdnbr,
        _recovery(ndvi_pre, ndvi_post, ndvi_rec, "NDVI"),   # RRI/R80P/RVI (NDVI, primary)
        _recovery(nbr_pre, nbr_post, nbr_rec, "NBR"),       # RRI/R80P/RVI (NBR, sensitivity)
    ]).clip(geom)
 
    return (bands.set("Cod_SGIF", fire.get("Cod_SGIF"))
                 .set("fire_year", fy))
 
 
def recovery_collection(fires_fc, **kw):
    """ee.ImageCollection: one recovery image per fire (feeds the sampling step)."""
    return ee.ImageCollection(fires_fc.map(lambda f: fire_recovery_image(f, **kw)))