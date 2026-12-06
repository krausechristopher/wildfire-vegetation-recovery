"""
src/burnrec/recovery/landsat.py
Landsat post-fire RECOVERY (response) + burn SEVERITY, in GEE. PRIMARY module.
 
Single-sensor Landsat C2 (L8+L9): one spectral basis for pre/post/recovery (no
cross-sensor bias) and complete coverage back to 2013 (2016 fires get a real
2015 baseline). 30 m; fine for 500-68,000 ha fires.
 
MULTI-INDEX (robustness -- report agreement across indices):
  NDVI (greenness, saturates in dense canopy),
  EVI  (saturation-/soil-corrected greenness),
  NBR  (SWIR-based structural / burn signal).
Recovery per index:  RRI=(Vrec-Vpost)/(Vpre-Vpost) [primary, uses severity],
                     R80P=Vrec/(0.8*Vpre), RVI=Vrec/Vpre [stable, divide by Vpre].
Severity: extended dNBR = NBR_pre - NBR_post1 ; RdNBR.
Recovery = MEAN over post-fire years 3-5 (window, not a single dry year).
 
QUALITY CONTROL:
  * cloud/shadow/snow/CIRRUS masked via QA_PIXEL, then MEDIAN composite;
  * nobs_pre/post/rec = clear-observation COUNT per pixel per window -> filter
    out pixels built from too few images at the sampling step.
 
NOTE (state in Methods): extended dNBR uses next-season NBR, so resprouters
(oaks) may read slightly lower severity than an initial assessment; clean for
the dominant seeder pines. RRI is unstable where (Vpre-Vpost) is tiny (near-
unburned) -> exclude low-dNBR pixels and lead with R80P/RVI.
 
Requires: earthengine-api (ee), authenticated, a Cloud project.
"""
import ee
 
L8 = "LANDSAT/LC08/C02/T1_L2"
L9 = "LANDSAT/LC09/C02/T1_L2"
PHENO_START_DOY = 90
PHENO_END_DOY = 180
RECOVERY_YEARS = (3, 4, 5)
MAX_CLOUD = 80
INDICES = ("NDVI", "EVI", "NBR")
 
 
def _prep(img):
    """QA_PIXEL cloud/shadow/snow/cirrus mask + scale SR + NDVI/EVI/NBR."""
    qa = img.select("QA_PIXEL")
    clear = (qa.bitwiseAnd(1 << 1).eq(0)       # dilated cloud
             .And(qa.bitwiseAnd(1 << 2).eq(0))   # cirrus
             .And(qa.bitwiseAnd(1 << 3).eq(0))   # cloud
             .And(qa.bitwiseAnd(1 << 4).eq(0))   # cloud shadow
             .And(qa.bitwiseAnd(1 << 5).eq(0)))  # snow
    sr = img.select(["SR_B2", "SR_B4", "SR_B5", "SR_B7"]).multiply(0.0000275).add(-0.2)
    ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
    nbr = sr.normalizedDifference(["SR_B5", "SR_B7"]).rename("NBR")
    evi = sr.expression("2.5*(N-R)/(N + 6*R - 7.5*B + 1)",
                        {"N": sr.select("SR_B5"), "R": sr.select("SR_B4"),
                         "B": sr.select("SR_B2")}).rename("EVI").clamp(-1, 1)
    return (ndvi.addBands([evi, nbr]).updateMask(clear)
            .copyProperties(img, ["system:time_start"]))
 
 
def _col(geom, year, start_doy, end_doy):
    year = ee.Number(year)
 
    def load(cid):
        return (ee.ImageCollection(cid).filterBounds(geom)
                .filter(ee.Filter.calendarRange(year, year, "year"))
                .filter(ee.Filter.calendarRange(start_doy, end_doy, "day_of_year"))
                .filter(ee.Filter.lt("CLOUD_COVER", MAX_CLOUD)))
 
    return load(L8).merge(load(L9)).map(_prep)
 
 
def season_composite(geom, year, start_doy=PHENO_START_DOY, end_doy=PHENO_END_DOY):
    """Cloud-masked median NDVI/EVI/NBR over a day-of-year window."""
    return _col(geom, year, start_doy, end_doy).select(list(INDICES)).median()
 
 
def season_nobs(geom, year, start_doy=PHENO_START_DOY, end_doy=PHENO_END_DOY):
    """Per-pixel count of clear observations in the window."""
    return _col(geom, year, start_doy, end_doy).select("NDVI").count()
 
 
def _recovery(vpre, vpost, vrec, tag):
    rri = vrec.subtract(vpost).divide(vpre.subtract(vpost)).rename("RRI_" + tag)
    r80 = vrec.divide(vpre.multiply(0.8)).rename("R80P_" + tag)
    rvi = vrec.divide(vpre).rename("RVI_" + tag)
    return ee.Image([rri, r80, rvi])
 
 
def fire_recovery_image(fire, start_doy=PHENO_START_DOY, end_doy=PHENO_END_DOY,
                        recovery_years=RECOVERY_YEARS):
    """Per-fire multiband recovery + severity image (needs fire_year, pre_year props)."""
    geom = fire.geometry()
    fy = ee.Number(fire.get("fire_year"))
    py = ee.Number(fire.get("pre_year"))
 
    # 2-year pre-fire baseline (pre_year and the year before): doubles the scene
    # pool for the thin 2015/2016 windows (L8-only years) so early-cohort fires
    # stop dropping out on empty composites. Ecologically equivalent to a 1-year
    # baseline for stable forest, and more robust.
    pre = (ee.ImageCollection([
        season_composite(geom, py, start_doy, end_doy),
        season_composite(geom, py.subtract(1), start_doy, end_doy)]).mean())
    post1 = season_composite(geom, fy.add(1), start_doy, end_doy)
    rec = (ee.ImageCollection(ee.List(list(recovery_years))
           .map(lambda k: season_composite(geom, fy.add(ee.Number(k)), start_doy, end_doy)))
           .mean())
 
    # clear-observation counts (QC)
    nobs_pre = (season_nobs(geom, py, start_doy, end_doy)
                .add(season_nobs(geom, py.subtract(1), start_doy, end_doy))
                .rename("nobs_pre"))
    nobs_post = season_nobs(geom, fy.add(1), start_doy, end_doy).rename("nobs_post")
    nobs_rec = (ee.ImageCollection(ee.List(list(recovery_years))
                .map(lambda k: season_nobs(geom, fy.add(ee.Number(k)), start_doy, end_doy)))
                .sum().rename("nobs_rec"))
 
    # severity from NBR (extended dNBR)
    nbr_pre, nbr_post = pre.select("NBR"), post1.select("NBR")
    dnbr = nbr_pre.subtract(nbr_post).multiply(1000).rename("dNBR")
    rdnbr = dnbr.divide(nbr_pre.abs().sqrt().max(ee.Image(0.001))).rename("RdNBR")
 
    raw, recs = [], []
    for idx in INDICES:
        vpre, vpost, vrec = pre.select(idx), post1.select(idx), rec.select(idx)
        raw += [vpre.rename(idx + "_pre"), vpost.rename(idx + "_post"),
                vrec.rename(idx + "_rec")]
        recs.append(_recovery(vpre, vpost, vrec, idx))
 
    bands = ee.Image(raw + [dnbr, rdnbr] + recs
                     + [nobs_pre, nobs_post, nobs_rec]).clip(geom)
    return bands.set("Cod_SGIF", fire.get("Cod_SGIF")).set("fire_year", fy)
 
 
def recovery_collection(fires_fc, **kw):
    """ee.ImageCollection: one recovery image per fire."""
    return ee.ImageCollection(fires_fc.map(lambda f: fire_recovery_image(f, **kw)))