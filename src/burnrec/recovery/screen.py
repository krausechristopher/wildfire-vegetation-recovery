"""
src/burnrec/recovery/screen.py
Post-fire secondary-disturbance / management screen -- SUSTAINED-drop version.
 
A first version flagged any single-year NBR drop, which mislabelled open-canopy
montado (naturally noisy year-to-year NBR) as "managed" (64% flagged) while
dense stable pine flagged low (8%) -- backwards. Fix: require a SUSTAINED drop,
robust to one-year noise.
 
Logic: during natural recovery, growing-season NBR RISES. A real disturbance
(salvage-clear, replant-clear, re-burn) makes the trajectory REVERSE and STAY
down. We compare the early-window peak to the late-window level:
 
    peak_early = max(NBR at post-fire yrs 1,2,3)     # best regrowth reached
    level_late = mean(NBR at post-fire yrs 4,5)       # where it ended up
    sustained_drop = peak_early - level_late          # >0 => reversed & stayed down
    management_flagged = sustained_drop > threshold
 
Transient noise/drought (dips that recover) leave level_late high -> not flagged.
Same growing-season window each year (comparability). L8+L9 only (post-fire yrs
are all >=2017) -> known-good bands, no multi-sensor issue.
 
LIMITS (state in Methods): catches disturbances with a physical, SUSTAINED
signature; misses very-early salvage of dead wood (weak NBR signal) and
replant-without-clearing -> pair with stand_origin. Verify flags don't cluster
in drought years.
 
Requires: earthengine-api (ee).
"""
import ee
 
PHENO_START_DOY = 90
PHENO_END_DOY = 180
DROP_THRESHOLD = 0.15         # sustained NBR loss (peak_early - level_late) to flag
EARLY_YEARS = (1, 2, 3)       # post-fire years for the regrowth peak
LATE_YEARS = (4, 5)           # post-fire years for the sustained level
 
L8 = "LANDSAT/LC08/C02/T1_L2"
L9 = "LANDSAT/LC09/C02/T1_L2"
 
 
def annual_nbr(geom, year, start_doy=PHENO_START_DOY, end_doy=PHENO_END_DOY):
    """Growing-season median NBR for one year (L8+L9, cloud-masked)."""
    y = ee.Number(year)
 
    def load(cid):
        return (ee.ImageCollection(cid).filterBounds(geom)
                .filter(ee.Filter.calendarRange(y, y, "year"))
                .filter(ee.Filter.calendarRange(start_doy, end_doy, "day_of_year"))
                .filter(ee.Filter.lt("CLOUD_COVER", 80)))
 
    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = (qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0))
                 .And(qa.bitwiseAnd(1 << 4).eq(0)).And(qa.bitwiseAnd(1 << 5).eq(0)))
        sr = img.select(["SR_B5", "SR_B7"]).multiply(0.0000275).add(-0.2)
        return sr.normalizedDifference(["SR_B5", "SR_B7"]).rename("NBR").updateMask(clear)
 
    return load(L8).merge(load(L9)).map(prep).select("NBR").median()
 
 
def management_image(fire, threshold=DROP_THRESHOLD, early_years=EARLY_YEARS,
                     late_years=LATE_YEARS, start_doy=PHENO_START_DOY,
                     end_doy=PHENO_END_DOY):
    """Per-fire image: management_flagged + post_drop_mag (sustained-drop test)."""
    geom = fire.geometry()
    fy = ee.Number(fire.get("fire_year"))
 
    early = [annual_nbr(geom, fy.add(k), start_doy, end_doy) for k in early_years]
    late = [annual_nbr(geom, fy.add(k), start_doy, end_doy) for k in late_years]
 
    peak_early = ee.ImageCollection(early).max()
    level_late = ee.ImageCollection(late).mean()
    sustained_drop = peak_early.subtract(level_late).rename("post_drop_mag")
    flagged = sustained_drop.gt(threshold).rename("management_flagged")
 
    return (ee.Image([flagged.unmask(0), sustained_drop.unmask(0)]).clip(geom)
            .set("Cod_SGIF", fire.get("Cod_SGIF")))
 
 
def sample_flags_at_points(points_fc, fires_fc, scale=30, tile_scale=4,
                           fire_id="Cod_SGIF", threshold=DROP_THRESHOLD):
    """Sample management flags at each fire's points -> flat FeatureCollection."""
    def per_fire(fire):
        fire = ee.Feature(fire)
        img = management_image(fire, threshold=threshold)
        pts = points_fc.filter(ee.Filter.eq(fire_id, fire.get(fire_id)))
        return img.sampleRegions(collection=pts, scale=scale,
                                 tileScale=tile_scale, geometries=False)
    return ee.FeatureCollection(fires_fc.map(per_fire)).flatten()