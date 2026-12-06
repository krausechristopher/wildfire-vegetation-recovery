"""
src/burnrec/climate/terraclimate.py
Fire-level climate covariates from TerraClimate (GEE) -> join by Cod_SGIF.

Climate is coarse (~4 km) and varies BETWEEN fires, not within -> compute one
value per fire and join, rather than sampling 12k points.

Covariates:
  drought_recovery  : mean PDSI over the recovery window (post-fire yrs 3-5,
                      growing season) -- the drought DURING recovery measurement.
                      This is what lets you separate a dry-year depression (e.g.
                      2022) from genuine slow recovery -- as a covariate, not an
                      artifact.
  drought_establish : mean PDSI over establishment (post-fire yrs 1-2) -- drought
                      during the critical regeneration window.
  map_mm            : baseline mean annual precipitation (1991-2020) -- where it
                      is wet/dry on AVERAGE (vs the drought anomalies above).
  aridity_idx       : baseline MAP / mean-annual-PET -- lower = more arid.

PDSI (drought anomaly) is TerraClimate's drought index; SPEI is an alternative
if you later want the standardized-water-balance form. Scale factors applied:
pdsi x0.01, pet x0.1, pr = mm.

CAVEAT: TerraClimate lags real time; for the most recent fires' recovery years
(e.g. a 2020 fire needing 2023-2025) only available years are averaged.

Requires: earthengine-api (ee), pandas.
"""
import ee
import pandas as pd

TC = "IDAHO_EPSCOR/TERRACLIMATE"
GROW_START_MONTH = 4      # Apr-Sep growing season for the drought means
GROW_END_MONTH = 9


def fire_climate(fire):
    """ee.Feature (null geom) with per-fire climate covariates + Cod_SGIF."""
    geom = fire.geometry()
    fy = ee.Number(fire.get("fire_year"))
    tc = ee.ImageCollection(TC)

    def grow_mean(col, y0, y1):
        return (col.filter(ee.Filter.calendarRange(y0, y1, "year"))
                .filter(ee.Filter.calendarRange(GROW_START_MONTH, GROW_END_MONTH, "month"))
                .mean())

    drought_rec = grow_mean(tc.select("pdsi"), fy.add(3), fy.add(5)).multiply(0.01)
    drought_est = grow_mean(tc.select("pdsi"), fy.add(1), fy.add(2)).multiply(0.01)

    base = tc.filter(ee.Filter.calendarRange(1991, 2020, "year"))
    map_mm = base.select("pr").mean().multiply(12)                 # mm/yr
    mpet = base.select("pet").mean().multiply(0.1).multiply(12)    # mm/yr
    aridity = map_mm.divide(mpet)

    img = (drought_rec.rename("drought_recovery")
           .addBands(drought_est.rename("drought_establish"))
           .addBands(map_mm.rename("map_mm"))
           .addBands(aridity.rename("aridity_idx")))

    stats = img.reduceRegion(ee.Reducer.mean(), geom, scale=4000,
                             maxPixels=1e9, bestEffort=True)
    return ee.Feature(None, stats).set("Cod_SGIF", fire.get("Cod_SGIF"))


def climate_table(fires_fc):
    """DataFrame of per-fire climate covariates (one getInfo, small payload)."""
    fc = ee.FeatureCollection(fires_fc.map(fire_climate))
    data = fc.getInfo()
    rows = [f["properties"] for f in data["features"]]
    return pd.DataFrame(rows)
