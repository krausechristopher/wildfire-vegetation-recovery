"""
src/burnrec/analysis/prep.py
Turn the raw modelling table into an analysis-ready one: rename, encode
regeneration strategy, QC-filter, cap RRI tails, clean terrain sentinels.
Single source of truth for column names, the predictor list, and pretty labels.
"""
import numpy as np
import pandas as pd

RENAME = {
    "Ano": "fire_year", "Cod_SGIF": "fire_id",
    "map_mm": "precip_annual_mm", "aridity_idx": "aridity_p_pet",
    "drought_recovery": "pdsi_recovery", "drought_establish": "pdsi_establish",
}

# analysis-ready roles
RESPONSES = ["RRI_NDVI", "R80P_NDVI", "RVI_NDVI",
             "RRI_EVI", "R80P_EVI", "RVI_EVI",
             "RRI_NBR", "R80P_NBR", "RVI_NBR"]
PREDICTORS_NUM = ["dNBR", "NDVI_pre", "elevation", "slope", "northness", "eastness",
                  "pdsi_recovery", "pdsi_establish", "aridity_p_pet", "fire_year", "dist_edge_m", "log_fire_ha"]
PREDICTORS_CAT = ["regen_strategy", "stand_origin"]
GROUP = "fire_id"

# publication labels (units), for axes -- no titles (captions carry those)
LABELS = {
    "RRI_NDVI": "RRI (NDVI)", "R80P_NDVI": "R80P (NDVI)", "RVI_NDVI": "RVI (NDVI)",
    "dNBR": "dNBR (severity)", "NDVI_pre": "Pre-fire NDVI",
    "elevation": "Elevation (m)", "slope": "Slope (\u00b0)",
    "northness": "Northness", "eastness": "Eastness",
    "pdsi_recovery": "PDSI (recovery, yr 3\u20135)",
    "pdsi_establish": "PDSI (establishment, yr 1\u20132)",
    "precip_annual_mm": "Mean annual precip. (mm)",
    "aridity_p_pet": "Aridity (P/PET)", "fire_year": "Fire year",
    "regen_strategy": "Regeneration strategy", "stand_origin": "Stand origin",
}


def load_and_clean(path, dnbr_min=100, nobs_pre_min=4, nobs_rec_min=6,
                   rri_clip=(-1, 2), drop_precip=True):
    """Load raw modelling table -> analysis-ready DataFrame (documented steps)."""
    d = pd.read_csv(path).rename(columns=RENAME)

    # single clean functional predictor (traits are species-level constants,
    # ~perfectly collinear, with -1 = 'not applicable' -> collapse to strategy)
    d["regen_strategy"] = np.where(d["resprout_capacity"] >= 0.5, "resprouter", "seeder")

    # terrain sentinels (-9999) -> NaN (should be ~none after the extract.py fix)
    for c in ["elevation", "slope", "northness", "eastness"]:
        d.loc[d[c] < -1000, c] = np.nan

    # QC: real burn + enough clear observations
    d = d[(d["dNBR"] >= dnbr_min) & (d["nobs_pre"] >= nobs_pre_min)
          & (d["nobs_rec"] >= nobs_rec_min)].copy()
    d = d.dropna(subset=["elevation", "slope", "northness", "eastness"])

    # cap exploding-denominator RRI tails
    for m in ["RRI_NDVI", "RRI_EVI", "RRI_NBR"]:
        d[m] = d[m].clip(*rri_clip)

    # drop precip (collinear r=0.97 with aridity); keep aridity
    if drop_precip and "precip_annual_mm" in d.columns:
        d = d.drop(columns=["precip_annual_mm"])

    d["severity_class"] = pd.cut(d["dNBR"], [100, 270, 440, 660, 3000],
                                 labels=["low", "mod-low", "mod-high", "high"])
    return d.reset_index(drop=True)
