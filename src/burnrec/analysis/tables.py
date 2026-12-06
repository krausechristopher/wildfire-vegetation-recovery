"""
src/burnrec/analysis/tables.py
Paper tables -> LaTeX (booktabs) + CSV, ready for \\input{} in Overleaf.
  data_summary       : n fires/points, balance, response/severity medians.
  predictor_table    : each predictor -> block, source, resolution, units.
  model_results      : nested delta-R2 + permutation importance + LOFO/LOYO R2.
  robustness_table   : R2 across responses/indices, weighting, hyperparameters.

Escaping: _escape() runs on every DATA cell (via applymap) so raw text is safe
(underscores, %, &, x, approx). Column HEADERS are NOT escaped, so intentional
LaTeX math in headers ($\\Delta R^2$, $R^2$) is preserved. Do not pre-escape
data cells by hand -- write plain text and let _escape do it once.
"""
import pandas as pd


def _escape(s):
    """Make a data-cell string safe for LaTeX (single escaping path)."""
    if not isinstance(s, str):
        return s
    return (s.replace("\\", r"\textbackslash{}")
             .replace("_", r"\_")
             .replace("%", r"\%")
             .replace("&", r"\&")
             .replace("~", r"\textasciitilde{}")
             .replace("#", r"\#"))


def _booktabs(df, path, colfmt=None, escape=True):
    df_tex = df.map(_escape) if escape else df         # skip escaping for LaTeX-math cells
    try:
        tex = df_tex.style.hide(axis="index").to_latex(
            hrules=True, column_format=colfmt or "l" + "r" * (df.shape[1] - 1))
    except Exception:
        tex = df_tex.to_latex(index=False)
    with open(path + ".tex", "w") as f:
        f.write(tex)
    df.to_csv(path + ".csv", index=False)
    return tex


def data_summary(d, out):
    g = d.groupby("fire_id").size()
    rows = [("Fires (usable)", f"{d.fire_id.nunique()}"),
            ("Sample points (QC-passed)", f"{len(d):,}"),
            ("Fire years", "2016-2020"),
            ("Points per fire (median)", f"{int(g.median())}"),
            ("Seeder points (pine)", f"{int((d.regen_strategy=='seeder').sum()):,}"),
            ("Resprouter points (oak)", f"{int((d.regen_strategy=='resprouter').sum()):,}"),
            ("R80P (NDVI), median", f"{d.R80P_NDVI.median():.2f}"),
            ("dNBR, median", f"{d.dNBR.median():.0f}")]
    return _booktabs(pd.DataFrame(rows, columns=["Characteristic", "Value"]), out)


def predictor_table(out):
    rows = [
        ("Burn severity (dNBR)", "Severity", "Landsat C2 (L8/L9)", "30 m", "index x1000"),
        ("Pre-fire NDVI", "Ecosystem state", "Landsat C2 (L8/L9)", "30 m", "unitless"),
        ("PDSI recovery", "Climate", "TerraClimate", "approx. 4 km", "index"),
        ("PDSI establishment", "Climate", "TerraClimate", "approx. 4 km", "index"),
        ("Aridity (P/PET)", "Climate", "TerraClimate", "approx. 4 km", "ratio"),
        ("Elevation", "Topography", "Copernicus GLO-30 DEM", "30 m", "m"),
        ("Slope", "Topography", "Copernicus GLO-30 DEM", "30 m", "degrees"),
        ("Northness / Eastness", "Topography", "Copernicus GLO-30 DEM", "30 m", "cos/sin aspect"),
        ("Distance to fire edge", "Landscape", "ICNF perimeters", "vector", "m"),
        ("Fire size (log)", "Landscape", "ICNF perimeters", "vector", "log ha"),
        ("Regeneration strategy", "Functional", "COS2015 + BROT 2.0", "polygon", "seeder/resprouter"),
        ("Stand origin", "Functional", "COS2015", "polygon", "categorical"),
    ]
    df = pd.DataFrame(rows, columns=["Predictor", "Block", "Source", "Resolution", "Units"])
    return _booktabs(df, out, colfmt="lllll")


def model_results(nested_df, perm_imp, lofo_r2, loyo_overall, out):
    """nested_df: from model.nested_deltaR2; perm_imp: dict block->importance.
    Header math ($\\Delta R^2$, $R^2$) is set AFTER escaping, so it stays intact."""
    df = nested_df.rename(columns={"+block": "Block added", "n_pred": "n pred."}).copy()
    for c in ["LOFO_R2", "dR2"]:                       # format to 3 decimals (display)
        df[c] = df[c].map(lambda v: f"{v:.3f}")
    df["Permutation imp."] = df["Block added"].map(
        lambda b: f"{perm_imp.get(b, float('nan')):.3f}" if b in perm_imp else "--")
    # rename to math headers LAST (these are not passed through _escape)
    df = df.rename(columns={"LOFO_R2": r"Cumulative $R^2$", "dR2": r"$\Delta R^2$"})
    tex = _booktabs(df, out, colfmt="lrrrr")
    with open(out + "_footnote.txt", "w") as f:
        f.write(f"Full-model LOFO R2 = {lofo_r2:.3f}; LOYO R2 = {loyo_overall:.3f}.\n")
    return tex


def robustness_table(response_r2, fire_weighted_r2, hp_range, out):
    """response_r2: dict name->R2; hp_range: float."""
    pretty = {"R80P_NDVI": "R80P (NDVI)", "RRI_NDVI": "RRI (NDVI)",
              "RVI_NDVI": "RVI (NDVI)", "R80P_EVI": "R80P (EVI)",
              "R80P_NBR": "R80P (NBR)"}
    rows = [(pretty.get(k, k), f"{v:.3f}") for k, v in response_r2.items()]
    rows += [("Fire-weighted (vs point-weighted)", f"{fire_weighted_r2:.3f}"),
             ("Hyperparameter range", f"{hp_range:.3f}")]
    df = pd.DataFrame(rows, columns=["Robustness check", r"LOFO $R^2$"])
    return _booktabs(df, out, colfmt="lr")


def abbreviations_table(out):
    """Nomenclature / abbreviations table. Static lookup -> LaTeX + CSV."""
    rows = [
        ("dNBR", "differenced Normalized Burn Ratio (burn severity)"),
        ("NBR", "Normalized Burn Ratio"),
        ("NDVI", "Normalized Difference Vegetation Index"),
        ("EVI", "Enhanced Vegetation Index"),
        ("RVI", "Ratio of Vegetation Index (Vrec / Vpre)"),
        ("R80P", "Ratio to 80% of pre-fire (Vrec / 0.8 Vpre)"),
        ("RRI", "Relative Recovery Index"),
        ("Vpre", "Pre-fire NDVI (2-year composite)"),
        ("Vpost", "Post-fire NDVI (first post-fire growing season)"),
        ("Vrec", "Recovery NDVI (mean of post-fire years 3-5)"),
        ("PDSI", "Palmer Drought Severity Index"),
        ("P/PET", "Precipitation / potential evapotranspiration (aridity)"),
        ("DEM", "Digital Elevation Model"),
        ("RF", "Random Forest"),
        ("SHAP", "SHapley Additive exPlanations"),
        ("PDP", "Partial Dependence Plot"),
        ("LOFO", "Leave-One-Fire-Out cross-validation"),
        ("LOYO", "Leave-One-Year-Out cross-validation"),
        ("IQR", "Interquartile range"),
        ("COS", "Carta de Uso e Ocupacao do Solo (Portuguese land-cover map)"),
        ("BROT", "Plant trait database for Mediterranean Basin flora"),
        ("ICNF", "Instituto da Conservacao da Natureza e das Florestas"),
        ("GEE", "Google Earth Engine"),
        ("ETRS89-LAEA", "European equal-area CRS (EPSG:3035)"),
    ]
    df = pd.DataFrame(rows, columns=["Abbreviation", "Definition"])
    return _booktabs(df, out, colfmt="ll")


def indices_table(out):
    """Spectral index definitions -> LaTeX + CSV. Cells contain LaTeX math,
    so escaping is disabled."""
    rows = [
        ("NDVI", r"$(\rho_{NIR}-\rho_{Red})/(\rho_{NIR}+\rho_{Red})$", "greenness"),
        ("NBR",  r"$(\rho_{NIR}-\rho_{SWIR2})/(\rho_{NIR}+\rho_{SWIR2})$", "burn / structure"),
        ("EVI",  r"$2.5\,(\rho_{NIR}-\rho_{Red})/(\rho_{NIR}+6\rho_{Red}-7.5\rho_{Blue}+1)$", "greenness (atmos.)"),
        ("dNBR", r"$NBR_{pre}-NBR_{post}$", "burn severity"),
    ]
    df = pd.DataFrame(rows, columns=["Index", "Formula", "Captures"])
    return _booktabs(df, out, colfmt="lll", escape=False)   # <-- escape=False