"""
================================================================================
05_feature_extraction / cos_functional_typing.py
Post-fire vegetation recovery -- Portugal
COS2015/2018 land-cover class  ->  species  ->  BROT traits
================================================================================

COS (Carta de Uso e Ocupacao do Solo, DGT Portugal) gives ONE dominant land-
cover class per polygon, photo-interpreted from 50 cm 4-band orthophotos
(UMC 1 ha). Unlike MFE it has no species mixture / occupation percentages --
so typing is: level-4 class label -> dominant species -> BROT traits. No CWM.

WHY THIS IS SAFE FOR PORTUGAL
  COS names the pines SEPARATELY (pinheiro bravo = Pinus pinaster,
  pinheiro manso = Pinus pinea), so the one genus where regeneration strategy
  is NOT conserved is resolved at species level. Genus-averaging is never
  applied to pines. Catch-all classes ('outras resinosas'/'outras folhosas')
  are flagged low-confidence and given NO traits rather than a wrong genus mean.

TRANSLATION NOTES (exact COS level-4 Portuguese labels -> species):
  sobreiro          = cork oak        Quercus suber          (resprouter)
  azinheira         = holm oak        Quercus rotundifolia   (resprouter)
  outros carvalhos  = other oaks      Quercus (deciduous)    (resprouter; genus proxy)
  castanheiro       = sweet chestnut  Castanea sativa        (resprouter)
  eucalipto         = eucalyptus      Eucalyptus globulus    (resprouter; PLANTATION)
  pinheiro bravo    = maritime pine   Pinus pinaster         (seeder)
  pinheiro manso    = stone pine      Pinus pinea            (fire-sensitive)
  especies invasoras= invasive        Acacia (mainly)        (resprouter+seeder; INVASIVE)
  outras folhosas   = other broadleaf  --                    (generic; no traits)
  outras resinosas  = other conifer    --                    (generic; no traits)
  matos             = shrubland        --                    (coarse; no species)
  SAF ...           = agroforestry (montado); dominant oak, flagged agroforestry

`stand_origin` feeds the Option-A plantation-vs-native sensitivity covariate.
================================================================================
"""
import unicodedata
import numpy as np
import pandas as pd

TRAITS = ("resprout_capacity", "postfire_seeder", "serotiny")


def _norm(s):
    """Accent-fold + lowercase + collapse spaces -> robust to COS encoding quirks."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())


# key = normalised COS level-4 label ; value = (species|None, veg_class,
#                                                stand_origin, typing_level)
COS_MAP = {
    # --- native forests ---
    "florestas de sobreiro":            ("Quercus suber",        "forest", "native",   "species"),
    "florestas de azinheira":           ("Quercus rotundifolia", "forest", "native",   "species"),
    "florestas de outros carvalhos":    ("Quercus pyrenaica",    "forest", "native",   "genus_proxy"),
    "florestas de castanheiro":         ("Castanea sativa",      "forest", "native",   "species"),
    "florestas de outras folhosas":     (None,                   "forest", "native",   "generic"),
    # --- pines / conifers (species-level kept separate on purpose) ---
    "florestas de pinheiro bravo":      ("Pinus pinaster",       "forest", "planted_seminatural", "species"),
    "florestas de pinheiro manso":      ("Pinus pinea",          "forest", "planted_seminatural", "species"),
    "florestas de outras resinosas":    (None,                   "forest", "unknown", "generic"),
    # --- plantation / invasive ---
    "florestas de eucalipto":           ("Eucalyptus globulus",  "forest", "plantation", "species"),
    "florestas de especies invasoras":  ("Acacia dealbata",      "forest", "invasive",   "genus_proxy"),
    # --- agroforestry / montado ---
    "saf de sobreiro":                  ("Quercus suber",        "agroforestry", "agroforestry", "species"),
    "saf de azinheira":                 ("Quercus rotundifolia", "agroforestry", "agroforestry", "species"),
    "saf de sobreiro com azinheira":    ("Quercus suber",        "agroforestry", "agroforestry", "species"),
    "saf de outros carvalhos":          ("Quercus pyrenaica",    "agroforestry", "agroforestry", "genus_proxy"),
    "saf de pinheiro manso":            ("Pinus pinea",          "agroforestry", "agroforestry", "species"),
    "saf de outras especies":           (None,                   "agroforestry", "agroforestry", "generic"),
    "saf de outras misturas":           (None,                   "agroforestry", "agroforestry", "generic"),
    # --- shrubland ---
    "matos":                            (None,                   "shrubland", "native", "generic"),
}


def _build_label_table(resolve_traits, traits=TRAITS):
    """Resolve traits ONCE per COS class (not per polygon).

    COS gives one dominant class per polygon, so every polygon sharing a label
    gets identical traits. We resolve the ~10 unique species a single time and
    return a per-label table to broadcast. Same result as row-by-row, ~1000x
    faster, and identical semantics (Option A's stand_origin flags preserved).
    """
    rows = []
    for key, (sci, veg_class, origin, tlevel) in COS_MAP.items():
        rec = {"_key": key, "veg_class": veg_class, "stand_origin": origin,
               "typing_level": tlevel, "sp_name": sci or "", "match_level": "none"}
        for t in traits:
            rec[t] = np.nan
        if sci is not None:
            tvals, mlevel = resolve_traits(sci)   # <-- the only resolver calls
            rec["match_level"] = mlevel
            if tvals is not None:
                for t in traits:
                    rec[t] = float(tvals[t]) if pd.notna(tvals[t]) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).set_index("_key")


def type_cos_polygons(cos_gdf, resolve_traits, label_col="COS15n4_L",
                      drop_nonforest=True, traits=TRAITS, verbose=True):
    """Attach functional traits + class flags to each COS polygon (vectorised).

    resolve_traits : fn(scientific_name) -> (Series[traits], level), with genus
                     fallback (burnrec.brot.resolver.make_trait_resolver).
    Adds: veg_class, stand_origin, typing_level, sp_name, match_level, <traits>.
    """
    out = cos_gdf.copy()
    label_table = _build_label_table(resolve_traits, traits)

    key = out[label_col].map(_norm)              # normalise once, vectorised
    n_forest = int(key.isin(label_table.index).sum())
    if verbose:
        print(f"typing {n_forest:,} forest/shrub polygons "
              f"(non-forest skipped: {len(out) - n_forest:,} of {len(out):,})")

    defaults = {"veg_class": "non_forest", "stand_origin": "n/a",
                "typing_level": "none", "sp_name": "", "match_level": "none"}
    for col in ["veg_class", "stand_origin", "typing_level", "sp_name",
                "match_level", *traits]:
        mapped = key.map(label_table[col])       # broadcast label -> value
        if col in defaults:
            mapped = mapped.fillna(defaults[col])
        out[col] = mapped                        # traits stay NaN where unmatched

    if drop_nonforest:
        out = out[out["veg_class"] != "non_forest"].copy()
    return out


def typing_report(typed):
    print("=== COS functional typing report ===")
    print(f"polygons kept: {len(typed)}")
    print("\nveg_class:");    print(typed["veg_class"].value_counts().to_string())
    print("\nstand_origin (Option-A covariate):")
    print(typed["stand_origin"].value_counts().to_string())
    print("\ntyping_level:"); print(typed["typing_level"].value_counts().to_string())
    forest = typed[typed.veg_class.isin(["forest", "agroforestry"])]
    got = forest["resprout_capacity"].notna().sum()
    print(f"\nforest/agroforestry polygons with traits: {got} / {len(forest)}")
    print("\nby dominant species:")
    print(forest[forest.sp_name != ""]["sp_name"].value_counts().to_string())