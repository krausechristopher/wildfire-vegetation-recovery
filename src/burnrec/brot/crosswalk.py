"""
================================================================================
05_feature_extraction / brot_trait_crosswalk.py
Post-fire vegetation recovery -- Mediterranean forests
FUNCTIONAL TYPING: species -> post-fire regeneration traits (BROT 2.0)
================================================================================
Replaces the CORINE functional proxy with trait-based functional typing:

    species map --> BROT 2.0 traits --> functional predictors

BROT 2.0 = Tavsanoglu & Pausas (2018), Sci. Data 5:180135 (CC0).
Schema confirmed against the real files:
  Data : ID TaxonID Taxon Trait Data Units DataType Method SourceID Region
         Lat Long Alt Accuracy Comments   (long format; 44 trait codes)
  Taxa : ID Family Genus Species Authority1 Infraname Authority2
  Syn  : TaxonID SynName

Core outputs (per taxon):
  resprout_capacity (0..1, PRIMARY)  RespFire>RespDist>RespClip fallback
  resprouter        (0/1)
  postfire_seeder   (0/1)            from SeedlEmerg / germination cues / serotiny
  serotiny          (0..1)           SerotinyLevel% or CanopySeedBank presence
  syndrome          resprouter / seeder / facultative / passive
  + covariates: seed_mass_mg, height_m, growth_form, woody, evergreen, bud_source
================================================================================
"""
from pathlib import Path
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ CONFIG ----
BROT_DIR   = Path("data/raw/brot")          # matches your project layout
DATA_FILE  = BROT_DIR / "BROT2_dat.csv"
TAXA_FILE  = BROT_DIR / "BROT2_tax.csv"
SYN_FILE   = BROT_DIR / "BROT2_syn.csv"
OUT_LOOKUP = Path("data/interim/functional/species_trait_lookup.csv")

# Real BROT Data columns.
COL_ID, COL_TAXON, COL_TRAIT, COL_VALUE = "TaxonID", "Taxon", "Trait", "Data"
COL_TYPE, COL_ACC = "DataType", "Accuracy"

# Exact BROT trait codes -> our concept.
NUM_TRAITS = {"SerotinyLevel": "serotiny_level", "Height": "height"}
# SeedMass is dual (numeric mg OR category) -> aggregate as text, normalise later.
CAT_TRAITS = {"SeedMass": "seed_mass",
              "RespFire": "resp_fire", "RespDist": "resp_dist", "RespClip": "resp_clip",
              "SeedlEmerg": "seedl_emerg", "SeedlSurv": "seedl_surv",
              "CanopySeedBank": "canopy_sb", "SoilSeedBank": "soil_sb",
              "HeatStimGerm": "heat_germ", "ChemCues": "chem_germ",
              "BudSource": "bud_source", "GrowthForm": "growth_form",
              "LeafPhenology": "leaf_phenology"}

# BROT ordinal category -> 0..1 (for RespFire/Dist/Clip and SeedlEmerg/Surv).
ORD_MAP = {"no": 0.0, "low": 0.25, "yes": 0.75, "high": 1.0, "variable": np.nan}
SEEDMASS_CAT = {"very light": 1.5, "light": 10.0, "medium": 100.0, "heavy": 400.0}
WOODY = {"tree", "large shrub", "shrub", "subshrub", "liana"}


# --------------------------------------------------------------- READERS ------
def read_robust(path, **kw):
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin-1", errors="replace", **kw)


# --------------------------------------------------------- NAME RESOLUTION ----
def build_name_resolver(taxa, syn):
    """Map lower-cased plant names (accepted + synonyms) -> TaxonID."""
    def binom(r):
        n = f"{r['Genus']} {r['Species']}".strip()
        if pd.notna(r.get("Infraname")) and str(r["Infraname"]).strip():
            n += f" subsp. {str(r['Infraname']).strip()}"
        return n
    name2id, genus2ids = {}, {}
    for _, r in taxa.iterrows():
        name2id[binom(r).lower()] = r["ID"]
        name2id[f"{r['Genus']} {r['Species']}".strip().lower()] = r["ID"]  # w/o infra
        genus2ids.setdefault(str(r["Genus"]).lower(), []).append(r["ID"])
    if syn is not None:
        for _, r in syn.iterrows():
            name2id.setdefault(str(r["SynName"]).strip().lower(), r["TaxonID"])
    return name2id, genus2ids


# ------------------------------------------------------ TRAIT AGGREGATION -----
def _agg(dat, code, numeric):
    sub = dat[dat[COL_TRAIT] == code]
    if sub.empty:
        return pd.Series(dtype=float)
    if numeric:
        v = pd.to_numeric(sub[COL_VALUE], errors="coerce")
        return v.groupby(sub[COL_ID]).median()
    s = sub[COL_VALUE].astype(str).str.strip().str.lower()
    return s.groupby(sub[COL_ID]).agg(
        lambda x: x.mode().iloc[0] if len(x.mode()) else np.nan)


def _ord(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in ORD_MAP:
        return ORD_MAP[s]
    try:                       # numeric percentage 0..100
        return min(max(float(s) / 100.0, 0.0), 1.0)
    except ValueError:
        return np.nan


def _stim(v):
    """Germination-cue value -> 1 if fire-cue STIMULATES germination."""
    if pd.isna(v):
        return np.nan
    tok = str(v).split("|")[0].strip().lower()
    if tok in {"stimulation", "yes", "high", "moderate", "low"}:
        return 1.0
    if tok in {"unaffected", "inhibition"}:
        return 0.0
    return np.nan


def build_lookup(dat, taxa, syn):
    ids = pd.Index(sorted(dat[COL_ID].dropna().unique()), name=COL_ID)
    out = pd.DataFrame(index=ids)

    for code, name in {**NUM_TRAITS, **CAT_TRAITS}.items():
        out[name] = _agg(dat, code, numeric=code in NUM_TRAITS)

    # resprouting: fire > disturbance > clipping, coalesced
    cap = out["resp_fire"].map(_ord)
    src = pd.Series(np.where(cap.notna(), "RespFire", None), index=out.index)
    for col, tag in [("resp_dist", "RespDist"), ("resp_clip", "RespClip")]:
        fill = out[col].map(_ord)
        take = cap.isna() & fill.notna()
        cap = cap.where(~take, fill)
        src = src.where(~take, tag)
    out["resprout_capacity"] = cap
    out["resprout_source"] = src
    out["resprouter"] = (cap > 0).astype("float").where(cap.notna())

    # post-fire seeding signals -> P+  (DataFrame.max(axis=1) skips NaN)
    emerg = out["seedl_emerg"].map(_ord)
    serot_lvl = pd.to_numeric(out["serotiny_level"], errors="coerce") / 100.0
    canopy = out["canopy_sb"].map(
        lambda v: 0.0 if str(v).strip().lower() == "no"
        else (1.0 if pd.notna(v) else np.nan))
    serotiny = pd.concat([serot_lvl, canopy], axis=1).max(axis=1)
    serotiny[serot_lvl.isna() & canopy.isna()] = np.nan
    out["serotiny"] = serotiny

    heat, chem = out["heat_germ"].map(_stim), out["chem_germ"].map(_stim)
    germ = pd.concat([heat, chem], axis=1).max(axis=1)

    seeder = pd.concat([emerg, out["serotiny"], germ], axis=1).max(axis=1)
    known = emerg.notna() | out["serotiny"].notna() | heat.notna() | chem.notna()
    out["postfire_seeder"] = (seeder > 0).astype("float").where(known)

    # syndrome (R x P)
    def syn_fn(r):
        R, P = r["resprouter"], r["postfire_seeder"]
        if pd.isna(R) or pd.isna(P):
            return "unknown"
        if R and not P:  return "resprouter"
        if P and not R:  return "seeder"
        if R and P:      return "facultative"
        return "passive"
    out["syndrome"] = out.apply(syn_fn, axis=1)

    # covariates
    out["seed_mass_mg"] = out["seed_mass"].where(
        pd.to_numeric(out["seed_mass"], errors="coerce").notna(),
        out["seed_mass"].map(lambda v: SEEDMASS_CAT.get(str(v).strip().lower(), np.nan)))
    out["seed_mass_mg"] = pd.to_numeric(out["seed_mass_mg"], errors="coerce")
    out["height_m"] = pd.to_numeric(out["height"], errors="coerce")
    out["woody"] = out["growth_form"].map(
        lambda v: 1.0 if str(v).strip().lower() in WOODY else 0.0).where(
        out["growth_form"].notna())
    out["evergreen"] = out["leaf_phenology"].map(
        lambda v: 1.0 if "evergreen" in str(v).strip().lower() else 0.0).where(
        out["leaf_phenology"].notna())

    # attach names
    tax = taxa.set_index("ID")
    out = out.join(tax[["Family", "Genus", "Species"]])
    out["accepted_name"] = (out["Genus"].astype(str) + " "
                            + out["Species"].astype(str)).str.strip()

    keep = ["accepted_name", "Family", "Genus", "resprout_capacity", "resprouter",
            "resprout_source", "postfire_seeder", "serotiny", "syndrome",
            "seedl_emerg", "bud_source", "growth_form", "woody", "evergreen",
            "seed_mass_mg", "height_m"]
    return out[keep].reset_index()


if __name__ == "__main__":
    dat = read_robust(DATA_FILE)
    taxa = read_robust(TAXA_FILE)
    syn = read_robust(SYN_FILE) if SYN_FILE.exists() else None
    print(f"Data {len(dat)} records | Taxa {len(taxa)} | "
          f"Syn {0 if syn is None else len(syn)}")

    name2id, genus2ids = build_name_resolver(taxa, syn)
    lookup = build_lookup(dat, taxa, syn)
    OUT_LOOKUP.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_csv(OUT_LOOKUP, index=False)

    print(f"\nWrote {OUT_LOOKUP}  ({len(lookup)} taxa)")
    print("\n--- syndrome coverage (all taxa) ---")
    print(lookup["syndrome"].value_counts(dropna=False).to_string())
    woody = lookup[lookup["woody"] == 1]
    print(f"\n--- woody taxa only (n={len(woody)}) ---")
    print(woody["syndrome"].value_counts(dropna=False).to_string())
    print("\nresprout_capacity (woody):")
    print(woody["resprout_capacity"].describe()[["count", "mean", "min", "max"]].round(2).to_string())
