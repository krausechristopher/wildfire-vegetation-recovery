"""Species name -> BROT traits, with genus fallback.

Shared bridge used by ALL vegetation-map typers (COS, and any future map).
Depends only on a BROT lookup -- never on any country module.
"""
TRAITS = ("resprout_capacity", "postfire_seeder", "serotiny")


def make_trait_resolver(brot_lookup, name2id, genus2ids, traits=TRAITS):
    """Return fn(scientific_name) -> (Series of traits | None, level)."""
    lut = brot_lookup.set_index("TaxonID")
    gmean = brot_lookup.groupby("Genus")[list(traits)].mean()

    def resolve(name):
        if not name:
            return None, "no_name"
        key = str(name).strip().lower()
        tid = name2id.get(key)
        if tid is not None and tid in lut.index:
            return lut.loc[tid, list(traits)], "species"
        genus = str(name).split()[0].strip().lower() if str(name).strip() else ""
        if genus in gmean.index.str.lower().tolist():
            hit = gmean[gmean.index.str.lower() == genus]
            if len(hit):
                return hit.iloc[0], "genus"
        ids = genus2ids.get(genus, [])
        inter = lut.index.intersection(ids)
        if len(inter):
            g = lut.loc[inter, "Genus"].iloc[0]
            if g in gmean.index:
                return gmean.loc[g], "genus"
        return None, "unmatched"

    return resolve
