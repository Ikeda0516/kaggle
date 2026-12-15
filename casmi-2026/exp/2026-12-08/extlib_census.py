"""12-08 H-EXTLIB (PLAN.md): what the declared extra spectral libraries add beyond what the chains already search.

usage (DL-BoxII): python -I exp/2026-12-08/extlib_census.py OUT.json
Already searched: train.parquet (11 libraries), MassBank harmonized (samartalwar) and GNPS-full (taeyangg4), the chains' external
libraries. For every declared library: its structures (InChIKey14), those in none of the searched ones ("new"), the new ones that are
natural products (the LOTUS / NPAtlas table of dmitriigluzdov, the chains' own NP table) or in PubChem (the popularity prior's keys),
with how many spectra, positive-mode share and timsTOF share where the library says. Read as: a hidden-test class-1 molecule can only
gain from a library that holds its structure while the searched ones do not.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

IN = Path("/var/tmp/casmi_base/in")
TRAIN = IN / "comp_full/train.parquet"
MB = IN / "samartalwar__casmi-2026-spectral-library-massbankharmonized/spectra.parquet"
GN = IN / "taeyangg4__casmi26-extlib-gnps-full/ext_meta.parquet"
NPT = IN / "dmitriigluzdov__casmi26-natural-product-knowledge-table/natural_products.parquet"
PC = IN / "dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy"
LIBS = {
    "fraghub_novel": (IN / "arsen123__casmi26-fraghub-novel-refs/meta.parquet", "inchikey14", "ionmode", None),
    "zenodo_top128": (IN / "yehudaitkin__casmi-zenodo-top128-novel-spectra/novel.parquet", "inchikey14", "adduct", None),
    "open_msms": (IN / "sergiomalv__casmi-open-msms-spectra/public_spectra.parquet", "inchikey14", "ionization_mode", "instrument_type"),
    "gnps_cc0": (IN / "aryanawasthiteykik__casmi26-gnps-community-cc0/gnps_cc0_trainschema.parquet", "inchikey14", "ionization_mode",
                 "instrument_type"),
    "e180_not_in_train": (IN / "aryanawasthiteykik__casmi26-e180-not-in-train/e180_not_in_train.parquet", "ik14", "mode", None),
}


def keys_of(path, col):
    """Return the set of non-empty keys of a parquet column."""
    return {k for k in pq.read_table(path, columns=[col]).column(0).to_pylist() if k}


def positive(v):
    """Return True when an ion-mode or adduct string says positive."""
    s = str(v or "").lower()
    return s.startswith("pos") or s.endswith("]+") or s == "+" or s.endswith("+")


def census(path, kcol, mcol, icol, searched, nps, pubchem):
    """Return the counts of one library."""
    cols = [c for c in (kcol, mcol, icol) if c]
    t = pq.read_table(path, columns=cols).to_pandas()
    t = t[t[kcol].notna() & (t[kcol] != "")]
    new = ~t[kcol].isin(searched)
    out = dict(spectra=int(len(t)), structures=int(t[kcol].nunique()), new_structures=int(t.loc[new, kcol].nunique()),
               new_spectra=int(new.sum()))
    nk = set(t.loc[new, kcol])
    out["new_np"] = len(nk & nps)
    out["new_pubchem"] = len(nk & pubchem)
    out["new_np_or_pubchem"] = len(nk & (nps | pubchem))
    sub = t[new]
    out["new_positive_share"] = round(float(sub[mcol].map(positive).mean()), 3) if len(sub) else None
    if icol:
        out["new_instruments"] = {str(k): int(v) for k, v in sub[icol].astype(str).str.lower().value_counts().head(6).items()}
    npk = nk & nps
    out["new_np_spectra"] = int(sub[kcol].isin(npk).sum())
    return out, nk


def main():
    """Write the numbers."""
    out_path = Path(sys.argv[1])
    searched = keys_of(TRAIN, "inchikey14") | {k[:14] for k in keys_of(MB, "inchikey")}  # MassBank: the full InChIKey
    gcols = pq.read_schema(GN).names
    gk = "inchikey14" if "inchikey14" in gcols else next(c for c in gcols if "ik14" in c or "inchikey" in c)
    searched |= keys_of(GN, gk)
    npcols = pq.read_schema(NPT).names
    nk = "inchikey14" if "inchikey14" in npcols else next(c for c in npcols if "ik14" in c or "inchikey" in c)
    nps = {k[:14] for k in keys_of(NPT, nk)}
    pubchem = {x.decode() if isinstance(x, bytes) else str(x)[:14] for x in np.load(PC, allow_pickle=False)}  # |S14 bytes
    res = dict(searched_structures=len(searched), np_table=len(nps), pubchem_keys=len(pubchem), libraries={})
    union = set()
    for name, (path, kcol, mcol, icol) in LIBS.items():
        c, nk_ = census(path, kcol, mcol, icol, searched, nps, pubchem)
        union |= nk_
        res["libraries"][name] = c
        print(name, json.dumps(c), flush=True)
    res["union_new_structures"] = len(union)
    res["union_new_np"] = len(union & nps)
    out_path.write_text(json.dumps(res, indent=1))
    print("union new", len(union), "of which NP", len(union & nps), flush=True)


if __name__ == "__main__":
    main()
