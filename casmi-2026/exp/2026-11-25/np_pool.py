#!/usr/bin/env python3
"""11-25 E-32+ (PLAN.md) step 1: how many natural-product structures with MS2 in the public libraries the chain already mounts (Kaggle
datasets: GNPS full, extlib, extlib2) are NOT in train.parquet and NOT in an existing CV set? By library and instrument.
Run on DL-BoxII: PYTHONPATH=~/casmi/pylib ~/ntl/.venv/bin/python exp/2026-11-25/np_pool.py"""

import os, sys
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/casmi/tools"))
import fpmodel as F

IN = "/var/tmp/casmi_base/in"
K = os.path.expanduser("~/kg/casmi")
train = set(
    pd.read_parquet(
        f"{IN}/comp_full/train.parquet", columns=["inchikey14"]
    ).inchikey14.astype(str)
)
cv = set()
for a in ("cv2a", "cv2b", "np2b", "np2b2"):
    p = f"{K}/work/chain/ans_{a}.parquet"
    if os.path.exists(p):
        cv |= set(pd.read_parquet(p).ik14c.astype(str))
npk = set(
    pd.read_parquet(
        f"{IN}/takumuhata__casmi26-extlib/coconut_index.parquet",
        columns=["inchikey14"],
    ).inchikey14.astype(str)
)
npk |= set(
    pd.read_parquet(
        f"{IN}/dmitriigluzdov__casmi26-natural-product-knowledge-table/natural_products.parquet",
        columns=["ik14"],
    ).ik14.astype(str)
)
print(
    "train structures",
    len(train),
    "| CV answers",
    len(cv),
    "| NP keys",
    len(npk),
)
for name, p in [
    (
        "gnps-full",
        f"{IN}/taeyangg4__casmi26-extlib-gnps-full/ext_meta.parquet",
    ),
    ("extlib", f"{IN}/takumuhata__casmi26-extlib/ext_meta.parquet"),
]:
    m = pd.read_parquet(p)
    m["k"] = m.inchikey14.astype(str).str[:14]
    m = m[m.adduct.isin(F.ADDUCT_LIST)]
    new = m[~m.k.isin(train) & ~m.k.isin(cv)]
    nn = new[new.k.isin(npk)]
    print(
        f"== {name}: {len(m)} spectra with a test adduct, {m.k.nunique()} structures; not in train/CV {new.k.nunique()}; of them NP {nn.k.nunique()} ({len(nn)} spectra)"
    )
    col = "source_library" if "source_library" in nn.columns else None
    if col:
        print(
            nn.groupby(col)
            .k.nunique()
            .sort_values(ascending=False)
            .head(15)
            .to_string()
        )
    it = "instrument_type" if "instrument_type" in nn.columns else None
    if it:
        print(
            nn.groupby(it)
            .k.nunique()
            .sort_values(ascending=False)
            .head(10)
            .to_string()
        )
