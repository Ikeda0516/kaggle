#!/usr/bin/env python3
"""11-25 H-POPX (PLAN.md), run on the lab server: PubChem Extras -> one row per InChIKey-14 (first block of the standard InChIKey):
n_pmid / n_patent / n_syn (summed over the CIDs that share it), min_cid (the lowest CID = the oldest record), n_cid.
usage: python pubchem_pop.py DATA_DIR OUT.parquet   (streams the .gz files in chunks; ~10 GB RAM)"""

import sys, time
import numpy as np, pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
NMAX = 400_000_000
t0 = time.time()


def count(fname):
    c = np.zeros(NMAX, np.uint32)
    for ch in pd.read_csv(
        f"{D}/{fname}",
        sep="\t",
        header=None,
        usecols=[0],
        dtype=np.int64,
        chunksize=20_000_000,
        on_bad_lines="skip",
        quoting=3,
    ):
        v = ch[0].to_numpy()
        v = v[(v > 0) & (v < NMAX)]
        c += np.bincount(v, minlength=NMAX).astype(np.uint32)
    print(fname, int(c.sum()), f"{time.time() - t0:.0f}s", flush=True)
    return c


pm = count("CID-PMID.gz")
syn = count("CID-Synonym-filtered.gz")
pat = count("CID-Patent.gz")
parts = []
for ch in pd.read_csv(
    f"{D}/CID-InChI-Key.gz",
    sep="\t",
    header=None,
    usecols=[0, 2],
    names=["cid", "inchi", "ik"],
    dtype={0: np.int64, 2: str},
    chunksize=10_000_000,
    quoting=3,
):
    cid = ch["cid"].to_numpy()
    ok = (cid > 0) & (cid < NMAX)
    cid = cid[ok]
    d = pd.DataFrame(
        dict(
            ik14=ch["ik"].to_numpy()[ok].astype(str),
            cid=cid,
            n_pmid=pm[cid],
            n_patent=pat[cid],
            n_syn=syn[cid],
        )
    )
    d["ik14"] = d.ik14.str[:14]
    parts.append(
        d.groupby("ik14").agg(
            n_pmid=("n_pmid", "sum"),
            n_patent=("n_patent", "sum"),
            n_syn=("n_syn", "sum"),
            min_cid=("cid", "min"),
            n_cid=("cid", "size"),
        )
    )
    print("inchikey chunk", len(parts), f"{time.time() - t0:.0f}s", flush=True)
t = (
    pd.concat(parts)
    .groupby(level=0)
    .agg(
        n_pmid=("n_pmid", "sum"),
        n_patent=("n_patent", "sum"),
        n_syn=("n_syn", "sum"),
        min_cid=("min_cid", "min"),
        n_cid=("n_cid", "sum"),
    )
)
t.reset_index().to_parquet(OUT, index=False)
print("rows", len(t), f"{time.time() - t0:.0f}s", flush=True)
