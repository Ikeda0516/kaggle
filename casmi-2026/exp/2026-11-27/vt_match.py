#!/usr/bin/env python3
"""11-27 H-VT400 (PLAN.md): label the visible test.parquet (400 molecules, 1,213 timsTOF spectra, the hidden test's format) by finding each
spectrum in train.parquet (same precursor m/z within 1e-4, same peaks). Writes /home/yuma/kg/casmi/work/vt400/labels.parquet
(molecule_id, spectrum_id, inchikey14, normalized_smiles, ingest_lib, n_match)."""

import os, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.dataset as ds

D = os.environ.get("VT_DATA", "/home/yuma/kg/casmi/data")
O = os.environ.get("VT_OUT", "/home/yuma/kg/casmi/work/vt400")
os.makedirs(O, exist_ok=True)
t = pd.read_parquet(f"{D}/test.parquet")
t["num_peaks"] = t.ms2_mzs.map(len)
dset = ds.dataset(f"{D}/train.parquet")
meta = dset.to_table(
    columns=["precursor_mz", "num_peaks", "adduct", "instrument_type"]
).to_pandas()
meta = meta[meta.instrument_type == "timsTOF"]
print("train timsTOF", len(meta), flush=True)
key = set(zip(t.adduct, t.num_peaks))
pmz = np.sort(t.precursor_mz.to_numpy())
pos = np.searchsorted(pmz, meta.precursor_mz.to_numpy())
near = np.zeros(len(meta), bool)
for off in (0, -1):
    j = np.clip(pos + off, 0, len(pmz) - 1)
    near |= np.abs(pmz[j] - meta.precursor_mz.to_numpy()) < 1e-3
idx = meta.index[
    near & np.array([k in key for k in zip(meta.adduct, meta.num_peaks)])
].to_numpy()
print("candidate rows", len(idx), flush=True)
tr = dset.take(
    idx,
    columns=[
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
    ],
).to_pandas()
tr = tr.sort_values("precursor_mz").reset_index(drop=True)
pm = tr.precursor_mz.to_numpy()
rows = []
for r in t.itertuples():
    lo, hi = (
        np.searchsorted(pm, r.precursor_mz - 1e-3),
        np.searchsorted(pm, r.precursor_mz + 1e-3),
    )
    q = np.asarray(r.ms2_mzs, float)
    hit = []
    for j in range(lo, hi):
        m = np.asarray(tr.ms2_mzs.iat[j], float)
        if (
            len(m) == len(q)
            and np.allclose(m, q, atol=1e-4)
            and tr.adduct.iat[j] == r.adduct
        ):
            hit.append(j)
    h = tr.iloc[hit]
    rows.append(
        dict(
            molecule_id=r.molecule_id,
            spectrum_id=r.spectrum_id,
            n_match=len(hit),
            n_ik=h.inchikey14.nunique(),
            inchikey14=h.inchikey14.iat[0] if len(h) else None,
            normalized_smiles=h.normalized_smiles.iat[0] if len(h) else None,
            ingest_lib=";".join(sorted(set(h.ingest_lib))) if len(h) else None,
        )
    )
L = pd.DataFrame(rows)
L.to_parquet(f"{O}/labels.parquet", index=False)
print(
    "spectra matched",
    (L.n_match > 0).sum(),
    "/",
    len(L),
    "| ambiguous",
    (L.n_ik > 1).sum(),
)
m = L.groupby("molecule_id").agg(
    nik=("inchikey14", "nunique"), lib=("ingest_lib", "first")
)
print(
    "molecules with 1 structure",
    (m.nik == 1).sum(),
    "/",
    len(m),
    "| libs",
    m.lib.value_counts().to_dict(),
)
