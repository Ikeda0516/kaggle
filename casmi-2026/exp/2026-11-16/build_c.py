"""11-16 Trust CV v1, query set C (PLAN.md): structures of the Enveda-180 Zenodo release (record 21346580, CC BY 4.0, D 745148) that are not
in train.parquet under the metric's key (tools/metric.ik14), measured on the test's instrument (Bruker timsTOF), the test's adducts only,
at most 5 spectra per molecule (seed 0). Spectra preprocessed as the train ones (tools/specs.top_peaks, 64 peaks).
Outputs (work/cv/):
  queries_C.npz   mz, it [n, 64] float32; prec, ce float32; adduct int8 (tools/fpmodel.ADDUCT_LIST index); mode int8; mol, ik14c (str)
  structs_C.parquet  the C structures (ik14c, smiles, mass) and fp_C_morgan2.npy / fp_C_morgan3_4096.npy: they join the candidate DB
                     only when C is scored (S2: the structure is known, its spectra are not)
Run: tools/dock.sh run python exp/2026-11-16/build_c.py"""

import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from functools import partial
from multiprocessing import Pool

sys.path.insert(0, "tools")
import metric as M, specs as S, fpmodel as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
D = "/home/yuma/kg/casmi"
Z = f"{D}/ext/zenodo_21346580/enveda-180.parquet"
meta = pq.read_table(
    Z,
    columns=[
        "smiles",
        "adduct",
        "ionmode",
        "instrument",
        "pepmass",
        "collision_energies",
    ],
).to_pandas()
print("meta read", len(meta), flush=True)
us = meta.smiles.dropna().unique()
with Pool(14) as p:
    keys = dict(zip(us, p.map(M.ik14, us.tolist(), chunksize=2000)))
meta["ik14c"] = meta.smiles.map(keys)
train_keys = set(pd.read_parquet(f"{D}/work/structs.parquet").ik14c)
ok = (
    meta.ik14c.notna()
    & ~meta.ik14c.isin(train_keys)
    & meta.adduct.isin(F.ADDUCT_LIST)
    & meta.instrument.fillna("").str.contains("timsTOF")
)
print(
    "zenodo rows",
    len(meta),
    "| structures",
    meta.ik14c.nunique(),
    "| not in train",
    meta.loc[
        meta.ik14c.notna() & ~meta.ik14c.isin(train_keys), "ik14c"
    ].nunique(),
    "| of those with a test adduct on timsTOF",
    meta.loc[ok, "ik14c"].nunique(),
    "structures,",
    int(ok.sum()),
    "spectra",
)
rng = np.random.default_rng(0)
rows = []
for k, g in meta[ok].groupby("ik14c", sort=True):
    r = np.sort(g.index.values)
    rows += list(np.sort(rng.choice(r, 5, replace=False)) if len(r) > 5 else r)
rows = np.array(sorted(rows))
# the peak lists are read in record batches (a nested column of 1.2M rows does not convert in one piece)
pf = pq.ParquetFile(Z)
want = set(rows.tolist())
peaks = {}
off = 0
for batch in pf.iter_batches(batch_size=20000, columns=["mzs", "intensities"]):
    nb = batch.num_rows
    sel = [r - off for r in rows if off <= r < off + nb]
    if sel:
        tb = batch.take(sel)
        for r, x, y in zip(
            sel, tb.column(0).to_pylist(), tb.column(1).to_pylist()
        ):
            peaks[off + r] = (x, y)
    off += nb
n = len(rows)
MZ = np.zeros((n, 64), np.float32)
IT = np.zeros((n, 64), np.float32)
for i, r in enumerate(rows):
    a, b = peaks[int(r)]
    m, w = S.top_peaks(
        [float(x) for x in a or []],
        [float(x) for x in b or []],
        float(meta.pepmass.iat[r]),
        64,
    )
    MZ[i, : len(m)] = m
    IT[i, : len(w)] = w
sub = meta.loc[rows]
ce = np.array(
    [
        np.mean(
            [
                float(x)
                for x in str(c)
                .replace("[", " ")
                .replace("]", " ")
                .replace(",", " ")
                .split()
            ]
        )
        if str(c).strip() not in ("", "nan", "None")
        else np.nan
        for c in sub.collision_energies
    ],
    np.float32,
)
np.savez(
    f"{D}/work/cv/queries_C.npz",
    mz=MZ,
    it=IT,
    prec=sub.pepmass.astype(np.float32).values,
    ce=ce,
    adduct=F.adduct_ids(sub.adduct),
    mode=sub.ionmode.str.contains("Negative", case=False).values.astype(
        np.int8
    ),
    mol=np.array(["C_" + k for k in sub.ik14c], dtype=str),
    ik14c=np.array(list(sub.ik14c), dtype=str),
)  # plain unicode (no pickle)
st = sub.drop_duplicates("ik14c")[["ik14c", "smiles"]].reset_index(drop=True)
st["mass"] = [ExactMolWt(Chem.MolFromSmiles(s)) for s in st.smiles]
st.to_parquet(f"{D}/work/cv/structs_C.parquet", index=False)
with Pool(14) as p:
    np.save(
        f"{D}/work/cv/fp_C_morgan2.npy",
        np.stack(p.map(F.morgan_packed, st.smiles.tolist())),
    )
    np.save(
        f"{D}/work/cv/fp_C_morgan3_4096.npy",
        np.stack(
            p.map(
                partial(F.morgan_packed, nbits=4096, radius=3),
                st.smiles.tolist(),
            )
        ),
    )
print(
    "C:",
    st.shape[0],
    "molecules,",
    n,
    "spectra | adducts",
    sub.adduct.value_counts().to_dict(),
    "| empty spectra",
    int((IT.sum(1) == 0).sum()),
)
