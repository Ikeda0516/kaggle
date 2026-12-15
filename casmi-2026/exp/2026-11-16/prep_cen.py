"""11-16 (H-FT): the number of collision energies of every spectrum (the public FPNet's `n_merged` input: 3 for a stepped 20/40/60 spectrum):
work/train_cen.npy (int8, train.parquet's row order) and work/cv/queries_C_cen.npy (the rows of work/cv/queries_C.npz).
Run: tools/dock.sh run python exp/2026-11-16/prep_cen.py"""

import sys, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from multiprocessing import Pool

sys.path.insert(0, "tools")
import metric as M, fpmodel as F, cvtest as T

D = "/home/yuma/kg/casmi"
W = f"{D}/work"
pf = pq.ParquetFile(f"{D}/data/train.parquet")
out = []
for g in range(pf.metadata.num_row_groups):
    c = pf.read_row_group(g, columns=["collision_energy_ev"]).column(0)
    out.append(
        pc.fill_null(pc.list_value_length(c), 0).to_numpy(zero_copy_only=False)
    )
cen = np.concatenate(out).astype(np.int8)
np.save(f"{W}/train_cen.npy", cen)
print("train", len(cen), np.bincount(cen.clip(0, 5)))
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
us = meta.smiles.dropna().unique()
with Pool(14) as p:
    keys_of = dict(zip(us, p.map(M.ik14, us.tolist(), chunksize=2000)))
rows, rkeys = T.c_rows(
    meta,
    set(pd.read_parquet(f"{W}/structs.parquet").ik14c),
    F.ADDUCT_LIST,
    keys_of,
)
zc = np.load(f"{W}/cv/queries_C.npz", allow_pickle=False)
assert (np.array(["C_" + k for k in rkeys]) == zc["mol"]).all()
n = np.array(
    [
        len(
            [
                x
                for x in str(c)
                .replace("[", " ")
                .replace("]", " ")
                .replace(",", " ")
                .split()
                if x not in ("nan", "None")
            ]
        )
        for c in meta.collision_energies.values[rows]
    ],
    np.int8,
)
np.save(f"{W}/cv/queries_C_cen.npy", n)
print("C", len(n), np.bincount(n.clip(0, 5)))
