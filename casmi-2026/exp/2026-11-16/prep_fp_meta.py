"""11-16: inputs of the fingerprint models (tools/fpmodel.py), small enough to copy to DL-BoxII.
  work/fp_morgan2.npy   uint8 [S, 256]: packed 2048-bit Morgan fingerprints (radius 2) of work/structs.parquet's structures (row order)
  work/train_meta.npz   per train spectrum (train.parquet order): struct (int32, row of structs.parquet), adduct (int8, ADDUCT_LIST index,
                        -1 = other), mode (int8, 1 = negative), instr (int8: 0 timsTOF, 1 other TOF, 2 Orbitrap/FT, 3 other/unknown),
                        ce (float32, mean collision_energy_ev, nan if none), lib (int8, LIBS index)
Run: tools/dock.sh run python exp/2026-11-16/prep_fp_meta.py"""

import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool

sys.path.insert(0, "tools")
import fpmodel as F

D = "/home/yuma/kg/casmi"
st = pd.read_parquet(f"{D}/work/structs.parquet")
with Pool(14) as p:
    fps = p.map(F.morgan_packed, st.smiles.tolist(), chunksize=2000)
np.save(f"{D}/work/fp_morgan2.npy", np.stack(fps))
print(
    "fingerprints",
    len(fps),
    "bits on mean",
    float(np.unpackbits(np.stack(fps[:5000]), axis=1).sum(1).mean()),
)
t = pq.read_table(
    f"{D}/data/train.parquet",
    columns=[
        "adduct",
        "ionization_mode",
        "instrument_type",
        "collision_energy_ev",
        "ingest_lib",
    ],
).to_pandas()
meta = pd.read_parquet(f"{D}/work/cv/meta.parquet")
struct = (
    pd.Series(np.arange(len(st)), index=st.ik14c)
    .loc[meta.ik14c]
    .values.astype(np.int32)
)
np.savez(
    f"{D}/work/train_meta.npz",
    struct=struct,
    adduct=F.adduct_ids(t.adduct),
    mode=(t.ionization_mode == "negative").values.astype(np.int8),
    instr=F.instr_family(t.instrument_type),
    ce=np.array(
        [
            np.mean(c) if c is not None and len(c) else np.nan
            for c in t.collision_energy_ev
        ],
        np.float32,
    ),
    lib=np.array(
        [F.LIBS.index(x) if x in F.LIBS else -1 for x in t.ingest_lib], np.int8
    ),
)
print(
    "meta rows",
    len(t),
    "| adduct other",
    int((F.adduct_ids(t.adduct) < 0).sum()),
    "| instr",
    np.bincount(F.instr_family(t.instrument_type)).tolist(),
)
