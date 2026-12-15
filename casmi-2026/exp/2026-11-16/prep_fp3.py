"""11-16: 4096-bit Morgan fingerprints of radius 3 for every structure (work/structs.parquet order) -> work/fp_morgan3_4096.npy (uint8, packed)."""

import sys, numpy as np, pandas as pd
from functools import partial
from multiprocessing import Pool

sys.path.insert(0, "tools")
import fpmodel as F

D = "/home/yuma/kg/casmi"
st = pd.read_parquet(f"{D}/work/structs.parquet")
with Pool(14) as p:
    fps = p.map(
        partial(F.morgan_packed, nbits=4096, radius=3),
        st.smiles.tolist(),
        chunksize=2000,
    )
X = np.stack(fps)
np.save(f"{D}/work/fp_morgan3_4096.npy", X)
print(
    X.shape,
    "bits on mean",
    float(np.unpackbits(X[:5000], axis=1).sum(1).mean()),
)
