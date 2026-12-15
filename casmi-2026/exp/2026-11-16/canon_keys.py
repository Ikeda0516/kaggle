"""11-16: the metric's key (tools/metric.ik14: stereo removed -> RDKit 2026.03.3 tautomer canonical -> InChIKey14) for every train SMILES,
once. Output /home/yuma/kg/casmi/work/canon_ik14.parquet (normalized_smiles, inchikey14 as given, ik14c = the metric's key).
Run: tools/dock.sh run python exp/2026-11-16/canon_keys.py"""

import sys, time
from multiprocessing import Pool
import pyarrow.parquet as pq, pandas as pd

sys.path.insert(0, "tools")
import metric as M

D = "/home/yuma/kg/casmi"
t = (
    pq.read_table(
        f"{D}/data/train.parquet", columns=["normalized_smiles", "inchikey14"]
    )
    .to_pandas()
    .drop_duplicates("normalized_smiles")
)
t0 = time.time()
with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as p:
    t["ik14c"] = p.map(M.ik14, t.normalized_smiles.tolist(), chunksize=500)
t.to_parquet(f"{D}/work/canon_ik14.parquet", index=False)
print(
    f"{len(t)} smiles in {time.time() - t0:.0f} s | failed {t.ik14c.isna().sum()} | ik14c != given inchikey14: {(t.ik14c != t.inchikey14).sum()}"
    f" | distinct given {t.inchikey14.nunique()} -> distinct canonical {t.ik14c.nunique()}"
)
