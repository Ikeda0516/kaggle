#!/usr/bin/env python3
"""11-22 H-498 (PLAN.md): a copy of taeyangg4/casmi26-extlib-gnps-full without the np2b2 structures (as np2_filter.py does for extlib).
Run on DL-BoxII: PYTHONPATH=~/casmi/pylib:~/casmi/exp/2026-11-19 ~/ntl/.venv/bin/python exp/2026-11-22/gnps_np2b2.py"""

import numpy as np, pandas as pd
from np2_filter import a2_keys, link_copy, replace

B = "/var/tmp/casmi_base/in"
G = "taeyangg4__casmi26-extlib-gnps-full"
keys, n = a2_keys(
    "/home/yuma/kg/casmi/work/chain/ans_np2b2.parquet", ("N2", "N3")
)
d = f"{B}/{G}_np2b2"
link_copy(f"{B}/{G}", d)
meta = pd.read_parquet(f"{d}/ext_meta.parquet")
keep = ~meta.inchikey14.astype(str).str[:14].isin(keys).values
for f in ("ext_mz.npy", "ext_in.npy"):
    arr = np.load(f"{d}/{f}", allow_pickle=False)
    assert len(arr) == len(meta), f
    replace(f"{d}/{f}", lambda p, arr=arr: np.save(p, arr[keep]))
replace(
    f"{d}/ext_meta.parquet", lambda p: meta[keep].to_parquet(p, index=False)
)
print(
    f"np2b2 molecules {n}, keys {len(keys)}; {G}: dropped {int((~keep).sum())} of {len(meta)} rows -> {d}"
)
