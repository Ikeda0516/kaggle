"""12-13 Task 4: the form of every box list in K/work/endgame/full (fmtcheck.check), the metric's keys made once in parallel."""
import glob
import sys
from multiprocessing import Pool

import pandas as pd

sys.path[:0] = ["exp/2026-12-14", "src"]
import fmtcheck  # noqa: E402
from casmi.data.keys import metric_key  # noqa: E402

if __name__ == "__main__":
    files = sorted(glob.glob("/home/yuma/kg/casmi/work/endgame/full/*.csv"))
    smis = sorted({x for f in files for s in pd.read_csv(f, dtype=str, keep_default_na=False).smiles for x in s.split(";")})
    print(len(files), "files", len(smis), "SMILES", flush=True)
    with Pool(10) as p:
        key = dict(zip(smis, p.map(metric_key, smis, chunksize=50), strict=True))
    tot = {}
    for f in files:
        r, d = fmtcheck.check(f, f, key.get), tot.setdefault(f.split("/")[-1].split("@")[0], {"min_len": 99})
        for x in ("rows", "empty_rows", "nan_text", "over25", "under25", "empty_items", "unreadable", "repeat_smiles", "repeat_key"):
            d[x] = d.get(x, 0) + int(r[x])
        d["min_len"] = min(d["min_len"], r["min_len"])
    for t, d in tot.items():
        print(t, d)
