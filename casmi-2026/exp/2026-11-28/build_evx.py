#!/usr/bin/env python3
"""11-28 H-CONTRAST-V3 run 2: one leak-free train for the agent box (AGENT_COMP=evx_comp): b1n_comp's train (the chain's train without
b1n's (structure, query library) rows) minus every row of the cv2a / cv2b A2 and C3 structures (comp_full keeps their other-library spectra,
which the contrastive model would learn; the leak-free chains lf3 do not see them). np3 / np2b2f / nk2f structures are not in train.
usage: local:  build_evx.py keys  -> work/chain/evx_drop_keys.txt (raw train inchikey14 whose official key is an A2/C3 answer, plus the keys)
       dlbox:  build_evx.py build KEYS -> $B/in/evx_comp/{train,test}.parquet, sample_submission.csv"""

import os, shutil, sys
import pandas as pd

if sys.argv[1] == "keys":
    K = "/home/yuma/kg/casmi/work"
    ans = set()
    for s in ("cv2a", "cv2b"):
        a = pd.read_parquet(f"{K}/chain/ans_{s}.parquet")
        ans |= set(a[a.set.isin(["A2", "C3"])].ik14c.astype(str))
    c = pd.read_parquet(f"{K}/canon_ik14.parquet")
    drop = set(c[c.ik14c.isin(ans)].inchikey14.astype(str)) | ans
    open(f"{K}/chain/evx_drop_keys.txt", "w").write(
        "\n".join(sorted(drop)) + "\n"
    )
    print("answer keys", len(ans), "drop keys", len(drop))
else:
    import pyarrow.parquet as pq

    B = "/var/tmp/casmi_base/in"
    src = f"{B}/b1n_comp"
    out = f"{B}/evx_comp"
    os.makedirs(out, exist_ok=True)
    drop = set(x.strip() for x in open(sys.argv[2]) if x.strip())
    f = pq.ParquetFile(f"{src}/train.parquet")
    w = None
    n = r = 0
    for g in range(f.num_row_groups):
        t = f.read_row_group(g)
        k = t.column("inchikey14").to_pandas().astype(str)
        m = ~k.isin(drop).values
        r += int((~m).sum())
        n += int(m.sum())
        t = t.filter(m)
        if w is None:
            w = pq.ParquetWriter(f"{out}/train.parquet.tmp", t.schema)
        w.write_table(t)
    w.close()
    os.replace(f"{out}/train.parquet.tmp", f"{out}/train.parquet")
    for x in ("test.parquet", "sample_submission.csv"):
        shutil.copy(f"{src}/{x}", f"{out}/{x}")
    print("kept", n, "removed", r)
