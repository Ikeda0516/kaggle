#!/usr/bin/env python3
"""11-27 Trust CV v3: paired per-molecule difference of two scored chain runs (oof/base_<set>_<run>.parquet, tools/cvtest.score output).
usage: cmprun.py NEW OLD SET[,SET...]   e.g. cmprun.py r505lf r505 cv2a,cv2b   -> NEW - OLD per set and per group, molecule bootstrap SE"""

import sys, numpy as np, pandas as pd

NEW, OLD = sys.argv[1], sys.argv[2]
SETS = sys.argv[3].split(",")
rng = np.random.default_rng(0)
D = []


def bs(d):
    d = np.asarray(d, float)
    return d.mean(), np.std(
        [rng.choice(d, len(d)).mean() for _ in range(2000)]
    )


for s in SETS:
    a = pd.read_parquet(f"oof/base_{s}_{OLD}.parquet")
    b = pd.read_parquet(f"oof/base_{s}_{NEW}.parquet")
    m = a.merge(
        b, on="molecule_id", suffixes=("_o", "_n"), how="outer", indicator=True
    )
    assert (m._merge == "both").all(), (
        f"{s}: the two runs do not cover the same molecules ({m._merge.value_counts().to_dict()})"
    )
    m["d"] = m.rr_n - m.rr_o
    m["cv"] = s
    m["set"] = m.set_o
    D.append(m)
    print(f"{s}: {OLD} {m.rr_o.mean():.4f} {NEW} {m.rr_n.mean():.4f}")
m = pd.concat(D)
print(
    f"CMP {NEW}-{OLD} ALL n {len(m)} d %+.4f se %.4f up {(m.d > 0).sum()} dn {(m.d < 0).sum()}"
    % bs(m.d)
)
for k, g in m.groupby("set"):
    print(
        f"CMP {NEW}-{OLD} {k:4s} n {len(g)} {OLD} {g.rr_o.mean():.4f} {NEW} {g.rr_n.mean():.4f} d %+.4f se %.4f up {(g.d > 0).sum()} dn {(g.d < 0).sum()}"
        % bs(g.d)
    )
for k, g in m.groupby("cv"):
    print(f"CMP {NEW}-{OLD} {k} d %+.4f se %.4f" % bs(g.d))
