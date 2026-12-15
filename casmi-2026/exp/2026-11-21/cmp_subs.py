"""11-21: paired comparison of two submissions per CV set (per-molecule RR difference, molecule bootstrap SE, per answer group).
usage: cmp_subs.py DIR  (DIR holds sub_<run>.csv and new_<run>.csv for runs cv2a cv2b r492np2b [cv1b])"""

import sys, os, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import metric as M, c2mix as X
from functools import lru_cache

key = lru_cache(maxsize=None)(M.ik14)
W = "/home/yuma/kg/casmi"
D = sys.argv[1]
SETS = (
    ("cv2a", "work/cv/cvtest_cv2a_answers.parquet"),
    ("cv2b", "work/cv/cvtest_cv2b_answers.parquet"),
    ("r492np2b", "work/chain/ans_np2b2.parquet"),
    ("cv1b", "work/cv/cvtest_cv1_answers.parquet"),
)
rows = []
for run, ans in SETS:
    if not os.path.exists(f"{D}/new_{run}.csv"):
        continue
    b, n = X.read_sub(f"{D}/sub_{run}.csv"), X.read_sub(f"{D}/new_{run}.csv")
    a = pd.read_parquet(f"{W}/{ans}")
    grp = a["set"] if "set" in a.columns else pd.Series(["np2b2"] * len(a))
    for mid, smi, g in zip(a.molecule_id, a.smiles, grp):
        k = key(smi)
        rows.append(
            dict(
                lab="cv1b" if run == "cv1b" else "main",
                grp=g,
                b=X.rr(b.get(mid, []), k, key),
                n=X.rr(n.get(mid, []), k, key),
            )
        )
d = pd.DataFrame(rows)
d["dl"] = d.n - d.b
rng = np.random.default_rng(0)


def se(x):
    x = np.asarray(x)
    return np.std(
        [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    )


for lab, x0 in d.groupby("lab"):
    for name, x in [("ALL", x0)] + list(x0.groupby("grp")):
        print(
            f"{lab:5s} {name:6s} n {len(x):4d} base {x.b.mean():.4f} new {x.n.mean():.4f} diff {x.dl.mean():+.4f} SE {se(x.dl):.4f} up {(x.dl > 0).sum()} down {(x.dl < 0).sum()}"
        )
