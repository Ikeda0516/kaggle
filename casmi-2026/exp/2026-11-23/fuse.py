#!/usr/bin/env python3
"""11-23 H-FUSE (PLAN.md): reciprocal-rank fusion of two submission files (rank lists of SMILES joined by ';'), merged by the metric key.
usage: fuse.py A.csv B.csv OUT.csv --k 10 [--wb 1.0]   (run on DL-BoxII with PYTHONPATH=~/casmi/pylib:~/casmi/tools)"""

import argparse, pandas as pd
from functools import lru_cache
import metric as M


@lru_cache(maxsize=None)
def key(s):
    try:
        return M.ik14(s) or s
    except Exception:
        return s


def fuse(la, lb, k=10.0, wb=1.0, n=25):
    sc, rep, first = {}, {}, {}
    for w, L in ((1.0, la), (wb, lb)):
        for r, s in enumerate(L, 1):
            q = key(s)
            sc[q] = sc.get(q, 0.0) + w / (k + r)
            rep.setdefault(q, s)
    for r, s in enumerate(la, 1):
        first.setdefault(key(s), r)
    order = sorted(sc, key=lambda q: (-sc[q], first.get(q, 999)))
    return [rep[q] for q in order[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("out")
    ap.add_argument("--k", type=float, default=10.0)
    ap.add_argument("--wb", type=float, default=1.0)
    x = ap.parse_args()
    A = pd.read_csv(x.a)
    B = pd.read_csv(x.b)
    c = A.columns[1]
    i = A.columns[0]
    bm = dict(zip(B[i], B[c].fillna("")))
    A[c] = [
        ";".join(
            fuse(
                [s for s in str(v).split(";") if s],
                [s for s in str(bm.get(m, "")).split(";") if s],
                x.k,
                x.wb,
            )
        )
        for m, v in zip(A[i], A[c].fillna(""))
    ]
    A.to_csv(x.out, index=False)


if __name__ == "__main__":
    main()
