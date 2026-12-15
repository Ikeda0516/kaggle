#!/usr/bin/env python3
"""11-25 H-MULTIARM-1 judge: each arm vs the same run's base arm, paired per molecule over the sets present (cv2a, cv2b, np2b2f).
usage: ma_judge.py TAG [TAG...]  -> table (mean diff, bootstrap SE, up/down, per set). Rule (PLAN.md): candidate if mu > 2.5 SE and no set < -2 SE."""

import glob, sys
import numpy as np, pandas as pd

r = np.random.default_rng(0)


def se(d):
    return (
        np.std([r.choice(d, len(d)).mean() for _ in range(2000)])
        if len(d)
        else np.nan
    )


for tag in sys.argv[1:]:
    arms = sorted(
        {
            f.split(f"_{tag}_")[1][:-8]
            for f in glob.glob(f"oof/base_*_{tag}_*.parquet")
        }
        - {"base"}
    )
    print(f"== {tag}")
    for a in arms:
        parts = []
        for s in ("cv2a", "cv2b", "np2b2f"):
            fa, fb = (
                f"oof/base_{s}_{tag}_{a}.parquet",
                f"oof/base_{s}_{tag}_base.parquet",
            )
            try:
                x = pd.read_parquet(fa).merge(
                    pd.read_parquet(fb),
                    on=["molecule_id", "set"],
                    suffixes=("", "_b"),
                )
            except FileNotFoundError:
                continue
            parts.append(x.assign(d=x.rr - x.rr_b, cv=s))
        if not parts:
            continue
        x = pd.concat(parts)
        d = x.d.to_numpy()
        m, e = d.mean(), se(d)
        per = {
            k: (g.d.mean(), se(g.d.to_numpy())) for k, g in x.groupby("set")
        }
        bad = any(v[0] < -2 * v[1] for v in per.values() if v[1] > 0)
        ok = m > 2.5 * e and not bad
        print(
            f"{a:12s} n {len(d)} [{','.join(sorted(x.cv.unique()))}] d {m:+.4f} se {e:.4f} up {(d > 0).sum()} dn {(d < 0).sum()} {'CAND' if ok else ''} | "
            + " ".join(f"{k} {v[0]:+.4f}±{v[1]:.4f}" for k, v in per.items())
        )
