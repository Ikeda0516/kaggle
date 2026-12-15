#!/usr/bin/env python3
"""11-25 H-PC3D-2: paired per-molecule RR of two FLARE tags' reranks of fr10k_wide_nobce_e8 (sets A, C; lambda picked on B by tag a's best)."""

import sys
import numpy as np, pandas as pd

r = np.random.default_rng(0)
A, Bt = sys.argv[1], sys.argv[2]
F = "fr10k_wide_nobce_e8"


def ld(t, s):
    return pd.read_parquet(f"oof/flare_{t}__{F}_{s}.parquet").set_index("mol")


b = ld(A, "B")
lams = [c for c in b.columns if c.startswith("rr_")]
best = max(lams, key=lambda c: b[c].mean())
print(
    "lambda (by B of", A + "):", best, {c: round(b[c].mean(), 4) for c in lams}
)
for s in ("A", "C"):
    x, y = ld(A, s), ld(Bt, s)
    m = x.index.intersection(y.index)
    for c in (best, "rr_0.0") if best != "rr_0.0" else (best,):
        d = (y.loc[m, c] - x.loc[m, c]).to_numpy()
        print(
            f"{s} {c}: {A} {x.loc[m, c].mean():.4f} {Bt} {y.loc[m, c].mean():.4f} d {d.mean():+.4f} se {np.std([r.choice(d, len(d)).mean() for _ in range(2000)]):.4f} n {len(d)}"
        )
