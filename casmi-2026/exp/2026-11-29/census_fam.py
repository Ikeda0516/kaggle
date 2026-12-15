"""List the families that differ from the base chain."""

import sys

import numpy as np
import pandas as pd
from scipy import sparse

D = sys.argv[1]
df = pd.read_parquet(f"{D}/notebooks.parquet")
m = sparse.load_npz(f"{D}/lines.npz").tocsr()
n = np.asarray(m.sum(1)).ravel()
base = df.data.str.contains("attributed-v4g-reproduction|casmi26-v3-models")
bl = np.asarray(m[df.index[base.values]].sum(0)).ravel() > 0
own = np.asarray(m[:, ~bl].sum(1)).ravel() if (~bl).any() else n * 0
df["new"], df["n"] = own.astype(int), n.astype(int)
print("base notebooks", int(base.sum()), "non-base", int((~base).sum()))
g = df[~base & (df.n >= 60)]
rows = []
for f, x in g.groupby("family"):
    r = x.sort_values("run").iloc[-1]
    rows.append((len(x), r.n, r.new, bool(r.gpu), r.ref, (r.data or "")[:150]))
rows.sort(key=lambda r: -r[2])
print("non-base families", len(rows))
for r in rows[:110]:
    print(*r, sep=" | ")
# base families whose code has many lines that few notebooks share
df2 = df[base].copy()
freq = np.asarray((m > 0).sum(0)).ravel()
rare = freq <= 12
df2["rare"] = np.asarray(m[df2.index][:, rare].sum(1)).ravel().astype(int)
print("\nBASE notebooks with the most rare lines (one per family of rare)")
seen = 0
for _, r in df2.sort_values("rare", ascending=False).head(70).iterrows():
    print(r.rare, r.n, r.ref, "|", (r.data or "").count(";") + 1, sep=" | ")
